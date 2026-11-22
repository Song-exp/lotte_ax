"""Checks for the notebook-08 two-stage model: arm swaps, hierarchy fallback, break-even."""
import numpy as np
import polars as pl

from src.causal_model import NUMERIC, Effect, breakeven_lift


def _events(n=240, seed=3):
    rng = np.random.default_rng(seed)
    arm = rng.choice(["gift_1p1", "disc_uncond"], n)
    cf = rng.uniform(100, 300, n)
    lift = np.where(arm == "gift_1p1", 1.0, .2)
    frame = {"id": [f"S{k}" for k in range(n)], "item": [f"{k % 60:06d}" for k in range(n)], "arm": arm,
             "category": rng.choice(["a", "b"], n), "large": ["x"] * n,
             "cf_units": cf, "actual_units": cf * (1 + lift), "cf_revenue": cf * 10, "actual_revenue": cf * 10 * (1 + lift)}
    for c in NUMERIC:
        frame[c] = rng.normal(size=n)
    frame["log_base"] = np.log(cf)
    return pl.DataFrame(frame)


def test_effect_models_follow_arm_and_fall_back():
    train = _events()
    model = Effect(train)
    probe = train.head(1).vstack(train.head(1).with_columns(arm=pl.lit("disc_uncond"))) \
        .with_columns(arm=pl.Series(["gift_1p1", "disc_uncond"]))
    out = model.predict(probe)
    assert abs(out["유형 평균"][0, 0] - 1.0) < 1e-9 and abs(out["유형 평균"][1, 0] - .2) < 1e-9
    assert out["GBM"][0, 0] > out["GBM"][1, 0] + .4        # swapping only the arm moves the prediction
    unseen = probe.with_columns(category=pl.lit("zz"))
    assert np.allclose(Effect(train).predict(unseen)["상황별 계층"][:, 0], out["상황별 계층"][:, 0], atol=.25)


def test_breakeven_lift():
    # base 100 units at 1,000 won, cost 600 → margin 40,000; promo revenue 800/unit → 200/unit → need 200 units.
    assert abs(breakeven_lift(100, 100_000, 600, 800) - 1.0) < 1e-12
    assert breakeven_lift(100, 100_000, 600, 500) is None


def test_slot_shares_use_only_the_28_days_before_onset():
    from src.causal_model import slot_shares
    slots = np.zeros((1, 365, 4, 2))
    slots[0, 10:38, 0] = [3, 1]        # pre-window: morning 3 units / 1 receipt a day
    slots[0, 10:38, 2] = [1, 1]        # evening 1 unit / 1 receipt
    slots[0, 37, 3] = [-50, 0]         # a return must not make a share negative
    slots[0, 38:, 1] = [99, 99]        # onset day and later must be ignored
    row = slot_shares(slots, [(0, 38)]).row(0, named=True)
    assert abs(row["slot_u0"] - .75) < 1e-12 and row["slot_u1"] == 0 and row["slot_u3"] == 0
    assert abs(row["slot_r0"] - .5) < 1e-12 and abs(row["slot_r2"] - .5) < 1e-12
    empty = slot_shares(np.zeros((1, 365, 4, 2)), [(0, 38)]).row(0, named=True)
    assert all(np.isnan(v) for v in empty.values())


def test_carry_uses_only_blocks_that_ended_before_onset():
    from types import SimpleNamespace
    from src.causal_model import carry
    promo = np.zeros((1, 365), bool)
    promo[0, 10:20] = True
    promo[0, 50:60] = True
    programs = SimpleNamespace(any_promo=promo, events=[{"i": 0, "end_day": 19, "arm": "gift_1p1"},
                                                        {"i": 0, "end_day": 59, "arm": "gift_2p1"}])
    design = SimpleNamespace(programs=programs)
    assert carry(design, 0, 40) == {"gap_days": 20.0, "prev_1p1": 1.0}
    assert carry(design, 0, 80) == {"gap_days": 20.0, "prev_1p1": 0.0}
    assert carry(design, 0, 5) == {"gap_days": 400.0, "prev_1p1": 0.0}
