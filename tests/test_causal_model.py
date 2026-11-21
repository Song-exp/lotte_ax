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
