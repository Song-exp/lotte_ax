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


def test_breakeven_lift_with_supplier_share():
    # Regular price 1,000, promo revenue 800/unit, cost 600: margin 200 + half of the 200 discount = 300/unit.
    assert abs(breakeven_lift(100, 100_000, 600, 800, regular_price=1_000, share=.5) - (40_000 / 300 / 100 - 1)) < 1e-12


def test_profit_uses_one_cost_and_a_supplier_share():
    from src.profit import benefit_value, incremental_profit
    # 1+1 on a 1,000-won item: 100 → 250 units, 150 of them paid. Revenue +50,000, units +150, regular cost 500.
    benefit = float(benefit_value(250, 150_000, 1_000))
    assert benefit == 100_000
    assert incremental_profit(50_000, 150, 500, benefit, share=0.0) == -25_000
    assert incremental_profit(50_000, 150, 500, benefit, share=0.5) == 25_000


def test_supplier_share_is_per_benefit_unless_one_value_is_given():
    from src.profit import ARM_SHARES, DEFAULT_SHARE, supplier_shares
    got = supplier_shares(["gift_1p1", "no_such_benefit"])
    assert got[0] == ARM_SHARES.get("gift_1p1", DEFAULT_SHARE) and got[1] == DEFAULT_SHARE
    assert supplier_shares([["gift_1p1", "gift_2p1"]], 0.3).tolist() == [[0.3, 0.3]]


def test_regular_cost_fills_items_that_only_have_pre_settled_costs():
    import tempfile
    from pathlib import Path
    from src.profit import FILLED, regular_costs
    items = [f"{k:06d}" for k in range(1, 8)]
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "data/raw"
        raw.mkdir(parents=True)
        (raw / "A7_NP_ITEM_INFO.csv").write_text("ITEM_CD,ST_CPM_AMT\n", encoding="utf-8")
        (raw / "B4_ITEM_DV_INFO.csv").write_text(
            "ITEM_CD,ITEM_MDDV_NM,ITEM_LRDV_NM\n" + "".join(f"{i},과자,가공식품\n" for i in items), encoding="utf-8")
        # Five clean items (post-settled, cost 600 on a 1,000-won price), then two with pre-settled rows only.
        rows = [{"item": i, "promo_cost": "600", "price": "1000", "settle": "행사 : 사후정산(원가)"} for i in items[:5]]
        rows += [{"item": items[5], "promo_cost": "300", "price": "1000", "settle": "행사 : 사전정산"},
                 {"item": items[6], "promo_cost": "700", "price": "1000", "settle": "행사 : 사전정산"}]
        cost, source = regular_costs(tmp, pl.DataFrame(rows))
    assert cost[items[0]] == 600 and source[items[0]] == "B5 최고 원가"
    assert cost[items[5]] == 600 and source[items[5]] == FILLED            # 1,000 × the category's 0.6
    assert cost[items[6]] == 700 and source[items[6]] == "B5 최고 원가"     # never below the recorded cost
