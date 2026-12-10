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
        raw = Path(tmp) / "data/raw_convenience"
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


def test_paid_units_split_the_free_units_by_settlement():
    import tempfile
    from datetime import timedelta
    from pathlib import Path
    from src.causal_experiment import START
    from src.unit_basis import POST, PRE, missing_free_units, recorded_basis, recorded_free_units

    def day(d):
        return (START + timedelta(days=d)).strftime("%Y%m%d")

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "data/raw_convenience"
        raw.mkdir(parents=True)
        rows = [("000001", day(40), "r1", "2"), ("000001", day(40), "r2", "3"), ("000001", day(41), "r3", "1"),
                ("000002", day(40), "r4", "2"), ("000002", day(40), "r5", "5"),
                ("000003", day(40), "r6", "4"), ("000003", day(40), "r6", "4"),      # one receipt, two lines
                ("000001", day(10), "r7", "2")]                                      # before the event
        pl.DataFrame(rows, schema=["상품코드", "영업일자", "거래_고유키", "매출수량"], orient="row").write_parquet(
            raw / "pos_data_test.parquet")
        promo = pl.DataFrame({"item": ["000003"], "arm": ["gift_nm"], "nm": ["3+1"],
                              "start": [START + timedelta(days=40)], "end": [START + timedelta(days=67)]})
        events = [{"id": "S1", "item": "000001", "day": 40, "arm": "gift_1p1"},
                  {"id": "S2", "item": "000002", "day": 40, "arm": "gift_2p1"},
                  {"id": "S3", "item": "000003", "day": 40, "arm": "gift_nm"}]
        settle = {"S1": PRE, "S2": POST, "S3": PRE}
        # Pre-settled: the receipt quantity holds the free units (1+1: one in every two; 3+1: one in every four).
        assert recorded_free_units(tmp, promo, events, settle) == {"S1": 2.0, "S3": 2.0}
        # Post-settled 2+1: the POS has the paid units only; a receipt of 5 handed out 2 more.
        assert missing_free_units(tmp, promo, events, settle) == {"S2": 3.0}
        assert recorded_free_units(tmp, promo, events, settle) == {"S1": 2.0, "S3": 2.0}      # from the cache
    frame = pl.DataFrame({"actual_units": [4.0], "goods_units": [6.0]})
    assert recorded_basis(frame)["actual_units"].to_list() == [6.0]
    assert recorded_basis(frame.drop("goods_units"))["actual_units"].to_list() == [4.0]


def test_influence_flags_a_benefit_that_one_item_carries():
    from types import SimpleNamespace
    from src.proxy_estimates import influence_summary
    # Benefit "a": ten items with the same lift. Benefit "b": one item makes most of the increment.
    events = [{"arm": "a", "i": k} for k in range(10)] + [{"arm": "b", "i": 20 + k} for k in range(10)]
    actual = np.zeros((20, 8, 2))
    cf = np.zeros((20, 8, 2))
    cf[:, 4:8, 0] = 25                                   # 100 units over the four promotion weeks
    actual[:10, 4:8, 0] = 30                             # +20% each
    actual[10:, 4:8, 0] = 25.5                           # +2% each ...
    actual[10, 4:8, 0] = 75                              # ... except one item at +200%
    table = influence_summary(SimpleNamespace(events=events, actual=actual, counterfactual=cf))
    got = {r["arm"]: r for r in table.iter_rows(named=True)}
    assert not got["a"]["sensitive"] and abs(got["a"]["max_relative_change_pct"]) < 1e-9
    assert got["b"]["sensitive"] and got["b"]["top5_share_pct"] > 90


def test_pace_rule_blends_the_forecast_with_early_sales():
    from types import SimpleNamespace
    from src.causal_model import pace_rule
    rng = np.random.default_rng(5)
    n = 120
    daily = rng.uniform(5, 15, n)                                        # an even 28-day path per event
    values = np.zeros((n, 60, 2))
    values[:, 10:38, 0] = daily[:, None]
    total = 28 * daily
    events = pl.DataFrame({"id": [f"S{k}" for k in range(n)], "i": list(range(n)), "day": [10] * n,
                           "actual_units": total, "goods_units": total, "missing_units": total * .5})
    preds = pl.DataFrame({"id": events["id"], "arm": ["gift_2p1"] * n, "month": [3 + k % 9 for k in range(n)],
                          "pred_units": total * rng.uniform(.6, 1.6, n)})
    rule, validation = pace_rule(SimpleNamespace(panel=SimpleNamespace(values=values)), events, preds)
    assert abs(rule["share"]["7"]["gift_2p1"] - .25) < 1e-9 and abs(rule["share"]["3"]["pooled"] - 3 / 28) < 1e-9
    # stock = recorded + missing: 1.5 per paid unit, and the pre-onset multiple is fitted on that scale
    assert .6 < rule["pre_multiple"]["50"] < 1.7
    check = {r["day"]: r for r in validation.iter_rows(named=True)}
    # early sales are exact here, so the blend halves the log error of the forecast
    assert check[3]["wape_pct"] < check[0]["wape_pct"] and check[3]["over_pct"] < check[0]["over_pct"]
    assert set(rule["validation"]) == {"0", "1", "3", "7"}
