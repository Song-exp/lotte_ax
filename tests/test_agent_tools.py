"""Agent tools: hand-calculated cases on a one-item payload, then every item of the real payload."""
import math

from agent import tools
from agent.payload import Payload, load

ARMS = ["disc_uncond", "disc_cond", "gift_1p1", "gift_2p1", "gift_combo", "gift_nm"]


def one_item(cost=600.0, decision=("gift_2p1", "gift_nm", .8, -2000.0, 12000.0, 3), shares=None):
    """Base 100 units / 100,000 won (price 1,000), supplier share 50%. Ranked: 2+1 (+5,000), N+M (+4,500), 1+1 (−5,000)."""
    item = {"id": "000001", "name": "테스트)초코 쿠키", "category": "과자", "large": "과자류",
            "base": [100.0, 100000.0], "price": None, "cost": cost, "costSource": "B5 최고 원가",
            "weeks": [25.0, 25.0, 25.0, 25.0], "range": [0, 1, 1, 1, 1, 1],
            "decision": list(decision) if decision else None,
            "arms": [[120.0, 108000.0, 90.0, 130.0, 150.0, 0],    # 단품할인: outside the comparable range
                     [110.0, 105000.0, 80.0, 120.0, 140.0, 1],    # 조건부할인: no case in the major category
                     [200.0, 110000.0, 150.0, 230.0, 260.0, 0],   # 1+1
                     [150.0, 120000.0, 100.0, 170.0, 200.0, 0],   # 2+1
                     [105.0, 104000.0, 80.0, 115.0, 130.0, 2],    # 콤보증정: too few events
                     [130.0, 115000.0, 90.0, 140.0, 160.0, 0]]}   # 기타 N+M
    model = {
        "arms": ARMS, "items": [item], "history": {"000001": [["2025-03-01", "gift_2p1", 150.0, 100.0, 140.0]]},
        "meta": {"decision_day": "2025-12-01", "supplier_share": .5, "supplier_share_default": .5,
                 "supplier_shares": shares or {}, "rolling_events": 1832, "eligible_items": 1,
                 "best": {"baseline_model": "직전 28일", "effect_model": "GBM 축소", "wape_units": 18.7},
                 "reference": {"wape_units": 21.9}, "arm_events": {"gift_2p1": 1453, "gift_1p1": 213, "pay": 21}},
        "didLift": {"gift_2p1": [35.4, 26.7], "gift_combo": [12.2, 18.7], "pay": [2.7, 2.1], "gift_1p1": [145.7, 98.0]},
        "validation": {"byArm": [{"arm": "gift_2p1", "events": 100, "wape_units": 17.0}]}}
    analysis = {
        "effects": [{"arm": "gift_1p1", "axis": "전체", "context": "전체", "outcome": "revenue", "events": 219,
                     "effect": 1.0, "low": .5, "high": 2.0, "lift_pct": 99.6, "diagnosis": "사전 추세",
                     "recommendation_ready": False},
                    {"arm": "gift_1p1", "axis": "전체", "context": "전체", "outcome": "units", "events": 219,
                     "effect": 1601.0, "low": 1200.0, "high": 2100.0, "lift_pct": 146.5, "diagnosis": "이상 신호 미검출",
                     "recommendation_ready": True}],
        "proxy": [{"id": "P3", "pain": "준비 물량이 남거나 일찍 매진된다", "headline": "P80으로 잡으면 부족 12%"}]}
    return Payload.from_dicts(model, analysis)


def test_store_profit_matches_hand_calculation():
    out = tools.compare_benefits("000001", payload=one_item())
    two, one = out["arms"]["gift_2p1"], out["arms"]["gift_1p1"]
    assert (two["benefit"], two["profit"], two["gain"], two["lift_pct"]) == (30000, 45000, 5000, 50)
    assert math.isclose(two["breakeven_pct"], 100 / 3)
    assert (one["benefit"], one["gain"], one["lift_pct"]) == (90000, -5000, 100)
    assert math.isclose(one["breakeven_pct"], 100 * (40000 / 17500 - 1))
    assert out["arms"]["none"]["gain"] == 0 and out["arms"]["none"]["breakeven_pct"] is None
    assert out["profit_def"]["cost_source"] == "B5 최고 원가" and out["profit_def"]["share_source"] == "유형별 기본값(가정)"
    assert two["share_pct"] == 50 and out["arms"]["none"]["share_pct"] == 0


def test_each_benefit_uses_its_own_default_share_until_one_is_given():
    p = one_item(shares={"gift_2p1": .9})
    out = tools.compare_benefits("000001", payload=p)
    assert math.isclose(out["arms"]["gift_2p1"]["gain"], 120000 - 90000 + .9 * 30000 - 40000) and out["arms"]["gift_nm"]["gain"] == 4500
    assert math.isclose(out["arms"]["gift_2p1"]["share_pct"], 90) and out["decision"]["default_inputs"]
    typed = tools.compare_benefits("000001", supplier_share=.5, payload=p)
    assert typed["arms"]["gift_2p1"]["gain"] == 5000 and not typed["decision"]["default_inputs"]
    assert typed["profit_def"]["share_source"] == "모든 혜택에 사용자 입력값"
    old = one_item()
    old.model["meta"].pop("supplier_share_default")
    assert tools.compare_benefits("000001", payload=type(old).from_dicts(old.model, old.analysis))["arms"]["gift_2p1"]["share_pct"] == 0


def test_cost_and_benefit_use_the_recorded_quantity_when_units_are_paid_units():
    p = one_item()
    p.meta.update({"unit_basis": "paid", "goods_per_paid": {"gift_1p1": 1.25}})
    out = tools.compare_benefits("000001", payload=p)
    one, two = out["arms"]["gift_1p1"], out["arms"]["gift_2p1"]
    # 200 paid units record 250 goods: benefit 250,000 − 110,000, cost 250 × 600, half of the benefit comes back.
    assert (one["goods"], one["benefit"], one["profit"], one["gain"]) == (250, 140000, 30000, -10000)
    assert math.isclose(one["breakeven_pct"], 100 * (40000 / (150 * 100) - 1)) and one["lift_pct"] == 100
    assert (two["goods"], two["gain"]) == (150, 5000) and out["arms"]["none"]["goods"] == 100
    assert out["profit_def"]["unit_basis"] == "paid"


def test_stock_check_counts_the_free_units_that_leave_the_shelf():
    p = one_item()
    p.meta["stock_per_paid"] = {"gift_1p1": 1.9}
    out = tools.check_limits("000001", stock=300, payload=p)["arms"]
    # 1+1: P80 of 230 paid units takes 437 off the shelf; 2+1 has no factor here and needs its 170.
    assert math.isclose(out["gift_1p1"]["stock_need"], 437) and math.isclose(out["gift_1p1"]["stock_short"], 137)
    assert out["gift_1p1"]["violations"] == ["재고"] and out["gift_1p1"]["p80"] == 230
    assert (out["gift_2p1"]["stock_need"], out["gift_2p1"]["stock_short"], out["gift_2p1"]["violations"]) == (170, 0, [])


def test_benefits_resting_on_few_products_are_labelled_not_excluded():
    from agent.verify import judge
    p = one_item()
    p.model["influence"] = {"gift_nm": {"sensitive": True}, "gift_2p1": {"sensitive": False}, "pay": {"sensitive": True}}
    compare = tools.compare_benefits("000001", payload=p)
    assert compare["arms"]["gift_nm"]["few_items"] and not compare["arms"]["gift_2p1"]["few_items"] and not compare["arms"]["none"]["few_items"]
    verdict = judge(compare, tools.check_limits("000001", payload=p))
    assert verdict["badges"]["gift_nm"] == ["소수 상품에 민감"] and verdict["ranked"][:2] == ["gift_2p1", "gift_nm"]
    home = tools.simulate_homeshop(1000, 49000, 28000, gift_kind="separate_gift", payload=p)["arms"]
    assert "소수 상품에 민감" in home["card"]["lift_source"] and "소수 상품에 민감" not in home["gift"]["lift_source"]


def test_ranking_keeps_only_supported_benefits_in_range():
    out = tools.compare_benefits("000001", current_plan="gift_1p1", payload=one_item())
    assert out["ranking"] == {"ranked": ["gift_2p1", "gift_nm", "gift_1p1"], "outside": ["disc_uncond"],
                              "best": "gift_2p1", "second": "gift_nm", "gap": 500}
    assert out["arms"]["gift_2p1"]["vs_current_gain"] == 10000 and out["arms"]["gift_2p1"]["vs_current_units"] == -50
    assert out["decision"]["default_inputs"] and out["decision"]["p_best_pct"] == 80
    narrow = tools.compare_benefits("000001", alternatives=["none", "gift_1p1"], payload=one_item())
    assert narrow["ranking"]["ranked"] == ["gift_1p1"] and set(narrow["arms"]) == {"none", "gift_1p1"}


def test_cost_and_share_sources():
    custom = tools.compare_benefits("000001", unit_cost=700, supplier_share=.3, payload=one_item())
    assert custom["profit_def"]["cost_source"] == "사용자 입력" and custom["profit_def"]["share_source"] == "모든 혜택에 사용자 입력값"
    assert not custom["decision"]["default_inputs"]
    assert custom["arms"]["gift_2p1"]["gain"] == (120000 - 150 * 700 + .3 * 30000) - (100000 - 100 * 700)
    unknown = tools.compare_benefits("000001", payload=one_item(cost=None))
    assert unknown["profit_def"]["unit_cost"] == 700 and unknown["profit_def"]["cost_source"] == "가정(정상가의 70%)"
    assert not unknown["decision"]["default_inputs"]


def test_limits_flag_stock_budget_margin_and_breakeven():
    out = tools.check_limits("000001", stock=160, budget=20000, min_margin_pct=35, payload=one_item())
    two, one, nm = (out["arms"][arm] for arm in ("gift_2p1", "gift_1p1", "gift_nm"))
    assert (two["stock_short"], two["budget_over"], two["violations"]) == (10, 10000, ["재고", "예산"])
    assert math.isclose(two["margin_pct"], 37.5) and not two["below_breakeven"]
    assert one["violations"] == ["재고", "예산", "마진"] and one["below_breakeven"]
    assert nm["violations"] == [] and nm["stock_short"] == 0 and nm["budget_over"] == 0
    loose = tools.check_limits("000001", payload=one_item())
    assert loose["unchecked"] == ["stock", "budget", "min_margin_pct"] and loose["arms"]["gift_2p1"]["violations"] == []


def test_plan_test_reproduces_the_main_round_table():
    table = {"same_item": {20: 27, 50: 16, 100: 11, 200: 8}, "different_items": {20: 36, 50: 21, 100: 15, 200: 10}}
    for design, row in table.items():
        for rounds, mde in row.items():
            out = tools.plan_test(10, 0, rounds_per_arm=rounds, design=design, payload=one_item())
            assert round(out["mde_pct"]) == mde
            assert abs(tools.plan_test(out["mde_pct"], 0, design=design, payload=one_item())["required_rounds"] - rounds) <= 1
    assert tools.plan_test(20, 20, payload=one_item())["required_rounds"] is None


def test_homeshop_matches_dashboard_default_scenario():
    out = tools.simulate_homeshop(1000, 49000, 28000, card_rate=.05, card_take_up=.65, company_share=.6, gift_cost=3200,
                                  card_lift_pct=10, gift_lift_pct=13, combined_lift_pct=18, stock=1250, budget=4_000_000,
                                  min_margin_pct=30, payload=one_item())
    card, gift, both = (out["arms"][arm] for arm in ("card", "gift", "both"))
    assert card["orders"] == 1100 and math.isclose(card["benefit_cost"], 1_051_050) and math.isclose(card["delta"], 1_048_950)
    assert (gift["orders"], gift["benefit_cost"], gift["delta"]) == (1130, 3_616_000, -886_000)
    assert both["violations"] == ["예산"]
    assert out["ranking"]["ranked"] == ["card", "none", "gift"] and math.isclose(out["ranking"]["gap"], 1_048_950)


def test_homeshop_default_lifts_come_from_the_store_proxy():
    out = tools.simulate_homeshop(1000, 49000, 28000, gift_kind="separate_gift", payload=one_item())
    assert (out["arms"]["card"]["lift_pct"], out["arms"]["gift"]["lift_pct"]) == (2.7, 12.2)
    assert math.isclose(out["arms"]["both"]["lift_pct"], 14.9) and "가정" in out["arms"]["gift"]["lift_source"]
    assert tools.simulate_homeshop(1000, 49000, 28000, gift_kind="extra_unit", payload=one_item())["arms"]["gift"]["lift_pct"] == 35.4
    try:
        tools.simulate_homeshop(1000, 49000, 28000, payload=one_item())
    except tools.NeedInput as error:
        assert error.fields == ["gift_kind"]
    else:
        raise AssertionError("a gift comparison without the gift kind must ask for it")


def test_find_item_and_out_of_range():
    p = one_item()
    assert tools.find_item("초코 쿠키", payload=p)["candidates"][0]["id"] == "000001"
    assert tools.find_item("000001", payload=p)["total"] == 1
    missing = tools.find_item("없는상품", payload=p)
    assert missing["total"] == 0 and "기준수요 근거" in missing["reason"]
    try:
        tools.compare_benefits("999999", payload=p)
    except tools.OutOfRange:
        pass
    else:
        raise AssertionError("an item outside the dashboard range must not be compared")


def test_evidence_carries_history_and_diagnosis():
    out = tools.get_evidence("000001", payload=one_item())
    assert out["history"][0]["effect_units"] == 50 and math.isclose(out["history"][0]["pred_error_pct"], 100 * (140 / 150 - 1))
    assert out["types"]["gift_1p1"]["diagnosis"]["revenue"]["diagnosis"] == "사전 추세"
    assert out["types"]["gift_1p1"]["diagnosis"]["units"]["effect_units"] == 1601 and "effect" in out["types"]["gift_1p1"]["diagnosis"]["revenue"]
    assert out["types"]["pay"]["events"] == 21 and out["types"]["gift_2p1"]["wape_units"] == 17.0
    assert out["types"]["gift_1p1"]["diagnosis"]["revenue"]["diagnosis_label"] == "사전 추세"       # no sensitivity in this payload
    p = one_item()
    p.analysis["pretrend_sensitivity"] = [
        {"arm": "gift_1p1", "outcome": "revenue", "breakdown_Mbar": 10.2, "sensitive": False},
        {"arm": "gift_1p1", "outcome": "units", "breakdown_Mbar": 22.6, "sensitive": False},
        {"arm": "gift_combo", "outcome": "units", "breakdown_Mbar": .2, "sensitive": True}]
    types = tools.get_evidence(payload=p)["types"]
    assert types["gift_1p1"]["diagnosis"]["revenue"]["diagnosis_label"] == "사전 추세 신호 있음, 민감도 견고"
    assert types["gift_1p1"]["diagnosis"]["units"]["diagnosis_label"] == "이상 신호 미검출"
    assert types["gift_combo"]["diagnosis"]["units"] == {"diagnosis": None, "breakdown_mbar": .2, "sensitive": True, "diagnosis_label": "민감도 취약"}
    assert tools.get_proxy_card("P3", payload=one_item())["cards"][0]["id"] == "P3"
    assert tools.get_proxy_card("매진", payload=one_item())["cards"][0]["id"] == "P3"


def test_every_item_of_the_real_payload_compares():
    p = load()
    assert len(p.items) == p.meta["eligible_items"] and p.data_version.startswith(p.meta["decision_day"])
    for item_id in p.items:
        out = tools.compare_benefits(item_id, payload=p)
        limits = tools.check_limits(item_id, stock=out["arms"]["none"]["units"], payload=p)
        assert out["data_version"] == limits["data_version"] == p.data_version
        for row in out["arms"].values():
            assert all(value is None or math.isfinite(value) for value in row.values() if isinstance(value, (int, float)))
