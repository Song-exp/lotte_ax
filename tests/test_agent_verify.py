"""Verdict rules (3.5) and the answer check, on the one-item payload from test_agent_tools."""
from agent import tools
from agent.refs import bare_numbers, format_value, render
from agent.verify import check_answer, judge
from tests.test_agent_tools import one_item


def verdict(payload=None, limits=None, **kwargs):
    p = payload or one_item()
    compare = tools.compare_benefits("000001", payload=p, **kwargs)
    return judge(compare, tools.check_limits("000001", payload=p, **limits) if limits is not None else None)


def test_uncertain_top_rank_asks_for_a_test_plan():
    out = verdict(limits={})
    assert (out["status"], out["best"], out["second"], out["gap"]) == ("ranked", "gift_2p1", "gift_nm", 500)
    assert out["certainty"] == "차이 불확실" and out["needs_plan_test"] and out["p_best_pct"] == 80
    assert {arm: round(lift, 6) for arm, lift in out["plan_test_lifts"].items()} == {"gift_2p1": 50, "gift_nm": 30}
    assert out["excluded"] == {"disc_uncond": ["참고(외삽)"], "disc_cond": ["대분류 사례 없음"], "gift_combo": ["근거 부족"]}
    assert "손익분기 미달" in out["badges"]["gift_1p1"] and "gift_1p1" not in out["excluded"]
    assert "제약 미입력: 재고, 예산, 최소 마진" in out["notes"]


def test_clear_gap_is_reported_as_clear():
    out = verdict(one_item(decision=("gift_2p1", "gift_nm", .97, 100.0, 9000.0, 3)))
    assert out["certainty"] == "차이 확실" and not out["needs_plan_test"] and "제약 미입력" in out["notes"]


def test_constraint_violation_removes_the_benefit_and_voids_stability():
    out = verdict(limits={"stock": 160})
    assert out["excluded"]["gift_2p1"] == ["제약 위반(재고)"] and out["excluded"]["gift_1p1"] == ["제약 위반(재고)"]
    assert (out["status"], out["best"], out["certainty"]) == ("single", "gift_nm", "비교 근거 없음")
    moved = verdict(limits={"stock": 180})          # 2+1 fits (P80 170), 1+1 does not: the order itself is unchanged
    assert (moved["best"], moved["second"], moved["certainty"]) == ("gift_2p1", "gift_nm", "차이 불확실")
    swapped = verdict(limits={"budget": 20000})     # 2+1 costs 30,000: N+M becomes the only benefit left in budget
    assert (swapped["best"], swapped["status"]) == ("gift_nm", "single")


def test_stability_is_not_used_off_the_default_cost_or_share():
    assert verdict(unit_cost=650)["certainty"] == "판정 불가"
    assert verdict(supplier_share=.3)["certainty"] == "판정 불가"
    assert verdict(one_item(decision=None))["certainty"] == "판정 불가"
    reordered = verdict(one_item(decision=("gift_nm", "gift_2p1", .6, -1.0, 1.0, 3)))
    assert reordered["certainty"] == "판정 불가" and "p_best_pct" not in reordered


def test_single_or_no_alternative_gives_no_comparison():
    one = verdict(alternatives=["none", "gift_2p1"])
    assert (one["status"], one["second"], one["certainty"]) == ("single", None, "비교 근거 없음")
    none = verdict(alternatives=["none", "disc_uncond"])
    assert (none["status"], none["best"], none["best_below_no_promo"]) == ("none", None, False)
    losing = verdict(alternatives=["none", "gift_1p1"])
    assert losing["best"] == "gift_1p1" and losing["best_below_no_promo"]


def test_formats_follow_the_dashboard():
    assert format_value("gain", 12_345_678) == "+1,234.6만 원" and format_value("revenue", 12_345_678) == "1,234.6만 원"
    assert format_value("gain", -500) == "-0.1만 원" and format_value("gain", 400) == "0.0만 원"
    assert format_value("units", 2499.5) == "2,500개" and format_value("vs_current_units", -50) == "-50개"
    assert format_value("lift_pct", 33.349) == "+33.3%" and format_value("margin_pct", 37.5) == "37.5%"
    assert format_value("unit_cost", 720) == "720원" and format_value("required_rounds", 32) == "32회차"
    assert format_value("gain", None) == "—"


def test_answer_numbers_must_come_through_reference_keys():
    p = one_item()
    results = {"compare": tools.compare_benefits("000001", payload=p), "limits": tools.check_limits("000001", stock=160, payload=p)}
    good = "범위 안 1순위는 2+1이고 무행사 대비 {{compare.arms.gift_2p1.gain}}입니다. P80 판매는 {{limits.arms.gift_2p1.p80}}입니다."
    out = check_answer(good, results)
    assert out["ok"] and out["rendered"] == "범위 안 1순위는 2+1이고 무행사 대비 +0.5만 원입니다. P80 판매는 170개입니다."
    assert check_answer("2+1이 0.5만 원 높습니다.", results)["problems"] == ["참조 키 없이 쓴 숫자: 0.5"]
    assert check_answer("{{compare.arms.gift_9p9.gain}}", results)["problems"] == ["없는 참조 키: compare.arms.gift_9p9.gain"]
    assert check_answer("{{compare.arms}}", results)["problems"] == ["없는 참조 키: compare.arms"]
    assert not check_answer("현재안보다 이익이 늘어납니다.", results)["ok"]
    assert not check_answer("이익 개선을 보장합니다.", results)["ok"]
    assert check_answer("재고 160개 기준으로 2+1은 부족합니다.", results, user_numbers=[160])["ok"]
    assert not check_answer("재고 160개 기준으로 2+1은 부족합니다.", results)["ok"]


def test_allowed_vocabulary_is_not_a_bare_number():
    text = "1+1과 2+1 중 1순위, P10–P90 구간, 95% 구간, 첫 28일, 2025-12-01 기준, 4안 비교"
    assert bare_numbers(text) == []
    assert bare_numbers("약 3,200개, 12.5%") == ["3,200", "12.5"]
    assert render("{{a.b}} / {{a.c}}", {"a": {"b": "2+1"}}) == ("2+1 / {{a.c}}", ["a.c"])
