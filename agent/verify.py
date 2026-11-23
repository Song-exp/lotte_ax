"""Checks around the answer (docs/에이전트_설계.md 3.5): `judge` fixes what may be said before the LLM writes,
`check_answer` compares what it wrote against the tool results."""

import re

from agent.names import ARM_NAMES
from agent.refs import bare_numbers, render

MODEL = "모델 예측"
LIMIT_NAMES = {"stock": "재고", "budget": "예산", "min_margin_pct": "최소 마진"}
# "현재안보다 이익이 늘어난다" is not supported (A4): answers give the expected difference and its interval instead.
FORBIDDEN = (
    (re.compile(r"이익[이은을도]?\s*(?:더\s*)?(?:늘어|증가|개선)"), "이익 개선을 단정하는 표현"),
    (re.compile(r"보장"), "보장 표현"),
)


def judge(compare: dict, limits: dict | None = None) -> dict:
    """Recommendable alternatives, badges and how certain the top rank is, from tool results alone."""
    arms = compare["arms"]
    badges, excluded = {}, {}
    for arm, row in arms.items():
        if arm == "none":
            continue
        why = [reason for reason, hit in ((row["support"], row["support"] != MODEL),
                                          ("참고(외삽)", not row["in_range"]),
                                          ("원가 없음", row["gain"] is None)) if hit]
        limit = limits["arms"].get(arm) if limits else None
        if limit and limit["violations"]:
            why.append("제약 위반(" + "·".join(limit["violations"]) + ")")
        badges[arm] = why + (["손익분기 미달"] if limit and limit["below_breakeven"] else [])
        if row.get("few_items"):        # shown, not excluded: the dashboard labels it the same way
            badges[arm].append("소수 상품에 민감")
        if why:
            excluded[arm] = why
    ranked = sorted((arm for arm in badges if arm not in excluded), key=lambda arm: -arms[arm]["gain"])
    best = ranked[0] if ranked else None
    second = ranked[1] if len(ranked) > 1 else None
    d = compare["decision"]
    stability = {}
    if second is None:
        certainty, reason = "비교 근거 없음", (
            "비교 가능한 혜택이 하나뿐이라 기준수요와 해당 혜택 효과만 제공합니다." if best
            else "비교 가능 범위 안에 근거 있는 대안이 없습니다.")
    elif d is None:
        certainty, reason = "판정 불가", "이 상품에는 순위 안정성 수치가 없습니다."
    elif not d["default_inputs"]:
        certainty, reason = "판정 불가", "안정성 수치는 기본 원가·기본 분담률로만 계산돼 있습니다."
    elif (d["best"], d["second"]) != (best, second):
        certainty, reason = "판정 불가", "지금의 1·2순위가 안정성 수치를 계산한 순위와 달라 그 수치를 쓰지 않습니다."
    else:
        uncertain = d["gap_low"] <= 0
        certainty = "차이 불확실" if uncertain else "차이 확실"
        reason = "1·2순위 이익 차이의 95% 구간이 0을 포함합니다." if uncertain else "1·2순위 이익 차이의 95% 구간이 0 밖입니다."
        stability = {"p_best_pct": d["p_best_pct"], "gap_low": d["gap_low"], "gap_high": d["gap_high"],
                     "basis": "모델 재학습 기준"}
    profit = compare["profit_def"]
    notes = [f"협력사 분담률 {profit['share_source']}", f"원가 출처: {profit['cost_source']}"]
    if profit.get("unit_basis") == "paid":
        notes.append("예상 판매는 돈을 낸 수량입니다(증정분 제외)")
    if limits is None:
        notes.append("제약 미입력")
    elif limits["unchecked"]:
        notes.append("제약 미입력: " + ", ".join(LIMIT_NAMES[name] for name in limits["unchecked"]))
    return {
        "tool": "judge", "data_version": compare["data_version"],
        "status": "ranked" if second else "single" if best else "none",
        "ranked": ranked, "best": best, "second": second,
        "best_name": ARM_NAMES[best] if best else None, "second_name": ARM_NAMES[second] if second else None,
        "gap": arms[best]["gain"] - arms[second]["gain"] if second else None,
        # A negative gain means the no-promotion plan has the higher expected profit.
        "best_below_no_promo": bool(best) and arms[best]["gain"] < 0,
        "certainty": certainty, "certainty_reason": reason, **stability,
        "needs_plan_test": certainty == "차이 불확실",
        "plan_test_lifts": {arm: arms[arm]["lift_pct"] for arm in (best, second)} if second else None,
        "excluded": excluded, "badges": badges, "notes": notes,
    }


def check_answer(text: str, results: dict, user_numbers=()) -> dict:
    """Problems in an LLM-written passage: unresolved keys, numbers typed directly, forbidden claims."""
    rendered, missing = render(text, results)
    problems = [f"없는 참조 키: {key}" for key in missing]
    problems += [f"참조 키 없이 쓴 숫자: {number}" for number in bare_numbers(text, user_numbers)]
    problems += [label for pattern, label in FORBIDDEN if pattern.search(text)]
    return {"ok": not problems, "rendered": rendered, "problems": problems}
