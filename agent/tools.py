"""Deterministic tools (docs/에이전트_설계.md 3.4). Each reads the payload and returns every number an answer may use.

The store-mode profit and the home-shopping scenario mirror dashboard/md-promo-site/dist (compare.js `options`,
app.js `evaluateScenario`); tests/test_agent_parity.py runs both and compares them.
"""

import math

from agent.names import ARM_NAMES
from agent.payload import Payload, load

SUPPORT = ("모델 예측", "대분류 사례 없음", "근거 부족")
PROFIT_FORMULA = "증분 매출총이익 = 증분 매출 − 증분 수량 × 평소 원가 + 협력사 분담률 × 혜택액"
# 본선_분석계획 4장: log-effect SD of convenience-store events, two-sided 5%, power 80%.
SIGMA = {"same_item": 0.267, "different_items": 0.345}
Z = 1.96 + 0.84
# 홈쇼핑_전이_재보정 1장: which store benefit supplies the default order lift.
LIFT_PROXY = {"card": "pay", "separate_gift": "gift_combo", "extra_unit": "gift_2p1"}


class OutOfRange(LookupError):
    """The item is not in the dashboard range, so there is no baseline to compare from."""


class NeedInput(ValueError):
    """A required input is missing; the orchestrator asks the user for `fields`."""

    def __init__(self, fields: list[str], message: str):
        super().__init__(message)
        self.fields = fields


def js_round(value: float) -> int:
    return math.floor(value + 0.5)  # Math.round


def _result(payload: Payload, tool: str, **body) -> dict:
    return {"tool": tool, "data_version": payload.data_version, **body}


def _item(payload: Payload, item_id: str) -> dict:
    item = payload.items.get(item_id)
    if item is None:
        raise OutOfRange(f"상품 {item_id}은(는) 대시보드 범위({payload.meta['decision_day']} 기준 "
                         f"{len(payload.items):,}개)에 없습니다. 기준수요 근거가 없어 비교하지 않습니다.")
    return item


def _label(item: dict) -> dict:
    return {"id": item["id"], "name": item["name"], "category": item["category"], "large": item["large"]}


def _unit_price(item: dict) -> float | None:
    units, revenue = item["base"]
    return item["price"] if item["price"] is not None else revenue / units if units > 0 else None


def _profit_inputs(payload: Payload, item: dict, unit_cost: float | None, supplier_share: float | None) -> dict:
    price = _unit_price(item)
    assumed = js_round(price * .7) if price else None       # the dashboard's prefilled cost when none is on file
    default = item["cost"] if item["cost"] is not None else assumed
    cost = default if unit_cost is None else unit_cost
    if cost is None:
        cost_source = "원가 없음"
    elif item["cost"] is not None and cost == item["cost"]:
        cost_source = item["costSource"]
    elif unit_cost is None:
        cost_source = "가정(정상가의 70%)"
    else:
        cost_source = "사용자 입력"
    return {
        "formula": PROFIT_FORMULA, "price": price, "unit_cost": cost, "cost_source": cost_source,
        # No share given: each benefit uses its own default share. A given share applies to every benefit.
        "share_source": "유형별 기본값(가정)" if supplier_share is None else "모든 혜택에 사용자 입력값",
        "unit_basis": payload.meta.get("unit_basis"),
        "supplier_share": supplier_share,
        # A1 stability numbers exist only for the payload cost and the default shares.
        "default_inputs": item["cost"] is not None and cost == item["cost"] and supplier_share is None,
    }


def _rows(payload: Payload, item: dict, cost: float | None, given_share: float | None, price: float | None) -> dict:
    base_units, base_revenue = item["base"]
    base_profit = None if cost is None else base_revenue - base_units * cost
    rows = {"none": {"units": base_units, "revenue": base_revenue, "p10": None, "p80": base_units, "p90": None,
                     "support": None, "in_range": True}}
    for k, arm in enumerate(payload.arms):
        units, revenue, p10, p80, p90, support = item["arms"][k]
        rows[arm] = {"units": units, "revenue": revenue, "p10": p10, "p80": p80, "p90": p90,
                     "support": SUPPORT[support], "in_range": bool(item["range"][k])}
    for arm, row in rows.items():
        units, revenue = row["units"], row["revenue"]
        share = 0.0 if arm == "none" else payload.default_share(arm) if given_share is None else given_share
        row["share_pct"] = 100 * share
        # Units are paid units. Cost and benefit use the recorded quantity = paid units × goods per paid unit.
        goods = row["goods"] = units if arm == "none" else units * payload.goods_per_paid(arm)
        # Stock is used up by everything that leaves the shelf, free units included (compare.js `stockNeed`).
        row["stock_need"] = row["p80"] if arm == "none" else row["p80"] * payload.stock_per_paid(arm)
        row["few_items"] = arm != "none" and payload.few_items(arm)
        row["benefit"] = 0.0 if arm == "none" else None if price is None else max(goods * price - revenue, 0)
        row["profit"] = None if cost is None else revenue - goods * cost + share * (row["benefit"] or 0)
        row["gain"] = None if row["profit"] is None else row["profit"] - base_profit
        row["lift_pct"] = 100 * (units / base_units - 1) if base_units > 0 else None
        margin_unit = None if row["profit"] is None or not units > 0 else row["profit"] / units    # per paid unit
        row["breakeven_pct"] = None if (margin_unit is None or margin_unit <= 0 or base_units <= 0
                                        or arm == "none") else 100 * (base_profit / (margin_unit * base_units) - 1)
    return rows


def _chosen(payload: Payload, alternatives) -> list[str]:
    return [arm for arm in payload.arms if alternatives is None or arm in alternatives]


def find_item(query: str = "", category: str | None = None, limit: int = 8, payload: Payload | None = None) -> dict:
    p = payload or load()
    exact = p.items.get(query.strip())
    tokens = [token.lower() for token in query.split()]
    hits = [exact] if exact else [
        item for item in p.model["items"]
        if (category is None or item["category"] == category)
        and all(token in "".join(item["name"].split()).lower() for token in tokens)]
    hits.sort(key=lambda item: -item["base"][0])
    # A miss is first of all a search miss; only a correctly named product can be called out of range.
    reason = None if hits else (
        f"\"{query.strip()}\"와(과) 이름이 맞는 상품을 대시보드 범위({p.meta['decision_day']} 기준 {len(p.items):,}개)에서 "
        "찾지 못했습니다. 이름 일부나 상품 코드로 다시 찾아 주세요. 이름이 맞다면 신상품이거나 직전 28일 판매·사전 조건을 "
        "충족하지 못한 상품이어서 기준수요 근거가 없습니다.")
    return _result(p, "find_item", total=len(hits), reason=reason,
                   candidates=[{**_label(item), "price": _unit_price(item)} for item in hits[:limit]])


def get_baseline(item_id: str, payload: Payload | None = None) -> dict:
    p = payload or load()
    item = _item(p, item_id)
    return _result(p, "get_baseline", item=_label(item), units=item["base"][0], revenue=item["base"][1],
                   weeks=dict(zip(("w1", "w2", "w3", "w4"), item["weeks"])), price=_unit_price(item),
                   method=p.meta["best"]["baseline_model"], decision_day=p.meta["decision_day"])


def compare_benefits(item_id: str, alternatives: list[str] | None = None, current_plan: str = "none",
                     unit_cost: float | None = None, supplier_share: float | None = None,
                     payload: Payload | None = None) -> dict:
    p = payload or load()
    item = _item(p, item_id)
    inputs = _profit_inputs(p, item, unit_cost, supplier_share)
    rows = _rows(p, item, inputs["unit_cost"], inputs["supplier_share"], inputs["price"])
    if current_plan not in rows:
        raise ValueError(f"알 수 없는 현재안: {current_plan}")
    chosen = _chosen(p, alternatives)
    current = rows[current_plan]
    arms = {}
    for arm in dict.fromkeys(["none", *chosen, current_plan]):
        row = rows[arm]
        arms[arm] = {**row, "name": ARM_NAMES[arm], "vs_current_units": row["units"] - current["units"],
                     "vs_current_gain": None if row["gain"] is None or current["gain"] is None
                     else row["gain"] - current["gain"]}
    # Same rule as the dashboard: rank only benefits with a model prediction and comparable past cases.
    ranked = sorted((arm for arm in chosen if rows[arm]["gain"] is not None
                     and rows[arm]["support"] == SUPPORT[0] and rows[arm]["in_range"]),
                    key=lambda arm: -rows[arm]["gain"])
    d = item["decision"]
    decision = None if not d else {"best": d[0], "second": d[1], "p_best_pct": 100 * d[2], "gap_low": d[3],
                                   "gap_high": d[4], "candidates": d[5], "default_inputs": inputs["default_inputs"]}
    return _result(
        p, "compare_benefits", item=_label(item), current_plan=current_plan, profit_def=inputs, arms=arms,
        ranking={"ranked": ranked, "outside": [arm for arm in chosen if not rows[arm]["in_range"]],
                 "best": ranked[0] if ranked else None, "second": ranked[1] if len(ranked) > 1 else None,
                 "gap": rows[ranked[0]]["gain"] - rows[ranked[1]]["gain"] if len(ranked) > 1 else None},
        decision=decision)


def check_limits(item_id: str, stock: float | None = None, budget: float | None = None,
                 min_margin_pct: float | None = None, alternatives: list[str] | None = None,
                 unit_cost: float | None = None, supplier_share: float | None = None,
                 payload: Payload | None = None) -> dict:
    p = payload or load()
    item = _item(p, item_id)
    inputs = _profit_inputs(p, item, unit_cost, supplier_share)
    rows = _rows(p, item, inputs["unit_cost"], inputs["supplier_share"], inputs["price"])
    arms = {}
    for arm in _chosen(p, alternatives):
        row = rows[arm]
        short = None if stock is None else max(row["stock_need"] - stock, 0)
        over = None if budget is None or row["benefit"] is None else max(row["benefit"] - budget, 0)
        margin = None if row["profit"] is None or row["revenue"] <= 0 else 100 * row["profit"] / row["revenue"]
        violations = [name for name, hit in (
            ("재고", bool(short)), ("예산", bool(over)),
            ("마진", min_margin_pct is not None and (margin is None or margin < min_margin_pct))) if hit]
        arms[arm] = {
            "name": ARM_NAMES[arm], "p80": row["p80"], "stock_need": row["stock_need"], "stock_short": short, "benefit": row["benefit"],
            "budget_over": over, "lift_pct": row["lift_pct"], "breakeven_pct": row["breakeven_pct"],
            "margin_pct": margin, "violations": violations,
            # The dashboard's "손익" flag: the expected lift does not reach break-even (same as gain < 0).
            "below_breakeven": row["breakeven_pct"] is None or row["lift_pct"] is None
            or row["lift_pct"] < row["breakeven_pct"]}
    given = {"stock": stock, "budget": budget, "min_margin_pct": min_margin_pct}
    return _result(p, "check_limits", item=_label(item), inputs=given, arms=arms,
                   unchecked=[name for name, value in given.items() if value is None])


def get_evidence(item_id: str | None = None, arm: str | None = None, payload: Payload | None = None) -> dict:
    p = payload or load()
    history = []
    if item_id is not None:
        _item(p, item_id)
        for start, event_arm, actual, baseline, predicted in p.model["history"].get(item_id, []):
            history.append({"start": start, "arm": event_arm, "name": ARM_NAMES.get(event_arm, event_arm),
                            "units": actual, "did_baseline_units": baseline, "effect_units": actual - baseline,
                            "rolling_pred_units": predicted,
                            "pred_error_pct": 100 * (predicted / actual - 1) if actual > 0 else None})
    wape = {row["arm"]: row for row in p.model["validation"]["byArm"]}
    overall = {}
    for row in p.analysis["effects"]:
        if row["axis"] == "전체" and row["context"] == "전체":
            suffix = "_units" if row["outcome"] == "units" else ""       # units in 개, revenue in 원
            overall.setdefault(row["arm"], {})[row["outcome"]] = {
                "events": row["events"], "effect" + suffix: row["effect"], "low" + suffix: row["low"],
                "high" + suffix: row["high"], "lift_pct": row["lift_pct"], "diagnosis": row["diagnosis"],
                "recommendation_ready": row["recommendation_ready"]}
    # Parallel-trend sensitivity (B7): how many times the largest pre-period change a violation must be to overturn
    # the effect. Below 1 the estimate is sensitive; a pre-trend signal with a robust M̄ is not held back.
    for row in p.analysis.get("pretrend_sensitivity", []):
        entry = overall.setdefault(row["arm"], {}).setdefault(row["outcome"], {"diagnosis": None})
        entry["breakdown_mbar"], entry["sensitive"] = row["breakdown_Mbar"], row["sensitive"]
    for outcomes in overall.values():
        for entry in outcomes.values():
            signal = entry["diagnosis"] == "사전 추세"
            entry["diagnosis_label"] = (
                "민감도 취약" if entry.get("sensitive") else "사전 추세 신호 있음, 민감도 견고" if signal and "sensitive" in entry
                else entry["diagnosis"])
    types = {}
    for name in ([arm] if arm else sorted({*p.meta["arm_events"], *p.model["didLift"]})):
        lift = p.model["didLift"].get(name)
        types[name] = {
            "name": ARM_NAMES.get(name, name), "events": p.meta["arm_events"].get(name),
            "lift_units_pct": lift[0] if lift else None, "lift_revenue_pct": lift[1] if lift else None,
            "wape_units": wape[name]["wape_units"] if name in wape else None,
            # 06 type-level estimate and its diagnosis (441 fixed stores); absent for benefits added in 07.
            "diagnosis": overall.get(name)}
    best = p.meta["best"]
    return _result(p, "get_evidence", history=history, types=types, model={
        "baseline_model": best["baseline_model"], "effect_model": best["effect_model"],
        "wape_units": best["wape_units"], "reference_wape_units": p.meta["reference"]["wape_units"],
        "rolling_events": p.meta["rolling_events"]})


def simulate_homeshop(base_orders: float, price: float, unit_cost: float, card_rate: float = 0.0,
                      card_take_up: float = 0.0, company_share: float = 0.0, gift_cost: float = 0.0,
                      gift_kind: str | None = None, card_lift_pct: float | None = None,
                      gift_lift_pct: float | None = None, combined_lift_pct: float | None = None,
                      stock: float | None = None, budget: float | None = None, min_margin_pct: float | None = None,
                      return_rate: float | None = None, payload: Payload | None = None) -> dict:
    p = payload or load()
    if gift_lift_pct is None and gift_kind not in ("extra_unit", "separate_gift"):
        raise NeedInput(["gift_kind"], "사은품 종류(본품 추가 / 별도 사은품)에 따라 증가율 기본값이 다릅니다.")

    def default(kind):
        proxy = LIFT_PROXY[kind]
        few = ", 소수 상품에 민감" if p.few_items(proxy) else ""
        return p.model["didLift"][proxy][0], f"편의점 {ARM_NAMES[proxy]}의 수량 증가율(가정{few})"

    card_lift, card_source = (card_lift_pct, "사용자 입력") if card_lift_pct is not None else default("card")
    gift_lift, gift_source = (gift_lift_pct, "사용자 입력") if gift_lift_pct is not None else default(gift_kind)
    both_lift, both_source = (combined_lift_pct, "사용자 입력") if combined_lift_pct is not None else (
        card_lift + gift_lift, "두 단독 증가율의 합(가정)")
    baseline_profit = base_orders * (price - unit_cost)
    arms = {}
    for arm, lift, source, card, gift in (("none", 0.0, None, False, False), ("card", card_lift, card_source, True, False),
                                          ("gift", gift_lift, gift_source, False, True),
                                          ("both", both_lift, both_source, True, True)):
        orders = js_round(base_orders * (1 + lift / 100))
        gross = orders * price
        card_cost = gross * card_rate * card_take_up * company_share if card else 0.0
        gift_total = orders * gift_cost if gift else 0.0
        revenue = gross - card_cost
        profit = revenue - orders * unit_cost - gift_total
        margin = 100 * profit / revenue if revenue > 0 else None
        violations = [name for name, hit in (
            ("재고", stock is not None and orders > stock), ("예산", budget is not None and card_cost + gift_total > budget),
            ("이익률", min_margin_pct is not None and (margin is None or margin < min_margin_pct))) if hit]
        arms[arm] = {"name": ARM_NAMES[arm], "orders": orders, "gross": gross, "benefit_cost": card_cost + gift_total,
                     "delta": profit - baseline_profit, "margin_pct": margin, "lift_pct": lift, "lift_source": source,
                     "violations": violations}
    ranked = sorted((arm for arm in arms if not arms[arm]["violations"]), key=lambda arm: -arms[arm]["delta"])
    given = {"stock": stock, "budget": budget, "min_margin_pct": min_margin_pct}
    notes = ["모든 숫자는 입력 가정으로 계산한 값입니다."]
    if return_rate is not None:
        notes.append("반품률은 계산식이 정해지지 않아 반영하지 않았습니다.")
    return _result(
        p, "simulate_homeshop", arms=arms, transfer_state="편의점 가정", notes=notes,
        unchecked=[name for name, value in given.items() if value is None],
        ranking={"ranked": ranked, "best": ranked[0] if ranked else None,
                 "second": ranked[1] if len(ranked) > 1 else None,
                 "gap": arms[ranked[0]]["delta"] - arms[ranked[1]]["delta"] if len(ranked) > 1 else None})


def plan_test(lift_a_pct: float, lift_b_pct: float, rounds_per_arm: int | None = None,
              design: str = "same_item", payload: Payload | None = None) -> dict:
    """Rounds per benefit needed to tell two alternatives apart. It only counts rounds; nothing is assigned or run."""
    p = payload or load()
    if min(lift_a_pct, lift_b_pct) <= -100:
        raise ValueError("증가율은 -100%보다 커야 합니다.")
    sigma = SIGMA[design]
    delta = abs(math.log((1 + lift_a_pct / 100) / (1 + lift_b_pct / 100)))
    return _result(
        p, "plan_test", design=design, sigma=sigma,
        required_rounds=None if delta == 0 else math.ceil(2 * (Z * sigma / delta) ** 2),
        rounds_per_arm=rounds_per_arm,
        mde_pct=None if not rounds_per_arm else 100 * (math.exp(Z * sigma * math.sqrt(2 / rounds_per_arm)) - 1),
        notes=["편의점 행사의 잡음 수준을 홈쇼핑 회차에 그대로 쓴 가정입니다(본선 분석계획 4장).",
               "양측 5%, 검정력 80% 기준입니다."])


def get_proxy_card(experiment: str = "", payload: Payload | None = None) -> dict:
    p = payload or load()
    key = experiment.strip().lower()
    cards = [card for card in p.analysis["proxy"]
             if card["id"].lower() == key or (key and key in (card["pain"] + card["headline"]).lower())]
    return _result(p, "get_proxy_card", cards=cards, available=[card["id"] for card in p.analysis["proxy"]],
                   notes=["유형 평균 수준의 실험 결과입니다. 상품별 계산은 지원하지 않습니다."])
