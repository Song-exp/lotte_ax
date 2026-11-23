"""Condition object (docs/에이전트_설계.md 3.2) as a validated plain dict, so the core runs on the standard library.

Rates are fractions (0–1); lifts and margins are percent. Every change makes a new version and records its source.
"""

import copy

from agent.names import BENEFITS

ARMS = ("none", *BENEFITS)
GIFT_KINDS = ("extra_unit", "separate_gift")
USER = "사용자 입력"
NUMBERS = {
    "constraints": {"stock": (0, None), "budget": (0, None), "min_margin_pct": (0, 100)},
    "profit_inputs": {"unit_cost": (0, None), "supplier_share": (0, 1)},
    "homeshop_inputs": {
        "base_orders": (0, None), "price": (0, None), "unit_cost": (0, None), "card_rate": (0, 1), "card_take_up": (0, 1),
        "company_share": (0, 1), "gift_cost": (0, None), "return_rate": (0, 1), "card_lift_pct": (-100, 1000),
        "gift_lift_pct": (-100, 1000), "combined_lift_pct": (-100, 1000)},
}
TOP = ("mode", "item_id", "decision_day", "current_plan", "alternatives")


class ConditionError(ValueError):
    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


def new_condition() -> dict:
    condition = {"version": 1, "mode": "store", "item_id": None, "decision_day": None, "current_plan": "none",
                 "alternatives": list(ARMS), "source": {}}
    for group, fields in NUMBERS.items():
        condition[group] = dict.fromkeys(fields)
    condition["constraints"]["stock_quantile"] = "P80"
    condition["homeshop_inputs"]["gift_kind"] = None
    return condition


def validate(condition: dict) -> dict:
    if condition["mode"] not in ("store", "homeshop"):
        raise ConditionError("mode", "store 또는 homeshop이어야 합니다")
    if condition["current_plan"] not in ARMS:
        raise ConditionError("current_plan", "알 수 없는 혜택입니다")
    alternatives = condition["alternatives"]
    if not isinstance(alternatives, list) or not alternatives or any(arm not in ARMS for arm in alternatives):
        raise ConditionError("alternatives", "비교할 혜택 목록이 올바르지 않습니다")
    if condition["item_id"] is not None and not isinstance(condition["item_id"], str):
        raise ConditionError("item_id", "상품 코드는 문자열이어야 합니다")
    if condition["constraints"]["stock_quantile"] != "P80":
        raise ConditionError("stock_quantile", "재고 판정은 P80 판매 기준만 지원합니다")
    if condition["homeshop_inputs"]["gift_kind"] not in (None, *GIFT_KINDS):
        raise ConditionError("gift_kind", "본품 추가(extra_unit) 또는 별도 사은품(separate_gift)이어야 합니다")
    for group, fields in NUMBERS.items():
        for field, (low, high) in fields.items():
            value = condition[group][field]
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConditionError(field, "숫자여야 합니다")
            if value < low or (high is not None and value > high):
                raise ConditionError(field, f"{low} 이상" + (f" {high} 이하" if high is not None else "") + "여야 합니다")
    return condition


def patched(condition: dict, patch: dict, source: str = USER) -> dict:
    """A new validated version with `patch` merged in; the fields that changed are recorded in `source`."""
    new = copy.deepcopy(condition)
    changed = []
    for key, value in patch.items():
        if key in NUMBERS and isinstance(value, dict):
            for field, entry in value.items():
                if field not in new[key]:
                    raise ConditionError(f"{key}.{field}", "알 수 없는 항목입니다")
                if new[key][field] != entry:
                    new[key][field] = entry
                    changed.append(field)
        elif key in TOP:
            if new[key] != value:
                new[key] = value
                changed.append(key)
        else:
            raise ConditionError(key, "알 수 없는 항목입니다")
    validate(new)
    if changed:
        new["version"] = condition["version"] + 1
        new["source"].update(dict.fromkeys(changed, source))
    return new
