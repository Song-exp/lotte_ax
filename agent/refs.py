"""Reference keys (docs/에이전트_설계.md 5.3): answers name a tool value as {{tool.path}} and the server fills it in.

Formats follow the dashboard (app.js `amount`, `percent`): money in 만 원 with one decimal, quantities as integers.
"""

import re
from decimal import ROUND_HALF_UP, Decimal

REF = re.compile(r"\{\{\s*([^{}\s]+)\s*\}\}")
QTY = {"units", "goods", "stock_need", "p10", "p80", "p90", "stock_short", "vs_current_units", "did_baseline_units", "effect_units",
       "low_units", "high_units", "rolling_pred_units", "w1", "w2", "w3", "w4", "stock"}
MONEY = {"revenue", "benefit", "profit", "gain", "vs_current_gain", "budget_over", "gap", "gap_low", "gap_high",
         "gross", "benefit_cost", "delta", "budget", "effect", "low", "high"}
WON = {"unit_cost", "price"}
COUNT = {"events", "orders", "rolling_events", "candidates", "total"}
ROUNDS = {"required_rounds", "rounds_per_arm"}
SIGNED = {"gain", "vs_current_units", "vs_current_gain", "gap", "gap_low", "gap_high", "delta", "effect_units",
          "lift_pct", "breakeven_pct", "pred_error_pct", "lift_units_pct", "lift_revenue_pct", "mde_pct"}
# Numbers a sentence may carry without a key: benefit names, ranks, quantiles, the 95% level, the 28-day window, dates.
ALLOWED = re.compile(r"\d\+\d|P(?:10|50|80|90)|95\s?%|28일|\d순위|[1-4]안|\d{4}-\d{2}-\d{2}"
                     r"|\d{4}년(?:\s?\d{1,2}월(?:\s?\d{1,2}일)?)?")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _fixed(value: float, digits: int, signed: bool) -> str:
    # Intl.NumberFormat rounds the exact binary value half away from zero; Decimal(float) keeps that exact value.
    rounded = Decimal(float(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    sign = "" if rounded == 0 else "-" if rounded < 0 else "+" if signed else ""
    return sign + f"{abs(rounded):,.{digits}f}"


def format_value(field: str, value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (str, bool)):
        return str(value)
    signed = field in SIGNED
    if field in MONEY:
        return _fixed(value / 10_000, 1, signed) + "만 원"
    if field in WON:
        return _fixed(value, 0, signed) + "원"
    if field in QTY:
        return _fixed(value, 0, signed) + "개"
    if field in COUNT:
        return _fixed(value, 0, signed) + "건"
    if field in ROUNDS:
        return _fixed(value, 0, signed) + "회차"
    if field.endswith("_pct") or field.startswith("wape"):
        return _fixed(value, 1, signed) + "%"
    return _fixed(value, 1, signed)


def resolve(results: dict, key: str):
    """Value at a dotted path such as compare.arms.gift_2p1.gain. Raises KeyError when the path is not there."""
    node = results
    for part in key.split("."):
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise KeyError(key)
    if isinstance(node, (dict, list)):
        raise KeyError(key)
    return node


def render(text: str, results: dict) -> tuple[str, list[str]]:
    """Text with every {{key}} replaced by its formatted value, and the keys that did not resolve."""
    missing = []

    def fill(match):
        key = match.group(1)
        try:
            return format_value(key.rsplit(".", 1)[-1], resolve(results, key))
        except KeyError:
            missing.append(key)
            return match.group(0)

    return REF.sub(fill, text), missing


def bare_numbers(text: str, user_numbers=()) -> list[str]:
    """Numbers written directly in a sentence that are neither allowed vocabulary nor something the user said."""
    said = {str(number).replace(",", "") for number in user_numbers}
    plain = ALLOWED.sub(" ", REF.sub(" ", text))
    return [number for number in NUMBER.findall(plain) if number.replace(",", "") not in said]
