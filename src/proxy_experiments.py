"""Homeshopping-proxy experiments (notebook 07) on top of the 06 design.

Setup only uses information known at onset: B5 registrations, pre-period sales, calendar.
"""

from datetime import date, timedelta
from pathlib import Path
import json

import numpy as np
import polars as pl

from src.causal_experiment import ARMS, START, Design, build_programs, read_daily

COMBO_ROLES = Path(__file__).resolve().parents[1] / "config/combo_gift_roles.json"
PROXY_ARMS = [*ARMS, "gift_combo", "gift_nm", "subscription"]
ARM_NAMES = {"gift_1p1": "1+1", "gift_2p1": "2+1", "disc_uncond": "단품할인", "disc_cond": "조건부할인",
             "pay": "결제할인 추가", "gift_combo": "콤보증정(별도 사은품)", "gift_nm": "기타 N+M 증정",
             "subscription": "구독행사"}
SUB_NAMES = {"bundle": "번들(수량 조건)", "tiered": "묶음 구간", "basket": "장바구니(금액 조건)"}
FESTIVALS = [(date(2025, 1, 28), date(2025, 1, 30)), (date(2025, 10, 5), date(2025, 10, 7))]


def _gift_side_rows():
    roles = json.loads(COMBO_ROLES.read_text(encoding="utf-8"))["gift_side"]
    pairs = [(int(code), item) for code, items in roles.items() for item in items]
    return pl.DataFrame({"event_code": [c for c, _ in pairs], "item": [i for _, i in pairs],
                         "gift_side": [True] * len(pairs)},
                        schema={"event_code": pl.Int64, "item": pl.String, "gift_side": pl.Boolean})


def proxy_promos(promo):
    """Relabel 06-excluded mechanisms as their own arms; other rows keep the 06 arm.

    A combo-gift event code lists the purchased items and the gift items with the same label. Only the
    purchased side is the `gift_combo` treatment. Reviewed gift-side rows (config/combo_gift_roles.json) and
    payment-conditional gifts get no arm; they still count as a promotion for the clean-window rule.
    """
    n_plus = pl.col("nm").str.extract(r"(\d+)\+(\d+)", 1).cast(pl.Int64)
    gift_side = pl.lit(False)
    if {"event_code", "item"} <= set(promo.columns):
        promo = promo.join(_gift_side_rows(), on=["event_code", "item"], how="left", maintain_order="left")
        gift_side = pl.col("gift_side").fill_null(False)
    pay_gift = pl.col("pay_gift").fill_null(False) if "pay_gift" in promo.columns else pl.lit(False)
    out = promo.with_columns(arm=pl.when((pl.col("sub") == "combo_gift") & gift_side).then(None)
                             .when(pl.col("sub") == "combo_gift").then(pl.lit("gift_combo"))
                             .when(pl.col("sub") == "subscription").then(pl.lit("subscription"))
                             .when(pl.col("arm").is_null() & (pl.col("group") == "gift") & n_plus.is_not_null()
                                   & ~pay_gift)
                             .then(pl.lit("gift_nm"))
                             .otherwise(pl.col("arm")))
    return out.drop("gift_side") if "gift_side" in out.columns else out


def build_design(root, paths, config, *, panel=None):
    """Full-data design: every store (incl. January-unclassified) and every SKU."""
    from src.causal_experiment import load_inputs

    items, promo, prices, audit = load_inputs(root, paths)
    promo = proxy_promos(promo)
    if panel is None:
        panel = read_daily(paths, items, include_unclassified=True, store_band_coverage=True)
    programs = build_programs(items, promo)
    design = Design(items, panel, programs, prices, excluded_category_groups=config["excluded_category_groups"])
    return items, promo, design, audit


def _band3(value, cuts, labels):
    return labels[int(np.searchsorted(cuts, value, side="right"))]


def event_attributes(design, promo, matches):
    """Onset-time attributes for each matched event (axes E3, E4, E5, E11, E12, R2)."""
    by_item = {k[0]: g for k, g in promo.group_by("item")}
    onsets = {}
    for e in design.programs.events:
        onsets.setdefault(e["i"], []).append(e["day"])
    any_promo = design.programs.any_promo
    category = design.category
    rows = []
    for r in matches:
        day, i = r["day"], r["i"]
        start = START + timedelta(days=day)
        regs = by_item[r["item"]].filter(pl.col("start") <= start + timedelta(days=27), pl.col("end") >= start)
        settles = sorted(set(regs["settle"].drop_nulls().to_list()))
        subs = sorted(set(regs["sub"].drop_nulls().to_list()))
        cost = regs["promo_cost"].drop_nulls()
        cost = cost.filter(cost > 0)
        same = (category == category[i])
        same[i] = False
        rows.append({
            "id": r["id"], "arm": r["arm"],
            "sub": subs[0] if len(subs) == 1 else "혼합",
            "settle": settles[0].split(" : ")[-1] if len(settles) == 1 else ("혼합" if settles else "미상"),
            "promo_cost": float(cost.median()) if cost.len() else None,
            "promo_price": float(regs["price"].drop_nulls().median()) if regs["price"].drop_nulls().len() else None,
            "depth": float(regs["eff_disc"].drop_nulls().median()) if regs["eff_disc"].drop_nulls().len() else None,
            "rivals": int(any_promo[same, day].sum()),
            "order": 1 + sum(d < day for d in onsets[i]),
            "dom": start.day,
            "festival": any(a <= start + timedelta(days=k) <= b for k in range(28) for a, b in FESTIVALS),
        })
    frame = pl.DataFrame(rows)
    cuts = np.quantile(frame["rivals"].to_numpy(), [1 / 3, 2 / 3])
    return frame.with_columns(
        rival_band=pl.col("rivals").map_elements(lambda v: _band3(v, cuts, ["적음", "중간", "많음"]), pl.String),
        month_part=pl.when(pl.col("dom") <= 10).then(pl.lit("월초")).when(pl.col("dom") <= 20)
        .then(pl.lit("중순")).otherwise(pl.lit("월말")),
        order_band=pl.when(pl.col("order") == 1).then(pl.lit("첫 행사")).when(pl.col("order") == 2)
        .then(pl.lit("두 번째")).otherwise(pl.lit("세 번째 이상")),
    ), cuts


PROXY_AXES = {
    "E3": ("조건 유형", "sub"), "E5": ("정산방식", "settle"), "E11": ("경쟁 행사 강도", "rival_band"),
    "E12a": ("개시 시기", "month_part"), "E12b": ("명절 포함", "festival"), "R2": ("2025년 행사 차수", "order_band"),
}


def category_total_panel(panel, category):
    """R3 outcome: same middle-category sales excluding the SKU itself."""
    values = np.nan_to_num(panel.values)
    _, code = np.unique(category, return_inverse=True)
    totals = np.zeros((code.max() + 1, *values.shape[1:]))
    np.add.at(totals, code, values)
    out = totals[code] - values
    out[~np.isfinite(panel.values)] = np.nan
    return type(panel)(out, panel.coverage, panel.observed_days, panel.store_band_coverage)


def day_mask_panel(panel, keep):
    """E7: keep only days where `keep` is True; other days count as zero sales, not missing."""
    values = panel.values.copy()
    values[:, ~keep] = np.where(np.isfinite(values[:, ~keep]), 0, np.nan)
    return type(panel)(values, panel.coverage, panel.observed_days, panel.store_band_coverage)


def zero_fill(alt, full):
    """A filtered panel (e.g. online-only) has no rows on some days; those days are zero, not missing."""
    values = alt.values.copy()
    gap = full.observed_days & ~alt.observed_days
    values[:, gap] = 0
    bad = ~np.isfinite(full.values)
    values[bad] = np.nan
    return type(alt)(values, alt.coverage, full.observed_days, None)


def weekly(panel, i, day, k=0):
    """Eight weekly sums (4 pre + 4 promo) of outcome k for one SKU."""
    return panel.values[i, day - 28:day + 28, k].reshape(8, 7).sum(axis=1)


def representative(matches, panel, names, codes, *, k=0):
    """Event closest to the group's median pre-sales, with treated vs weighted-control weeks."""
    if not matches:
        return None
    base = np.log1p([r["base"] for r in matches])
    r = matches[int(np.argmin(np.abs(base - np.median(base))))]
    i, c, w, day = r["i"], r["controls"], r["weights"], r["day"]
    treated = weekly(panel, i, day, k)
    control = np.array([weekly(panel, j, day, k) for j in c])
    pre = slice(0, 4)
    # Scale the weighted control path to the treated pre level (the DiD comparison shown on one axis).
    scaled = w @ control * (treated[pre].sum() / max((w @ control)[pre].sum(), 1e-9))
    top = np.argsort(-w)[:5]
    return {
        "event": r["id"], "arm": r["arm"], "item": names.get(r["item"], r["item"]), "category": r["category"],
        "start": (START + timedelta(days=day)).isoformat(), "candidates": r["candidates"], "controls": len(c),
        "top_controls": [(names.get(codes[x], codes[x]), float(w[t])) for t, x in zip(top, np.asarray(c)[top])],
        "treated_weeks": treated.round(0).tolist(), "control_weeks_scaled": scaled.round(0).tolist(),
    }
