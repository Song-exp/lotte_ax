"""Review checks for notebook 07, experiments E1-E3 (docs/실험_검토기록.md, section 2). Writes only under data/processed.

R07-1  Combo-gift events: B5 lists the purchased items and the gift items under one event code with the same label.
       List every matched combo event with its promotion name and unit price before/during, to tell the two apart.
R07-2  Fake onset (4 weeks early) for the three new arms; notebook 07 runs it for none of them.
R07-3  Conditional-discount subtypes inside the same pre-sales band and large category.
R07-4  Other N+M: effect by gift ratio and how much of the total comes from the largest events.

Run after the pipeline: .venv/Scripts/python.exe tools/review_checks_07.py
"""

from datetime import timedelta
from pathlib import Path
import copy
import dataclasses
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import START, estimate, grouped_indices, summarize  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import PROXY_ARMS, build_design  # noqa: E402

OUT = ROOT / "data/processed/review_checks/07"
RULE = {"control_scope": "other_category", "profile_matching": True}
NEW_ARMS = ["gift_combo", "gift_nm", "subscription"]
COLS = ["arm", "axis", "context", "outcome", "events", "effect", "low", "high", "baseline", "lift_pct"]


def show(title, frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(OUT / f"{name}.parquet")

    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:,.1f}" if np.isfinite(value) else "—"
        return str(value)

    print(f"\n## {title}\n" + " | ".join(frame.columns))
    for row in frame.iter_rows():
        print(" | ".join(cell(v) for v in row))
    sys.stdout.flush()


def registrations(promo, arm):
    return {k[0]: g for k, g in promo.filter(pl.col("arm") == arm).group_by("item")}


def active(rows, day):
    start = START + timedelta(days=day)
    return rows.filter(pl.col("start") <= start + timedelta(days=27), pl.col("end") >= start)


def ratio(a, b):
    return float(a / b) if b and np.isfinite(b) and b > 0 else None


def combo_roles(design, promo, full, names):
    """R07-1."""
    panel = design.panel
    by_item = registrations(promo, "gift_combo")
    per_code = dict(promo.filter(pl.col("arm") == "gift_combo").group_by("event_code")
                    .agg(pl.col("item").n_unique()).iter_rows())
    rows = []
    for j, r in enumerate(full.events):
        if r["arm"] != "gift_combo":
            continue
        day, i = r["day"], r["i"]
        regs = active(by_item[r["item"]], day)
        before = np.nansum(panel.values[i, day - 28:day], axis=0)
        during = np.nansum(panel.values[i, day:day + 28], axis=0)
        actual, base = full.actual[j, 4:8].sum(axis=0), full.counterfactual[j, 4:8].sum(axis=0)
        price, cost = regs["price"].median(), regs["promo_cost"].median()
        pre_price, promo_price = ratio(before[1], before[0]), ratio(during[1], during[0])
        lift = [ratio(actual[m], base[m]) for m in range(2)]
        rows.append({"id": r["id"], "start": (START + timedelta(days=day)).isoformat(),
                     "item": names.get(r["item"], r["item"]), "event_name": regs["name"][0][:70],
                     "items_in_code": max(per_code.get(c, 0) for c in regs["event_code"]),
                     "registered_price": float(price) if price is not None else None,
                     "cost_ratio": ratio(cost, price) if cost is not None and price is not None else None,
                     "unit_price_pre": pre_price, "unit_price_during": promo_price,
                     "unit_price_ratio": ratio(promo_price, pre_price) if promo_price and pre_price else None,
                     "units_lift_pct": 100 * (lift[0] - 1) if lift[0] is not None else None,
                     "revenue_lift_pct": 100 * (lift[1] - 1) if lift[1] is not None else None})
    table = pl.DataFrame(rows).sort("unit_price_ratio", nulls_last=True)
    show("R07-1 콤보증정 사용 행사 전체 (행사 전·중 단가 비 오름차순)", table, "combo_events")
    return table


def fake_onset_new_arms(design):
    """R07-2. `Design.matches(placebo=True)` skips arms outside the 06 main four, so shift the events here."""
    programs = design.programs
    fake_events = []
    for r in programs.events:
        day = r["day"]
        if r["arm"] not in NEW_ARMS or not r["pure28"] or r["duration"] < 28 or day < 56:
            continue
        if programs.any_promo[r["i"], day - 56:day].any():
            continue
        fake_events.append({**r, "id": "F" + r["id"], "day": day - 28, "end_day": day - 1, "duration": 28,
                            "start": r["start"] - timedelta(days=28), "end": r["start"] - timedelta(days=1)})
    shifted = copy.copy(design)
    shifted.programs = dataclasses.replace(programs, events=fake_events)
    fake, _ = shifted.matches(arm_set=PROXY_ARMS, **RULE)
    assert all(not programs.any_promo[r["i"], r["day"] - 28:r["day"] + 28].any() for r in fake)
    fitted = estimate(design.panel, fake, design.category, n_boot=999)
    table = summarize(fitted, grouped_indices(fitted.events), period_names=["first_28"], arm_set=PROXY_ARMS)
    show("R07-2 새 유형의 가짜 개시(4주 앞당김) 첫 28일, 부트스트랩 999회", table.select(COLS), "fake_onset_new_arms")


def conditional_types(design, promo, full):
    """R07-3. Bundle vs tiered differ in pre-sales size and category; compare inside the same band."""
    by_item = registrations(promo, "disc_cond")
    idx = [j for j, r in enumerate(full.events) if r["arm"] == "disc_cond"]
    cuts = np.quantile([full.events[j]["base"] for j in idx], [1 / 3, 2 / 3])
    groups = {}
    for j in idx:
        r = full.events[j]
        subs = sorted(set(active(by_item[r["item"]], r["day"])["sub"].drop_nulls().to_list()))
        sub = subs[0] if len(subs) == 1 else "혼합"
        band = ["낮음", "중간", "높음"][int(np.searchsorted(cuts, r["base"], side="left"))]
        large = design.large_category[r["i"]]
        for axis, value in [("조건 유형", sub), ("조건 유형 × 사전 판매", f"{sub} | {band}"),
                            ("조건 유형 × 대분류", f"{sub} | {large}")]:
            groups.setdefault(("disc_cond", axis, value), []).append(j)
    table = summarize(full, groups, period_names=["first_28"], arm_set=PROXY_ARMS)
    show(f"R07-3 조건부할인 세부 유형 (사전 주평균 경계 {cuts[0]:.0f}·{cuts[1]:.0f}개)",
         table.filter(pl.col("outcome") == "units").select(COLS), "conditional_types")


def other_nm(promo, full):
    """R07-4."""
    by_item = registrations(promo, "gift_nm")
    idx = [j for j, r in enumerate(full.events) if r["arm"] == "gift_nm"]
    groups = {}
    for j in idx:
        r = full.events[j]
        kinds = sorted(set(active(by_item[r["item"]], r["day"])["nm"].drop_nulls().to_list()))
        groups.setdefault(("gift_nm", "증정 형태", kinds[0] if len(kinds) == 1 else "혼합"), []).append(j)
    table = summarize(full, groups, period_names=["first_28"], arm_set=PROXY_ARMS)
    show("R07-4a 기타 N+M: 증정 형태별", table.filter(pl.col("outcome") == "units").select(COLS), "other_nm_by_kind")
    effect = np.sort(full.point[idx, 4:8, 0].sum(axis=1))[::-1]
    share = pl.DataFrame([{"top_events": k, "share_of_total_units_effect_pct": float(100 * effect[:k].sum() / effect.sum())}
                          for k in (1, 3, 5, 10) if k <= len(effect)])
    show(f"R07-4b 기타 N+M: 큰 행사 몇 건이 전체 수량 증분에서 차지하는 몫 (행사 {len(effect)}건)", share,
         "other_nm_concentration")


def main():
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    items, promo, design, _ = build_design(ROOT, paths, config)
    names = dict(pl.read_csv(ROOT / "data/raw_convenience/B4_ITEM_DV_INFO.csv", infer_schema_length=0)
                 .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6), name=pl.col("ITEM_NM"))
                 .group_by("item").agg(pl.col("name").drop_nulls().sort().first()).iter_rows())
    matches, _ = design.matches(arm_set=PROXY_ARMS, **RULE)
    full = estimate(design.panel, matches, design.category)
    combo_roles(design, promo, full, names)
    fake_onset_new_arms(design)
    conditional_types(design, promo, full)
    other_nm(promo, full)


if __name__ == "__main__":
    main()
