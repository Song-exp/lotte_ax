"""Review checks for notebook 06 (docs/실험_검토기록.md, section 1). Reads the 06 caches; writes only under data/processed.

R06-1  Effect by onset period: does the DiD lift itself drop in Oct-Nov, or only the forecast-based holdout lift?
R06-2  Drift at the post-promotion horizon: a fake onset 8 weeks early, read 5-8 weeks later, with no promotion in between.
R06-3  Fake-onset (4 weeks early) intervals with 999 bootstrap draws instead of 149.
R06-4  Scale of the lift (ratio of sums vs per-event log mean), control depth, and controls whose sales collapse.
R06-5  Promotion names matched by the payment keyword pattern.

Run after the pipeline: .venv/Scripts/python.exe tools/review_checks_06.py
"""

from datetime import timedelta
from pathlib import Path
import copy
import dataclasses
import json
import re
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import (  # noqa: E402
    HOLDOUT_STOP, MAIN_ARMS, OUTCOMES, START, TRAIN_STOP, Design, build_programs, estimate, grouped_indices,
    load_inputs, read_daily, summarize,
)
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.promo_types import PAY_PATTERN  # noqa: E402

OUT = ROOT / "data/processed/review_checks/06"
MAIN_RULE = {"control_scope": "other_category", "profile_matching": True}
COLS = ["arm", "axis", "context", "period", "outcome", "events", "effect", "low", "high", "baseline", "lift_pct"]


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


def setup():
    paths, _ = build_pos_panel(ROOT)
    items, promo, prices, _ = load_inputs(ROOT, paths)
    panel = read_daily(paths, items, include_unclassified=False, store_band_coverage=True)
    programs = build_programs(items, promo)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    design = Design(items, panel, programs, prices, excluded_category_groups=config["excluded_category_groups"])
    return promo, panel, programs, design


def onset_period(day):
    return "2~9월" if day < TRAIN_STOP else "10~11월" if day < HOLDOUT_STOP else "12월"


def by_onset_period(panel, design, matches):
    """R06-1. Same events and controls as notebook 06, grouped by when the promotion started."""
    full = estimate(panel, matches, design.category)
    groups = dict(grouped_indices(full.events))
    for j, r in enumerate(full.events):
        month = (START + timedelta(days=r["day"])).month
        groups.setdefault((r["arm"], "개시 시기", onset_period(r["day"])), []).append(j)
        groups.setdefault((r["arm"], "개시 월", f"{month:02d}월"), []).append(j)
    table = summarize(full, groups, period_names=["first_28"])
    show("R06-1 개시 시기별 첫 28일 효과 (06과 같은 행사·대조군)", table.select(COLS), "effect_by_onset_period")
    return full


def scale_and_controls(panel, design, full):
    """R06-4. The headline lift is a ratio of sums; notebook 08 labels are per-event log ratios."""
    scale, depth = [], []
    units = panel.values[:, :, 0]
    for arm in sorted({r["arm"] for r in full.events}):
        idx = np.array([j for j, r in enumerate(full.events) if r["arm"] == arm])
        for m, outcome in enumerate(OUTCOMES):
            actual = full.actual[idx, 4:8, m].sum(axis=1)
            base = full.counterfactual[idx, 4:8, m].sum(axis=1)
            ok = (actual >= 0) & (base > 0)
            label = np.log((actual[ok] + 1) / (base[ok] + 1))
            scale.append({"arm": arm, "outcome": outcome, "events": len(idx), "not_loggable": int((~ok).sum()),
                          "ratio_of_sums_pct": float(100 * (actual.sum() / base.sum() - 1)),
                          "log_mean_pct": float(100 * np.expm1(label.mean())),
                          "log_median_pct": float(100 * np.expm1(np.median(label)))})
        counts, effective, level, collapsed, reuse = [], [], [], [], {}
        for j in idx:
            r = full.events[j]
            c, w, day = r["controls"], r["weights"], r["day"]
            weekly = design.pre(day)[2]
            counts.append(len(c))
            effective.append(1 / np.square(w).sum())
            level.append(float(w @ weekly[c] / weekly[r["i"]]))
            before = np.nansum(units[c, day - 28:day], axis=1)
            after = np.nansum(units[c, day:day + 28], axis=1)
            collapsed.append(float(w[after < .25 * before].sum()))
            for k in c:
                reuse[int(k)] = reuse.get(int(k), 0) + 1
        depth.append({"arm": arm, "events": len(idx), "controls_median": float(np.median(counts)),
                      "effective_controls_median": float(np.median(effective)), "distinct_controls": len(reuse),
                      "events_per_control_max": max(reuse.values()),
                      "control_level_ratio_median": float(np.median(level)),
                      "control_level_ratio_mean": float(np.mean(level)),
                      "collapsed_control_weight_pct": float(100 * np.mean(collapsed))})
    show("R06-4a 증가율의 집계 방식 (합계 비율 vs 행사별 로그 평균)", pl.DataFrame(scale), "lift_scale")
    show("R06-4b 대조군 두께·판매 규모 비·판매가 무너진 대조 비중", pl.DataFrame(depth), "control_depth")


def fake_onset(panel, design):
    """R06-3. The notebook used 149 draws; the 2+1 units interval ended at -1."""
    selected, _ = design.matches(arm_set=MAIN_ARMS, placebo=True, **MAIN_RULE)
    fitted = estimate(panel, selected, design.category, n_boot=999)
    table = summarize(fitted, grouped_indices(fitted.events), period_names=["first_28"])
    show("R06-3 가짜 개시(4주 앞당김) 첫 28일, 부트스트랩 999회", table.select(COLS), "fake_onset_999")


def post_horizon_drift(panel, design, programs):
    """R06-2. Move the onset 8 weeks early and read weeks 5-8: the horizon of the post-promotion estimate,
    in a stretch where the item had no promotion at all (84 clean days before the real onset)."""
    real, _ = design.matches(layer="B", arm_set=MAIN_ARMS, **MAIN_RULE)
    real_ids = {r["id"] for r in real}
    fake_events = []
    for r in programs.events:
        day = r["day"]
        if r["arm"] not in MAIN_ARMS or not r["pure28"] or r["duration"] < 28 or day < 84:
            continue
        if programs.any_promo[r["i"], day - 84:day].any():
            continue
        fake_events.append({**r, "id": "F" + r["id"], "real_id": r["id"], "day": day - 56, "end_day": day - 29,
                            "start": r["start"] - timedelta(days=56), "end": r["start"] - timedelta(days=29),
                            "duration": 28, "gap_after": 28})
    shifted = copy.copy(design)
    shifted.programs = dataclasses.replace(programs, events=fake_events)
    fake, _ = shifted.matches(layer="B", arm_set=MAIN_ARMS, **MAIN_RULE)
    assert all(not programs.any_promo[r["i"], r["day"] - 28:r["day"] + 56].any() for r in fake)
    fitted = estimate(panel, fake, design.category, layer="B")
    groups = dict(grouped_indices(fitted.events))
    for j, r in enumerate(fitted.events):
        if r["real_id"] in real_ids:
            groups.setdefault((r["arm"], "종료 후 표본과 같은 행사", "가짜 개시"), []).append(j)
    table = summarize(fitted, groups, layer="B", period_names=["full_event", "after_28"])
    show("R06-2a 가짜 개시(8주 앞당김): 1~4주(full_event)와 5~8주(after_28)의 차이", table.select(COLS),
         "post_horizon_fake")
    after = estimate(panel, real, design.category, layer="B")
    used = {r["real_id"] for r in fitted.events}
    groups = dict(grouped_indices(after.events))
    for j, r in enumerate(after.events):
        if r["id"] in used:
            groups.setdefault((r["arm"], "가짜 개시 표본과 같은 행사", "실제"), []).append(j)
    table = summarize(after, groups, layer="B", period_names=["full_event", "after_28"])
    show("R06-2b 실제 종료 후 효과 (06과 같은 표본, 그리고 가짜 개시가 가능한 행사만)", table.select(COLS),
         "post_horizon_real")


def pay_names(promo):
    """R06-5. `pay` is assigned by keyword in the promotion name; list what each keyword caught."""
    rows = {}
    for r in promo.filter(pl.col("pay_cond")).select("name", "arm").iter_rows(named=True):
        key = (re.search(PAY_PATTERN, r["name"]).group(0), r["arm"] or "분석 제외 유형")
        names = rows.setdefault(key, {})
        names[r["name"]] = names.get(r["name"], 0) + 1
    table = pl.DataFrame([{"keyword": k, "arm": arm, "rows": sum(names.values()), "names": len(names),
                           "top_names": " / ".join(n for n, _ in sorted(names.items(), key=lambda x: -x[1])[:4])}
                          for (k, arm), names in sorted(rows.items())])
    show("R06-5 결제 키워드에 걸린 행사명", table, "pay_keyword_names")


def main():
    promo, panel, programs, design = setup()
    matches, _ = design.matches(**MAIN_RULE)
    full = by_onset_period(panel, design, matches)
    scale_and_controls(panel, design, full)
    fake_onset(panel, design)
    post_horizon_drift(panel, design, programs)
    pay_names(promo)


if __name__ == "__main__":
    main()
