"""Review checks for notebook 07, E4-R3 and R1 (docs/실험_검토기록.md, section 3). Writes only under data/processed.

R07-5  E4 profit: `Δrevenue − promo cost × Δunits` prices the no-promotion baseline at the promotion cost.
       Under pre-settlement the promotion cost is below the regular cost, so the baseline margin is overstated.
       Recompute with the regular cost for the baseline where a regular cost is known.
R07-6  E9/E10: what a "receipt" is during 1+1 and 2+1 (zero-revenue lines, pairs, single units).
R07-7  R3: other items of the same middle category that have no promotion in the window, on a ratio scale.
R07-8  Joint pre-trend test on the outcome each panel actually uses (notebook 07 reuses the units test).
R07-9  R1 / R06-1: the no-promotion forecast applied to the 28 days BEFORE a real onset (no promotion yet).

Run after the pipeline: .venv/Scripts/python.exe tools/review_checks_07b.py
"""

from datetime import timedelta
from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import HOLDOUT_STOP, OUTCOMES, START, TRAIN_STOP, estimate, read_daily  # noqa: E402
from src.causal_experiment_checks import _forecast_features, pretrend_tests  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.pos_extended_panel import build_extended_panel  # noqa: E402
from src.proxy_estimates import horizon_experiment, horizon_frames  # noqa: E402
from src.proxy_experiments import PROXY_ARMS, build_design, category_total_panel, event_attributes  # noqa: E402

OUT = ROOT / "data/processed/review_checks/07b"
RULE = {"control_scope": "other_category", "profile_matching": True}
FIRST = slice(4, 8)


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


def interval(values, rng, draws=2000):
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [.025, .975])]


def profit_with_regular_cost(design, promo, full, matches):
    """R07-5. Regular cost = the highest of A7 cost and the item's B5 promotion costs (never below the event's)."""
    attrs, _ = event_attributes(design, promo, matches)
    info = {r["id"]: r for r in attrs.iter_rows(named=True)}
    b5_cost = dict(promo.filter(pl.col("promo_cost") > 0).group_by("item").agg(pl.col("promo_cost").max()).iter_rows())
    a7_cost = dict(pl.read_csv(ROOT / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0)
                   .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6),
                           cost=pl.col("ST_CPM_AMT").str.replace_all(",", "").cast(pl.Float64, strict=False))
                   .filter(pl.col("cost") > 0).group_by("item").agg(pl.col("cost").max()).iter_rows())
    rng = np.random.default_rng(20261123)
    groups = {}
    for j, r in enumerate(full.events):
        a = info[r["id"]]
        if a["promo_cost"] is None:
            continue
        regular = max(a["promo_cost"], b5_cost.get(r["item"], 0), a7_cost.get(r["item"], 0))
        effect, base = full.point[j, FIRST].sum(axis=0), full.counterfactual[j, FIRST].sum(axis=0)
        current = effect[1] - a["promo_cost"] * effect[0]
        row = (current, current + (regular - a["promo_cost"]) * base[0], regular / a["promo_cost"])
        for key in [(r["arm"], "전체"), (r["arm"], a["settle"])]:
            groups.setdefault(key, []).append(row)
    rows = []
    for (arm, settle), values in sorted(groups.items()):
        v = np.array(values)
        if len(v) < 5:
            continue
        lo, hi = interval(v[:, 1], rng)
        rows.append({"arm": arm, "settle": settle, "events": len(v),
                     "regular_above_promo_cost_pct": float(100 * np.mean(v[:, 2] > 1.02)),
                     "regular_to_promo_cost_median": float(np.median(v[:, 2])),
                     "profit_current": float(v[:, 0].mean()), "profit_regular_baseline": float(v[:, 1].mean()),
                     "low": lo, "high": hi})
    show("R07-5 E4 증분 매출총이익: 지금 식 vs 무행사 쪽을 평소 원가로 계산 (구간은 행사 단위 재표본)",
         pl.DataFrame(rows), "profit_regular_cost")


def receipt_mix(matches):
    """R07-6. One line = one item inside one receipt, in the 28 days before and after onset."""
    raw, = (ROOT / "data/raw_convenience").glob("pos_data*.parquet")
    keys = []
    for r in matches:
        if r["arm"] in ("gift_1p1", "gift_2p1"):
            for k in range(-28, 28):
                day = START + timedelta(days=r["day"] + k)
                keys.append((r["item"], int(day.strftime("%Y%m%d")), r["arm"], "행사 중" if k >= 0 else "행사 전"))
    keys = pl.DataFrame(keys, schema={"item": pl.String, "day": pl.Int64, "arm": pl.String, "phase": pl.String},
                        orient="row").unique(["item", "day"])
    lines = (pl.scan_parquet(raw)
             .select(day=pl.col("영업일자").cast(pl.Int64), item=pl.col("상품코드").str.strip_chars().str.zfill(6),
                     store=pl.col("점포코드"), receipt=pl.col("거래_고유키"),
                     units=pl.col("매출수량").cast(pl.Float64), revenue=pl.col("매출금액").cast(pl.Float64))
             .join(keys.lazy(), on=["item", "day"], how="inner")
             .group_by("arm", "phase", "item", "receipt")
             .agg(units=pl.col("units").sum(), revenue=pl.col("revenue").sum(),
                  stores=pl.col("store").n_unique(), days=pl.col("day").n_unique())
             .collect(engine="streaming"))
    print(f"\n영수증×상품 줄 {lines.height:,}개. 한 영수증 키가 여러 점포·날짜에 걸친 줄: "
          f"{lines.filter((pl.col('stores') > 1) | (pl.col('days') > 1)).height:,}개")
    bought = lines.filter(pl.col("units") > 0).with_columns(
        kind=pl.when(pl.col("revenue") <= 0).then(pl.lit("0원(증정·교환)"))
        .when(pl.col("units") >= 3).then(pl.lit("3개 이상"))
        .when(pl.col("units") == 2).then(pl.lit("2개")).otherwise(pl.lit("1개")))
    table = (bought.group_by("arm", "phase", "kind")
             .agg(receipts=pl.len(), units=pl.col("units").sum(), revenue=pl.col("revenue").sum())
             .with_columns(receipt_share_pct=100 * pl.col("receipts") / pl.col("receipts").sum().over("arm", "phase"),
                           unit_share_pct=100 * pl.col("units") / pl.col("units").sum().over("arm", "phase"),
                           revenue_per_unit=pl.col("revenue") / pl.col("units"))
             .sort("arm", "phase", "kind"))
    show("R07-6 1+1·2+1 행사 전후의 영수증 구성 (상품이 든 영수증 한 장 = 한 줄)", table, "receipt_mix")


def clean_same_category(design, matches):
    """R07-7. log(post/pre) of promotion-free same-category items minus that of promotion-free items in the other
    middle categories of the same large category. Sums over items; 28 days before vs the first 28 days."""
    units = np.nan_to_num(design.panel.values[:, :, 0])
    cum = np.pad(units.cumsum(axis=1), ((0, 0), (1, 0)))
    promo = np.pad(design.programs.any_promo.cumsum(axis=1), ((0, 0), (1, 0)))
    known = np.isfinite(design.panel.values).all(axis=2)
    missing = np.pad((~known).cumsum(axis=1), ((0, 0), (1, 0)))
    by_day, rows = {}, []
    for r in matches:
        day, i = r["day"], r["i"]
        if day not in by_day:
            clean = ((promo[:, day + 28] - promo[:, day - 28]) == 0) & ((missing[:, day + 28] - missing[:, day - 28]) == 0)
            by_day[day] = (clean, cum[:, day] - cum[:, day - 28], cum[:, day + 28] - cum[:, day])
        clean, pre, post = by_day[day]
        large = design.large_category == design.large_category[i]
        same = large & (design.category == design.category[i])
        same[i] = False
        own, other = same & clean, large & ~(design.category == design.category[i]) & clean
        if pre[own].sum() <= 0 or post[own].sum() <= 0 or pre[other].sum() <= 0 or post[other].sum() <= 0:
            continue
        rows.append({"arm": r["arm"], "category": design.category[i],
                     "effect": float(np.log(post[own].sum() / pre[own].sum()) - np.log(post[other].sum() / pre[other].sum())),
                     "clean_items": int(own.sum()), "clean_share": float(pre[own].sum() / max(pre[same].sum(), 1))})
    frame = pl.DataFrame(rows)
    rng = np.random.default_rng(20261123)
    out = []
    for (arm,), group in frame.group_by("arm"):
        effect = group["effect"].to_numpy()
        cats, code = np.unique(group["category"].to_numpy(), return_inverse=True)
        draws = []
        for _ in range(999):  # resample middle categories
            w = np.bincount(rng.integers(0, len(cats), len(cats)), minlength=len(cats))[code]
            if w.sum():
                draws.append(np.average(effect, weights=w))
        lo, hi = np.quantile(draws, [.025, .975])
        out.append({"arm": arm, "events": len(effect), "categories": len(cats),
                    "clean_items_median": float(group["clean_items"].median()),
                    "clean_share_of_category_pct": float(100 * group["clean_share"].median()),
                    "mean_pct": float(100 * np.expm1(effect.mean())), "median_pct": float(100 * np.expm1(np.median(effect))),
                    "low_pct": float(100 * np.expm1(lo)), "high_pct": float(100 * np.expm1(hi))})
    show("R07-7 같은 중분류의 무행사 상품 판매 변화 (다른 중분류 무행사 상품 대비, 로그 비율, 중분류 군집 구간)",
         pl.DataFrame(out).sort("arm"), "clean_same_category")


def outcome_pretrends(design, matches, paths, ext_paths, items):
    """R07-8."""
    panels = {"E9 구매 영수증 수": read_daily(ext_paths, items, columns=("receipts", "revenue")),
              "E10 동반 상품 매출": read_daily(ext_paths, items, columns=("basket_other_revenue", "revenue")),
              "R3 같은 중분류 다른 상품": category_total_panel(design.panel, design.category)}
    tables = []
    for label, panel in panels.items():
        effects = estimate(panel, matches, design.category, n_boot=299)
        tables.append(pretrend_tests(effects).filter(pl.col("outcome") == "units")
                      .select(pl.lit(label).alias("panel"), "arm", "events", "joint_pretrend_p"))
    show("R07-8 결과 패널별 사전 3주 결합 검정 p (첫 열 결과 기준)", pl.concat(tables).sort("panel", "arm"),
         "outcome_pretrends")


def forecast_before_onset(design, matches):
    """R07-9. Train as notebook 07 does (windows ending by Sep 30), then forecast the 28 promotion-free days
    right before a real onset. Only fake windows that start on or after Oct 1, so nothing is in-sample."""
    _, category_id = np.unique(design.category, return_inverse=True)
    _, models = horizon_experiment(design, horizons=(0,))
    values, promo = design.panel.values, design.programs.any_promo
    rows, generic = [], {}
    for r in matches:
        day, i = r["day"], r["i"]
        start = day - 28
        if start < TRAIN_STOP or promo[i, day - 56:day].any() or not np.isfinite(values[i, day - 56:day]).all():
            continue
        x, naive = _forecast_features(design, start, category_id)
        actual = values[i, start:day, 0].sum()
        pred = float(models[0][0].predict(x[i:i + 1])[0])
        rows.append({"arm": r["arm"], "period": "10~11월 개시" if day < HOLDOUT_STOP else "12월 개시",
                     "actual": float(actual), "forecast": pred, "previous_28": float(naive[i, 0])})
        if start not in generic:
            ok, gx, gnaive, gy = horizon_frames(design, start, 0, category_id)
            gpred = models[0][0].predict(gx[ok])
            generic[start] = (float(gy[ok, 0].sum()), float(gpred.sum()), float(gnaive[ok, 0].sum()), int(ok.sum()))
    frame = pl.DataFrame(rows)
    table = (frame.group_by("arm", "period")
             .agg(events=pl.len(), actual=pl.col("actual").mean(), forecast=pl.col("forecast").mean(),
                  previous_28=pl.col("previous_28").mean())
             .with_columns(forecast_error_pct=100 * (pl.col("forecast") / pl.col("actual") - 1),
                           previous_28_error_pct=100 * (pl.col("previous_28") / pl.col("actual") - 1))
             .sort("period", "arm"))
    show("R07-9a 행사 직전 28일(아직 무행사)에 대한 무행사 예측: 곧 행사에 들어갈 상품", table, "forecast_before_onset")
    actual, pred, naive, windows = (sum(v[k] for v in generic.values()) for k in range(4))
    show("R07-9b 같은 날짜의 일반 무행사 창 전체", pl.DataFrame([{
        "windows": windows, "forecast_error_pct": 100 * (pred / actual - 1),
        "previous_28_error_pct": 100 * (naive / actual - 1)}]), "forecast_generic_windows")


def main():
    paths, _ = build_pos_panel(ROOT)
    ext_paths, _ = build_extended_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    items, promo, design, _ = build_design(ROOT, paths, config)
    matches, _ = design.matches(arm_set=PROXY_ARMS, **RULE)
    full = estimate(design.panel, matches, design.category, n_boot=0)
    profit_with_regular_cost(design, promo, full, matches)
    clean_same_category(design, matches)
    forecast_before_onset(design, matches)
    outcome_pretrends(design, matches, paths, ext_paths, items)
    receipt_mix(matches)


if __name__ == "__main__":
    main()
