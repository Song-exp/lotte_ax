"""08 stage 2 with and without the cost-ratio feature (docs/실험_검토기록.md R08-1).

The feature is promotion cost ÷ promotion price of the benefit that ran when the model is trained, but the item's own
cost ÷ regular price when a benefit is swapped in (December scenario, A2, A4). Pre-settled 1+1 halves the cost, so in
training the feature moves with the benefit. Same folds and same models as 08, with and without the feature:

1. rolling WAPE, 3–11월: benefits that actually ran
2. swap gap: median lift when each benefit is put on every December item, against the DiD lift of that benefit
3. A2: the next event of the same SKU, when the benefit changed and when it repeated
4. A4: value of the model's choices, and how often the December first choice changes

Run after the pipeline: .venv/Scripts/python.exe tools/cost_ratio_feature_check.py
(writes data/processed/cost_ratio_check/*.parquet; nothing else is rewritten)
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import decision_checks as dc  # noqa: E402
from src import causal_model  # noqa: E402
from src.causal_model import DASHBOARD_ARMS, Effect, month_start, rolling_validation, wape_table  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import ARM_NAMES, build_design  # noqa: E402

OUT = ROOT / "data/processed/cost_ratio_check"
DATA = ROOT / "data/processed/causal_model"
FULL = list(causal_model.NUMERIC)
NO_COST = [c for c in FULL if c != "cost_ratio"]
SETS = {"": FULL, " − 원가 비율": NO_COST}
MODELS = ("GBM", "GBM 축소", "유형 평균 + GBM 보정")


def swap_gap(events, scen):
    """08 §4: |median lift of a swapped-in benefit − DiD lift of that benefit|, averaged over benefits."""
    train = events.filter(pl.col("day") + 28 <= month_start(12))
    rows = []
    for suffix, cols in SETS.items():
        model = Effect(train, cols)
        lifts = model.predict(scen)
        for name in MODELS:
            for arm in sorted(DASHBOARD_ARMS):
                did = model.arm_lift.get((arm, "units"))
                swapped = float(np.median(lifts[name][(scen["arm"] == arm).to_numpy(), 0]))
                rows.append({"effect_model": name + suffix, "arm": ARM_NAMES[arm], "did_lift_pct": 100 * did,
                             "swap_median_lift_pct": 100 * swapped, "gap_pp": 100 * abs(swapped - did)})
    table = pl.DataFrame(rows)
    return table, table.group_by("effect_model").agg(mean_gap_pp=pl.col("gap_pp").mean()).sort("effect_model")


def first_choices(events, scen, flags):
    """December first choice among comparable benefits (same candidate set as A1), at the point estimate."""
    train = events.filter(pl.col("day") + 28 <= month_start(12))
    scen = scen.filter(pl.col("unit_cost").is_not_null()).sort("i", "arm")
    arms = sorted(DASHBOARD_ARMS)
    n = scen["i"].n_unique()
    bu, br, c = (scen[k].to_numpy() for k in ("base_units", "base_revenue", "unit_cost"))
    price = dc.scenario_price(scen)
    support = scen.select("i", "arm").join(flags.select("i", "arm", "in_support"), on=["i", "arm"], how="left")[
        "in_support"].fill_null(False).to_numpy().reshape(n, len(arms))
    support &= (scen["support"] == "모델 예측").to_numpy().reshape(n, len(arms))
    keep = support.sum(axis=1) >= 2
    best = {}
    for suffix, cols in SETS.items():
        profit, _ = dc.increments(scen, Effect(train, cols).predict(scen)[dc.MODEL], bu, br, c, price)
        best[suffix] = np.where(support, profit.reshape(n, len(arms)), -np.inf).argmax(axis=1)[keep]
    a, b = best[""], best[" − 원가 비율"]
    table = (pl.DataFrame({"with_feature": [ARM_NAMES[arms[k]] for k in a], "without_feature": [ARM_NAMES[arms[k]] for k in b]})
             .group_by("with_feature", "without_feature").len().sort("len", descending=True))
    return table, {"items": int(keep.sum()), "same_first_choice_pct": float(100 * np.mean(a == b))}


def with_default_features(cols, run):
    """Effect() takes its feature list from causal_model.NUMERIC; swap the list's contents for the duration of `run`."""
    causal_model.NUMERIC[:] = cols
    try:
        return run()
    finally:
        causal_model.NUMERIC[:] = FULL


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    events = pl.read_parquet(DATA / "events.parquet")
    scen = pl.read_parquet(DATA / "scenario.parquet")
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)

    _, preds = rolling_validation(design, events, feature_sets=SETS)
    preds = preds.filter(pl.col("baseline_model") == "직전 28일", pl.col("effect_model").str.contains("GBM"))
    overall = wape_table(preds).sort("effect_model")
    by_month = wape_table(preds.filter(pl.col("effect_model").str.starts_with(dc.MODEL)), by=["month"]).sort("effect_model", "month")
    by_arm = wape_table(preds.filter(pl.col("effect_model").str.starts_with(dc.MODEL)), by=["arm"]).sort("arm", "effect_model")
    stored = overall.filter(pl.col("effect_model") == dc.MODEL)["wape_units"][0]
    assert abs(stored - meta["best"]["wape_units"]) < 1e-6, (stored, meta["best"]["wape_units"])

    swap, gap = swap_gap(events, scen)
    stored_gap = gap.filter(pl.col("effect_model") == dc.MODEL)["mean_gap_pp"][0]
    assert abs(stored_gap - meta["swap_gap_pp"][dc.MODEL]) < 1e-6, (stored_gap, meta["swap_gap_pp"][dc.MODEL])

    _, flags, prop = dc.a3(events, scen)
    choices, choice_meta = first_choices(events, scen, flags)

    a2_rows, a4_rows, calib = [], [], {}
    for label, cols in (("원가 비율 포함(현재)", FULL), ("원가 비율 제외", NO_COST)):
        t2, _, _ = with_default_features(cols, lambda: dc.a2(events))
        a2_rows.append(t2.with_columns(features=pl.lit(label)))
        frame = with_default_features(cols, lambda: dc.policy_frame(events, prop))
        t4, m4 = dc.a4(events, prop, frame)
        a4_rows.append(t4.with_columns(features=pl.lit(label)))
        calib[label] = m4["calibration_corr"]
    a2 = pl.concat(a2_rows)
    a4 = pl.concat(a4_rows)

    for name, frame in {"rolling_wape": overall, "rolling_by_month": by_month, "rolling_by_arm": by_arm, "swap": swap,
                        "swap_gap": gap, "first_choice": choices, "a2_swap_validation": a2, "a4_policy_value": a4}.items():
        frame.write_parquet(OUT / f"{name}.parquet")
    (OUT / "meta.json").write_text(json.dumps({"first_choice": choice_meta, "a4_calibration_corr": calib},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    with pl.Config(tbl_rows=60, tbl_cols=14, tbl_width_chars=220, float_precision=2, fmt_str_lengths=60):
        print(overall.select("effect_model", "events", "wape_units", "wape_revenue", "effect_mae"))
        print(by_month.pivot("effect_model", index="month", values="wape_units").sort("month"))
        print(by_arm.pivot("effect_model", index="arm", values="wape_units"))
        print(gap)
        print(swap.filter(pl.col("effect_model").str.starts_with(dc.MODEL)).pivot("effect_model", index=["arm", "did_lift_pct"], values="swap_median_lift_pct"))
        print(choice_meta, calib)
        print(choices)
        print(a2.select("features", "pairs", "predictor", "n", "mae_log", "mae_low", "mae_high", "contrast_sign_acc_pct")
              .filter(pl.col("predictor").is_in(["모델(상품 과거 미사용)", "유형 평균"])))
        print(a4.with_columns(pl.col("dr_won", "ipw_won", "dm_won", "vs_md_won", "vs_md_low", "vs_md_high") / 1e4)
              .select("features", "policy", "dr_won", "ipw_won", "dm_won", "vs_md_won", "vs_md_low", "vs_md_high",
                      "agree_with_md_pct", "events_out_of_support_pct")
              .filter(pl.col("policy").is_in(["실제 MD 선택", "전부 2+1", "모델 이익 최대", "모델 이익 최대(지원 범위 안)"])))


if __name__ == "__main__":
    main()
