"""Summarize within-broadcast forecast ranges across the dashboard grid on the final TV holdout."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import polars as pl

from homeshop_adopted_model import LEDGER, MANIFEST
from homeshop_candidate_study import save_json
from homeshop_dashboard_demo_cases import DATA, OUTPUT as DEMO_CASES, evaluate
from homeshop_dose_regression import END, FINAL
from homeshop_tree_tv import prepare_fold
from homeshop_tv_demand_candidates import PLAN_FIELDS


OUTPUT = "stage2_tv_holdout_sensitivity.json"
METRICS = ["units_range", "profit_range_krw", "score_pct"]


def summarize(frame):
    summary = {"broadcasts": frame.height}
    for name in METRICS:
        values = frame[name].to_numpy()
        labels = ["min", "q1", "median", "q3", "p90", "max"]
        quantiles = np.quantile(values, [0, .25, .5, .75, .9, 1], method="linear")
        summary[name] = {"mean": float(values.mean()), **dict(zip(labels, quantiles.tolist(), strict=True))}
    return summary


def run(directory=DATA):
    cases = json.loads((directory / DEMO_CASES).read_text(encoding="utf-8"))
    model = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    if cases["model"] != MANIFEST or cases["planning_asof"] != FINAL.isoformat():
        raise ValueError("The demo cases must use the final planning model and cutoff")

    panel = pl.read_parquet(directory / "stage2_broadcast_panel.parquet")
    train, test = prepare_fold(panel, FINAL, END, include_planned_units=True)
    history = panel.filter(pl.col("BD_END_DT") <= FINAL)
    plans = panel.join(test.select("BD_PRGM_ID"), on="BD_PRGM_ID", how="semi").select(PLAN_FIELDS).sort("BD_PRGM_ID")
    predictions = evaluate(train, plans, history, cases["grid"], model)

    archived = pl.read_parquet(directory / LEDGER).filter(pl.col("scope") == "TV")
    scales = []
    for i, target in enumerate(("units", "profit")):
        actual_plans = archived.filter(pl.col("target") == target).sort("BD_PRGM_ID")
        np.testing.assert_array_equal(plans["BD_PRGM_ID"], actual_plans["BD_PRGM_ID"])
        np.testing.assert_allclose(predictions[-1, :, i], actual_plans["retained"], rtol=1e-10, atol=1e-5)
        scales.append(actual_plans["scale"].to_numpy())
    denominators = np.column_stack(scales)
    if not (np.isfinite(denominators) & (denominators > 0)).all():
        raise ValueError("Missing or nonpositive training scale for a final broadcast")

    # evaluate() appends each broadcast's factual forecast beyond the common grid.
    ranges = np.ptp(predictions[:-1], axis=0)
    score_pct = np.mean(100 * ranges / denominators, axis=1)
    frame = plans.select("BD_PRGM_ID", "CHANNEL").with_columns(
        pl.Series("units_range", ranges[:, 0]), pl.Series("profit_range_krw", ranges[:, 1]), pl.Series("score_pct", score_pct)
    )
    matched = {plan["broadcast_id"]: plan for plan in cases["plans"]}
    matched_rows = frame.filter(pl.col("BD_PRGM_ID").is_in(list(matched)))
    if matched_rows.height != len(matched):
        raise ValueError("A matched case is missing from the holdout")
    for row in matched_rows.iter_rows(named=True):
        variation = matched[row["BD_PRGM_ID"]]["variation"]
        np.testing.assert_allclose([row[m] for m in METRICS], [variation[m] for m in METRICS], rtol=1e-10, atol=1e-5)
    selected_rows = frame.filter(pl.col("BD_PRGM_ID").is_in(cases["stability_top10"]))
    cohorts = {"holdout": frame, "LIVE": frame.filter(pl.col("CHANNEL") == "LIVE"),
               "ONETV": frame.filter(pl.col("CHANNEL") == "ONETV"), "matched": matched_rows, "demo": selected_rows}
    result = {
        "period": cases["period"], "planning_asof": cases["planning_asof"], "model": cases["model"],
        "input_grid": [s["code"] for s in cases["grid"]], "source_grid_and_matches": DEMO_CASES,
        "method": "Max minus min over the ten common scenarios within each broadcast. "
                  "Score is the equal-weight mean of unit and profit ranges divided by their respective training scales, times 100. "
                  "Each broadcast contributes once to quantiles (linear) and arithmetic means.",
        "checks": {"factual_forecasts_equal_to_ledger": frame.height, "matched_variations_equal_to_archive": len(matched)},
        "cohorts": {key: summarize(group) for key, group in cohorts.items()},
    }
    save_json(result, directory / OUTPUT)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    report = run(args.data)
    print(json.dumps(report["cohorts"]["holdout"], indent=2))
