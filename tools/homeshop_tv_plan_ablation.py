"""Compare the retained TV decomposition with two features known at planning time."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import polars as pl

from homeshop_candidate_study import PERIODS, normalized_interval, save_json
from homeshop_content_tv import eligible_airings
from homeshop_forecast_improvement import AUDIT
from homeshop_scaled_error import make_scale, summarize_scale
from homeshop_tree_study import DATA, prior_rows
from homeshop_tree_tv import TARGETS, prepare_fold
import homeshop_tv_demand_candidates as demand


C = pl.col
SLOT = ["CHANNEL", "start_hour", "EXPT_RUN_MTIME"]
VARIANTS = {"current": [], "planned_units": ["SALE_EXPT_CQTY"], "expected_viewers": ["expected_viewers"],
            "both": ["SALE_EXPT_CQTY", "expected_viewers"]}


def planning_features(cases, panel):
    """Use observed exposure only from broadcasts completed by the per-row frozen origin."""
    plans = cases.join(panel.select("BD_PRGM_ID", "SALE_EXPT_CQTY"), on="BD_PRGM_ID", how="left",
                       validate="1:1", maintain_order="left")
    if plans.filter(C("history_cutoff") > C("BD_START_DT")).height:
        raise ValueError("The history cutoff must be no later than the broadcast start")
    history = eligible_airings(panel).filter(C("VIEWER_CNT").is_finite() & (C("VIEWER_CNT") > 0))
    batches = []
    for cutoff in plans["history_cutoff"].unique():
        aired = history.filter(C("BD_END_DT") <= cutoff)
        reference = aired.group_by(SLOT).agg(C("VIEWER_CNT").mean().alias("slot_viewers"))
        rows = (plans.filter(C("history_cutoff") == cutoff).select("BD_PRGM_ID", *SLOT)
                .join(reference, on=SLOT, how="left", validate="m:1"))
        batches.append(rows.select("BD_PRGM_ID",
                                   expected_viewers=pl.coalesce("slot_viewers", pl.lit(aired["VIEWER_CNT"].mean(),
                                                                                      dtype=pl.Float64)),
                                   exact_viewer_slot=C("slot_viewers").is_not_null()))
    return plans.join(pl.concat(batches), on="BD_PRGM_ID", how="left", validate="1:1", maintain_order="left")


def coverage(frame):
    return dict(n=frame.height, planned_units_n=int(frame["SALE_EXPT_CQTY"].is_not_null().sum()),
                expected_viewers_n=int(frame["expected_viewers"].is_not_null().sum()),
                exact_viewer_slot_n=int(frame["exact_viewer_slot"].sum()),
                pooled_viewer_fallback_n=int((~frame["exact_viewer_slot"] & frame["expected_viewers"].is_not_null()).sum()))


def check_current(saved, cases, target, scales, forecast):
    actual = cases[TARGETS[target]].to_numpy()
    aligned = prior_rows(saved, cases, "TV", target, actual, scales)
    reference = aligned["retained"].to_numpy()
    np.testing.assert_allclose(forecast, reference, rtol=1e-10, atol=1e-7,
                               err_msg="Incumbent forecast does not reproduce the locked final TV model")
    return float(np.abs(forecast - reference).max())


def score_fold(train, test, preds, period, saved, archive, scores, categories):
    final = period == "final"
    errors_vs_archive = {}
    for i, (target, column) in enumerate(TARGETS.items()):
        actual = test[column].to_numpy()
        scales = make_scale(train, test, "TV", target)
        incumbent_errors = np.abs(preds["current"][:, i] - actual)
        if final:
            errors_vs_archive[target] = check_current(saved, test, target, scales, preds["current"][:, i])
        for channel in (("TV", "LIVE", "ONETV") if final else ("TV",)):
            use = np.ones(len(test), dtype=bool) if channel == "TV" else (test["CHANNEL"] == channel).to_numpy()
            scale = scales.filter(use)
            for variant, predicted in preds.items():
                err = np.abs(predicted[use, i] - actual[use])
                levels = summarize_scale(scale, err)
                if len(levels) != 7 or any(r["unscaled_n"] for r in levels):
                    raise ValueError("TV comparisons require seven fully scaled merchandise groups")
                keys = dict(period=period, channel=channel, target=target, variant=variant)
                row = dict(**keys, n=len(err), nmae=float(np.mean([r["nmae_pct"] for r in levels])),
                           mae=float(err.mean()))
                if variant == "current" and channel == "TV":
                    original = archive[period, target]
                    np.testing.assert_allclose([row["nmae"], row["mae"]], [original["macro"], original["mae"]],
                                               rtol=1e-10, atol=1e-7)
                if final:
                    categories.extend(dict(**keys, category=r["category"], n=r["test_n"], nmae=r["nmae_pct"],
                                           mae=r["mae"]) for r in levels)
                    if channel == "TV" and variant != "current":
                        row["ci_vs_current_pp"] = normalized_interval(scale, err - incumbent_errors[use],
                                                                     test["GOODS_CODE"].to_numpy()[use], "TV")
                scores.append(row)
    return errors_vs_archive


def decisions(scores):
    indexed = {(r["period"], r["target"], r["variant"]): r for r in scores if r["channel"] == "TV"}
    results = []
    for target in TARGETS:
        dev = {variant: float(np.mean([indexed[p, target, variant]["nmae"] for p, _, _ in PERIODS[:-1]]))
               for variant in VARIANTS}
        # Ties keep the earlier, simpler feature specification. Only development windows select inputs.
        winner = min(dev, key=dev.get)
        audit = indexed[AUDIT[0], target, winner]["nmae"]
        audit_current = indexed[AUDIT[0], target, "current"]["nmae"]
        final = indexed["final", target, winner]
        interval = final.get("ci_vs_current_pp")
        adopt = bool(winner != "current" and dev[winner] < dev["current"] and audit < audit_current
                     and interval[1] < 0)
        results.append(dict(channel="TV", target=target, variant=winner, dev_nmae=dev[winner],
                            dev_current_nmae=dev["current"], audit_nmae=audit, audit_current_nmae=audit_current,
                            final_nmae=final["nmae"], final_current_nmae=indexed["final", target, "current"]["nmae"],
                            ci_vs_current_pp=interval, adopt=adopt))
    return results


def run(directory):
    panel = pl.read_parquet(directory / "stage2_broadcast_panel.parquet")
    saved = pl.read_parquet(directory / "stage1_tree_forecasts.parquet")
    records = json.loads((directory / "stage1_forecast_improvement.json").read_text(encoding="utf-8"))["periods"]
    archive = {(r["period"], r["target"]): r for r in records
               if r["channel"] == "TV" and r["method"] == "decomposition"}
    folds, scores, categories = [], [], []
    for period, origin, end in [*PERIODS[:-1], AUDIT, PERIODS[-1]]:
        train, test = prepare_fold(panel, origin, end)
        train, test = planning_features(train, panel), planning_features(test, panel)
        predictors = test.drop(TARGETS.values())
        preds = {}
        for variant, columns in VARIANTS.items():
            print(f"{period} TV: {variant}", flush=True)
            preds[variant] = demand.predict(train, predictors, extra_numeric=columns,
                                            decomposition_only=True)["decomposition"]
        match = score_fold(train, test, preds, period, saved, archive, scores, categories)
        folds.append(dict(period=period, origin=origin.isoformat(), end=end.isoformat(), train_n=train.height,
                          test_n=test.height, coverage=dict(train=coverage(train), test=coverage(test)),
                          final_max_abs_difference_from_archived_predictions=match))
    return dict(variants=VARIANTS, folds=folds, scores=scores, categories=categories, decisions=decisions(scores),
                assumptions=dict(planned_units="User identifies SALE_EXPT_CQTY as known before benefit selection; "
                                             "historical data lack version/timing metadata.",
                                 expected_viewers="Mean past VIEWER_CNT for same channel, start-hour and planned "
                                                  "duration; only eligible 40/60-minute TV broadcasts completed "
                                                  "by min(broadcast month start, forecast origin). Fallback is the "
                                                  "mean over eligible earlier broadcasts; missing if no history.",
                                 selection="Lowest mean merchandise-group macro NMAE across the three development "
                                           "windows per target, versus incumbent. Adoption requires improvement on "
                                           "development and audit and a negative upper bound of the paired final "
                                           "SKU-cluster 95% interval. The final period has been reviewed before."))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    data = parser.parse_args().data
    save_json(run(data), data / "stage1_tv_plan_ablation.json")
