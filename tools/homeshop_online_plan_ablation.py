"""Compare the retained online quantity/profit models with two planning-time history estimates."""

from argparse import ArgumentParser
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import polars as pl

from homeshop_candidate_study import PERIODS, normalized_interval, save_json
from homeshop_content_models import ONLINE_TARGETS
from homeshop_content_online import FOLLOWUP_DAYS, GRAIN, build_panel
from homeshop_content_online_features import VARIANTS as HISTORY_GROUPS, ridge_predictions
from homeshop_forecast_improvement import AUDIT
from homeshop_online_demand_candidates import demand_history, fit_scaled_boost, training_scales
from homeshop_online_history_candidates import MEANS, SESSION
from homeshop_scaled_error import make_scale, summarize_scale
from homeshop_tree_online import TARGETS, prepare, prepare_fold
from homeshop_tree_study import DATA, DEVELOPMENT, SOURCE, prior_rows, score


C = pl.col
UNITS = "expected_sample_net_units"
SESSIONS = "expected_online_sessions"
VARIANTS = {
    "current": [], "planned_units": [UNITS], "expected_viewers": [SESSIONS], "both": [UNITS, SESSIONS],
}
HISTORIES = {UNITS: (MEANS[0], "mature_units_mean_28d"), SESSIONS: (SESSION, "sessions_mean_7d")}


def add_estimates(panel):
    """At the campaign/sale planning date, fall back from same-weekday to recent history."""
    return panel.with_columns(pl.coalesce(primary, fallback).alias(name)
                              for name, (primary, fallback) in HISTORIES.items())


def coverage(cases):
    rows = []
    for channel in ("EC", "ETV"):
        group = cases.filter(C("CHANNEL") == channel)
        for name, (primary, fallback) in HISTORIES.items():
            counts = group.select(
                C(primary).is_not_null().sum().alias("weekday_history_n"),
                (C(primary).is_null() & C(fallback).is_not_null()).sum().alias("recent_fallback_n"),
                C(name).is_null().sum().alias("missing_n"),
            ).row(0, named=True)
            if sum(counts.values()) != group.height:
                raise ValueError("Proxy availability does not partition the evaluation rows")
            rows.append(dict(channel=channel, feature=name, n=group.height, **counts))
    return rows


def predict_variants(train, plans):
    tr_scale, te_scale = training_scales(train, plans)
    tr_history, _ = demand_history(train, tr_scale)
    te_history, _ = demand_history(plans, te_scale)
    response = train.select(ONLINE_TARGETS).to_numpy() / tr_scale[:, :2]
    etv = (plans["CHANNEL"] == "ETV").to_numpy()
    predictions = {}
    for name, fields in VARIANTS.items():
        ridge = dict(ridge_predictions(train, plans, {k: HISTORY_GROUPS[k] + fields for k in ("traffic", "combined")}))
        tr_x, te_x = tr_history, te_history
        if fields:
            # ETV's retained tree learns differences relative to each channel/category scale.
            kinds = [0 if f == UNITS else 2 for f in fields]
            tr_x = np.column_stack((tr_history, train.select(fields).to_numpy() / tr_scale[:, kinds]))
            te_x = np.column_stack((te_history, plans.select(fields).to_numpy() / te_scale[:, kinds]))
        boosted = fit_scaled_boost(train, plans, tr_x, te_x, response, te_scale, units_only=True)
        units = np.where(etv, boosted[:, 0], ridge["traffic"][:, 0])
        predictions[name] = dict(units=np.maximum(0, units), profit=ridge["combined"][:, 1])
    return predictions


def verify_same_weekday_history(cases, raw):
    """Check independent calendar cutoffs against raw data before fitting any feature variant."""
    prior = raw.partition_by(["CHANNEL", "MGROUP", "weekday"], as_dict=True)
    days = [0, len(cases) // 3, len(cases) - 1]
    chosen = pl.concat([cases[days], cases.filter(C("history_asof") < C("DATE")).head(2)])
    for row in chosen.to_dicts():
        group = prior[row["CHANNEL"], row["MGROUP"], row["weekday"]]
        for field, output, lag in (("sample_net_units", MEANS[0], FOLLOWUP_DAYS + 1), ("SESSION_CNT", SESSION, 1)):
            recent = group.filter(C("DATE") <= row["history_asof"] - timedelta(days=lag)).sort("DATE").tail(8)
            expected = recent[field].mean() if recent.height >= 3 else None
            observed = row[output]
            if expected is None and observed is None:
                continue
            if expected is None or observed is None or not np.isclose(expected, observed):
                raise ValueError(f"{field} did not respect the historical planning cutoff for {row['DATE']}")


def run(directory=DATA, source=SOURCE):
    raw = build_panel(source)
    full = add_estimates(prepare(raw, source))
    verify_same_weekday_history(full, raw)
    archive = pl.read_parquet(directory / "stage1_tree_forecasts.parquet")
    adopted = json.loads((directory / "stage1_tree_comparison.json").read_text(encoding="utf8"))["decisions"]
    signatures = {(r["channel"], r["target"]): r["incumbent"] for r in adopted
                  if not r["adopt"] and r["channel"] in ("EC", "ETV")}
    if signatures != {("EC", "units"): "base", ("ETV", "units"): "scaled_boost",
                      ("EC", "profit"): "base", ("ETV", "profit"): "base"}:
        raise ValueError("Review the ablation's base predictors against the latest model decisions")
    previous = json.loads((directory / "stage1_forecast_improvement.json").read_text(encoding="utf8"))
    archived_scores = {(r["period"], r["channel"], r["target"], r["method"]): r["macro"] for r in previous["periods"]}
    folds, scores, categories, intervals = [], [], [], {}
    for period, origin, end in [*PERIODS[:-1], AUDIT, PERIODS[-1]]:
        train, test = prepare_fold(full, origin, end)
        predictors = test.drop("SESSION_CNT", *(k for k in test.columns if k.startswith("sample_")))
        preds = predict_variants(train, predictors)
        folds.append(dict(period=period, train_n=train.height, test_n=test.height, coverage=coverage(test),
                          train_last=train["DATE"].max().isoformat(), test_start=test["DATE"].min().isoformat(),
                          test_end=test["DATE"].max().isoformat(), earliest_planning=test["history_asof"].min().isoformat()))
        for channel in ("EC", "ETV"):
            mask = (test["CHANNEL"] == channel).to_numpy()
            cases = test.filter(mask)
            clusters = cases["DATE"].dt.truncate("1w").to_numpy()
            for target, field in TARGETS.items():
                truth = cases[field].to_numpy()
                scales = make_scale(train, cases, channel, target)
                incumbent = preds["current"][target][mask]
                if period == "final":
                    old = prior_rows(archive, cases, channel, target, truth, scales)
                    if not np.allclose(incumbent, old["retained"].to_numpy(), atol=1e-5, rtol=1e-10):
                        raise ValueError(f"Stored final predictions differ for {channel}/{target}")
                for variant in VARIANTS:
                    prediction = preds[variant][target][mask]
                    overall = score(truth, prediction, scales["scale"].to_numpy(), cases["MGROUP"].to_numpy())
                    if variant == "current" and not np.isclose(overall["macro"], archived_scores[
                            period, channel, target, signatures[channel, target]], atol=1e-7, rtol=1e-10):
                        raise ValueError(f"Retained macro NMAE changed in {period} for {channel}/{target}")
                    record = dict(period=period, channel=channel, target=target, variant=variant)
                    scores.append(dict(**record, n=len(cases), nmae=overall["macro"], mae=overall["mae"]))
                    if period == "final":
                        error = np.abs(truth - prediction)
                        interval = normalized_interval(scales, error - np.abs(truth - incumbent), clusters, channel)
                        intervals[channel, target, variant] = interval
                        for cat in summarize_scale(scales, error):
                            categories.append(dict(**record, category=cat["category"], n=cat["test_n"],
                                                   nmae=cat["nmae_pct"], mae=cat["mae"]))
        print(f"{period}: {len(test):,} online rows × {len(VARIANTS)} variants", flush=True)

    metrics = {(r["period"], r["channel"], r["target"], r["variant"]): r["nmae"] for r in scores}
    decisions = []
    for channel in ("EC", "ETV"):
        for target in TARGETS:
            dev = {k: float(np.mean([metrics[d, channel, target, k] for d in DEVELOPMENT])) for k in VARIANTS}
            winner = min(VARIANTS, key=dev.get)
            audit, base_audit = (metrics[AUDIT[0], channel, target, k] for k in (winner, "current"))
            final, base_final = (metrics["final", channel, target, k] for k in (winner, "current"))
            ci = intervals[channel, target, winner]
            decisions.append(dict(channel=channel, target=target, variant=winner, dev_nmae=dev[winner],
                                  dev_current_nmae=dev["current"], audit_nmae=audit, audit_current_nmae=base_audit,
                                  final_nmae=final, final_current_nmae=base_final, ci_vs_current_pp=ci,
                                  adopt=bool(dev[winner] < dev["current"] and audit < base_audit and ci[1] < 0)))
    return dict(folds=folds, scores=scores, decisions=decisions, categories=categories, method=dict(
        grain="One observed EC/ETV channel × mid-category × selling date, including zero-order days. Response is sample net units and sample contribution KRW.",
        planned_units="Proxy: up to eight prior same selling weekdays' mature sample net units in the same channel and category. Latest date <= history_asof - 22 days.",
        expected_viewers="Proxy: up to eight prior same selling weekdays' sessions in the same channel and category. Latest date <= history_asof - 1 day.",
        fallback="Fewer than three eligible same weekdays: frozen 28-day mature demand mean or 7-day session mean. Remaining cold starts: training-median/missing indicator for Ridge, missing values for HGB.",
        decision_date="Campaign launch (or sale date for no campaign). Forecasts for multi-day campaigns use only start-date information, while the weekday is that of the selling date.",
        native_online_plan=False, shared_online_fit=True, incumbent_prediction_check="Final rowwise forecasts and all five folds' NMAE validated against archived retained predictions/scores.",
        variants=VARIANTS, validation="3-development-window mean NMAE; audit improvement and final paired week-cluster NMAE difference upper 95% bound below zero. Holdout used previously in model review."))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    path = args.data / "stage1_online_plan_ablation.json"
    save_json(run(args.data, args.source), path)
    print(path)
