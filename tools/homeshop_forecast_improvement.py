"""Chronological comparison of planning-time TV and online conditional-mean forecasts."""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

import homeshop_content_online_features as online
import homeshop_content_tv_forecast as tv
import homeshop_online_demand_candidates as demand
import homeshop_online_history_candidates as histories
import homeshop_tv_demand_candidates as airings
from homeshop_candidate_study import PERIODS, normalized_interval, save_json
from homeshop_content_models import ONLINE_TARGETS
from homeshop_content_online import build_panel
from homeshop_dose_regression import MATURITY, split
from homeshop_scaled_error import make_scale, summarize_scale


C = pl.col
TARGETS = ("units", "profit")
TV_OUTCOMES = ["ORD_CQTY", "CONTB_PRFT_AMT"]
AUDIT = ("audit25", datetime(2025, 2, 1), datetime(2025, 5, 1))
ADOPTED_DECISIONS = [
    {"channel": channel, "target": target, "method": method, "adopt": True,
     "extra_numeric": ["SALE_EXPT_CQTY"] if channel == "TV" else []}
    for channel, methods in [("TV", ("decomposition", "decomposition")),
                             ("EC", ("base", "base")), ("ETV", ("scaled_boost", "base"))]
    for target, method in zip(TARGETS, methods, strict=True)
]


def online_forecasts(train, test):
    previous = dict(online.ridge_predictions(train, test, {g: online.VARIANTS[g] for g in ("traffic", "combined")}))
    estimates = {"base": np.column_stack((previous["traffic"][:, 0], previous["combined"][:, 1]))}
    estimates.update(demand.predict(train, test))
    estimates.update(histories.predict(train, test))
    estimates["naive"] = estimates.pop("online_weekday_history")
    return estimates


def tv_forecasts(train, test):
    estimates = airings.predict(train, test)
    estimates["tv_slot_prior"] = estimates.pop("naive")
    # Simple benchmark uses the same product and format, backing off to category for rare SKUs.
    keys = ["CHANNEL", "EXPT_RUN_MTIME"]
    local = train.group_by("GOODS_CODE", *keys).agg(pl.len().alias("n"), C(TV_OUTCOMES).mean()).filter(C("n") >= 3)
    category = train.group_by("MGROUP", *keys).agg(C(TV_OUTCOMES).mean())
    reference = (test.select("GOODS_CODE", "MGROUP", *keys)
                 .join(local, on=["GOODS_CODE", *keys], how="left", validate="m:1", maintain_order="left")
                 .join(category, on=["MGROUP", *keys], how="left", validate="m:1", suffix="_category", maintain_order="left"))
    estimates["naive"] = reference.select(pl.coalesce(f, f + "_category", pl.lit(train[f].mean())) for f in TV_OUTCOMES).to_numpy()
    return estimates


def retained_method(decision):
    if "family" in decision:
        return decision["family"] if decision["adopt"] else decision["incumbent"]
    return decision["method"] if decision["adopt"] else "base"


def _tree_forecasts(train, plans, channel, choices):
    from homeshop_tree_models import design, predict
    if channel == "TV":
        import homeshop_tree_tv as adapter
        train = train.sort("BD_START_DT", "BD_PRGM_ID")
    else:
        import homeshop_tree_online as adapter
        train = adapter.with_seasonality(train).sort("DATE", "CHANNEL", "MGROUP")
        plans = adapter.with_seasonality(plans)
    matrices = {}
    forecasts = {}
    for target, decision in choices.items():
        features = decision["features"]
        if features not in ("basic", "enriched"):
            raise ValueError(f"Unknown tree feature set {features!r}")
        if features not in matrices:
            matrices[features] = design(train, plans, adapter.fields(features == "enriched"))
        x, new = matrices[features]
        forecasts[target] = predict(x, train[adapter.TARGETS[target]].to_numpy(), new, decision["family"], target)
    return forecasts


def _adopted_forecast(train, plans, channel, choices):
    """Fit only the components used in the final planning model."""
    units, profit = choices["units"], choices["profit"]
    if channel == "TV":
        if (units["method"], profit["method"]) != ("decomposition", "decomposition") or (
                units["extra_numeric"] != profit["extra_numeric"]):
            raise ValueError("The TV decomposition uses one feature set for quantity and profit")
        return airings.predict(train, plans, extra_numeric=units["extra_numeric"],
                               decomposition_only=True)["decomposition"]
    if units["extra_numeric"] or profit["extra_numeric"] or profit["method"] != "base":
        raise ValueError("The final online profit and quantity estimators use the retained history features")
    variants = {"combined": online.VARIANTS["combined"]}
    if units["method"] == "base":
        variants["traffic"] = online.VARIANTS["traffic"]
    ridge = dict(online.ridge_predictions(train, plans, variants))
    if units["method"] == "base":
        quantity = ridge["traffic"][:, 0]
    elif units["method"] == "scaled_boost":
        tr_scale, te_scale = demand.training_scales(train, plans)
        tr_history, _ = demand.demand_history(train, tr_scale)
        te_history, _ = demand.demand_history(plans, te_scale)
        y = train.select(ONLINE_TARGETS).to_numpy() / tr_scale[:, :2]
        quantity = demand.fit_scaled_boost(train, plans, tr_history, te_history, y, te_scale, units_only=True)[:, 0]
    else:
        raise ValueError(f"Unsupported online quantity estimator {units['method']!r}")
    return np.column_stack((quantity, ridge["combined"][:, 1]))


def predict_selected(train, plans, channel, decisions=None):
    """Score prepared planning rows, using the reviewed method for each outcome.

    Supply cutoff-safe training rows and planning features in the same format
    used by airings.prepare / histories.prepare. For EC or ETV pass joint
    online training data, and plans from just the requested channel. The
    default scores the final specification. Pass an archived study's decisions
    to reproduce that study. Columns are expected units and signed contribution profit.
    """
    if decisions is None:
        decisions = ADOPTED_DECISIONS
    elif isinstance(decisions, dict):
        decisions = decisions["decisions"]
    rows = [d for d in decisions if d["channel"] == channel]
    if len(rows) != len(TARGETS) or {d["target"] for d in rows} != set(TARGETS):
        raise ValueError("Both model decisions for this channel are required")
    if channel != "TV" and (channel not in ("EC", "ETV") or set(plans["CHANNEL"].unique()) != {channel}):
        raise ValueError("Pass TV broadcasts or the requested online channel's planning rows")
    if all("extra_numeric" in r for r in rows):
        return _adopted_forecast(train, plans, channel, {r["target"]: r for r in rows})
    tree_choices = {r["target"]: r for r in rows if "family" in r and r["adopt"]}
    forecasts = _tree_forecasts(train, plans, channel, tree_choices) if tree_choices else {}
    if len(forecasts) < len(TARGETS):
        prior = tv_forecasts(train, plans) if channel == "TV" else online_forecasts(train, plans)
        for r in rows:
            target = r["target"]
            if target not in forecasts:
                method = retained_method(r)
                forecasts[target] = prior[method][:, TARGETS.index(target)]
    return np.column_stack([forecasts[target] for target in TARGETS])


def evaluate_scope(period, channel, train, test, predictions, locked, audit):
    targets = TV_OUTCOMES if channel == "TV" else ONLINE_TARGETS
    outcomes = test.select(targets).to_numpy()
    if any(a.shape != outcomes.shape or not np.isfinite(a).all() or (a[:, 0] < 0).any() for a in predictions.values()):
        raise ValueError("Forecasts must have one finite quantity and signed profit for each evaluation row")
    periods, decisions, categories, examples = [], [], [], []
    for i, target in enumerate(TARGETS):
        actual = outcomes[:, i]
        scale = make_scale(train, test, channel, target)
        by_model, detail = {}, {}
        for method, pred in predictions.items():
            deviation = pred[:, i] - actual
            cells = summarize_scale(scale, np.abs(deviation))
            if len(cells) != 7 or any(row["unscaled_n"] for row in cells):
                raise ValueError("Each run requires the same seven fully scored merchandise categories")
            row = {"period": period, "channel": channel, "target": target, "method": method,
                   "macro": float(np.mean([r["nmae_pct"] for r in cells])),
                   "mae": float(np.abs(deviation).mean()), "n": len(test),
                   "bias_pct": float(100 * deviation.sum() / np.abs(actual).sum())}
            periods.append(row)
            by_model[method] = row
            detail[method] = {r["category"]: r for r in cells}
        if period != "final":
            continue
        method, dev, base_dev = locked[channel, target]
        base, winner = by_model["base"], by_model[method]
        delta = np.abs(predictions[method][:, i] - actual) - np.abs(predictions["base"][:, i] - actual)
        clusters = test["GOODS_CODE"].to_numpy() if channel == "TV" else test["DATE"].dt.truncate("1w").to_numpy()
        interval = normalized_interval(scale, delta, clusters, channel)
        audit_score = audit[channel, target, method]
        audit_base = audit[channel, target, "base"]
        adopted = bool(method != "base" and interval[1] < 0 and audit_score < audit_base)
        for k, v in detail[method].items():
            categories.append({"channel": channel, "target": target, "category": k, "test_n": v["test_n"],
                               "base_nmae": detail["base"][k]["nmae_pct"], "nmae": v["nmae_pct"], "mae": v["mae"]})
        decisions.append({"channel": channel, "target": target, "method": method, "base_nmae": base["macro"],
                          "nmae": winner["macro"], "delta_pp": winner["macro"]-base["macro"], "mae": winner["mae"],
                          "base_mae": base["mae"], "naive_nmae": by_model["naive"]["macro"],
                          "dev_nmae": dev, "base_dev_nmae": base_dev, "interval": interval,
                          "audit_nmae": audit_score, "base_audit_nmae": audit_base,
                          "better_categories": sum(v["nmae_pct"] < detail["base"][k]["nmae_pct"] - 1e-10
                                                   for k,v in detail[method].items()),
                          "bias_pct": winner["bias_pct"], "base_bias_pct": base["bias_pct"], "adopt": adopted})
        if channel == "TV":
            ids = test.select("MGROUP", "CHANNEL", "BD_PRGM_ID", "GOODS_CODE", C("BD_START_DT").dt.date().alias("DATE"))
        else:
            ids = test.select("MGROUP", "CHANNEL", "DATE", "ELIGIBLE_PROMO_CODE")
        retained = retained_method(decisions[-1])
        examples.append(ids.with_columns(scope=pl.lit(channel), target=pl.lit(target), candidate=pl.lit(method),
                        retained_model=pl.lit(retained), scale=scale["scale"],
                        actual=pl.Series(actual).cast(pl.Float64), baseline=pl.Series(predictions["base"][:, i]),
                        naive=pl.Series(predictions["naive"][:, i]), forecast=pl.Series(predictions[method][:, i]),
                        retained_forecast=pl.Series(predictions[retained][:, i])))
    return periods, decisions, categories, examples


def development_selection(rows):
    scores = pl.DataFrame(rows).filter(~C("method").is_in(["naive", "tv_slot_prior"])).group_by("channel", "target", "method").agg(
        pl.len().alias("n_folds"), C("macro").mean())
    if scores["n_folds"].min() != 3 or scores["n_folds"].max() != 3:
        raise ValueError("Select candidates from exactly three earlier evaluation windows")
    locked = {}
    for (channel, target), pool in scores.partition_by(["channel", "target"], as_dict=True).items():
        winner = pool.sort("macro", "method").row(0, named=True)
        locked[channel, target] = (winner["method"], winner["macro"], pool.filter(C("method") == "base")["macro"].item())
    return locked


def format_scores(forecasts):
    """Compare the retained forecasts with the incumbent inside each individual channel."""
    keys = ["CHANNEL", "target"]
    cells = forecasts.group_by(*keys, "MGROUP").agg(
        pl.len().alias("n"),
        *[(100 * (C(field) - C("actual")).abs() / C("scale")).mean().alias(field)
          for field in ("baseline", "retained_forecast")])
    return (cells.group_by(keys).agg(C("n").sum(), C("baseline", "retained_forecast").mean())
            .with_columns(reduction_pp=C("baseline") - C("retained_forecast"))
            .with_columns(relative_reduction_pct=100 * C("reduction_pp") / C("baseline"))
            .sort(keys).to_dicts())


def low_information_benchmarks(forecasts, tv_train, online_train):
    """Score fixed predictions and the existing comparators on identical retained-model rows."""
    scores, categories = [], []
    for scope in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        is_tv = scope in ("TV", "LIVE", "ONETV")
        train, fields = (tv_train, TV_OUTCOMES) if is_tv else (online_train, ONLINE_TARGETS)
        subset = forecasts.filter(C("scope") == "TV" if scope == "TV" else C("CHANNEL") == scope)
        for target, field in zip(TARGETS, fields, strict=True):
            by_channel = train.group_by("CHANNEL").agg(C(field).mean().alias("channel_mean"),
                                                       pl.len().alias("channel_train_n"))
            cases = (subset.filter(C("target") == target)
                     .join(by_channel, on="CHANNEL", validate="m:1", maintain_order="left")
                     .with_columns(pooled_mean=pl.lit(train[field].mean()), zero=pl.lit(0.0)))
            if not cases.height or cases["channel_mean"].null_count() or (cases["scale"] <= 0).any():
                raise ValueError("Constant baselines require matched training statistics and positive scoring scales")
            results, group_results = [], {}
            for method, column in (("zero", "zero"), ("pooled_mean", "pooled_mean"), ("channel_mean", "channel_mean"),
                                   ("naive", "naive"), ("incumbent", "baseline"), ("retained", "retained_forecast")):
                error = (C(column) - C("actual")).abs()
                groups = cases.group_by("MGROUP").agg(pl.len().alias("n"), (100 * error / C("scale")).mean().alias("nmae"))
                if groups.height != 7:
                    raise ValueError("All seven categories are required for an equal-weight comparison")
                group_results[method] = {r["MGROUP"]: r for r in groups.to_dicts()}
                constant = None
                train_n = train.height
                if method == "zero":
                    constant, train_n = 0.0, 0
                elif method == "pooled_mean":
                    constant = cases[column][0]
                elif method == "channel_mean" and scope != "TV":
                    constant, train_n = cases[column][0], cases["channel_train_n"][0]
                results.append({"channel": scope, "target": target, "method": method, "n": cases.height,
                                "train_n": train_n, "constant": constant, "nmae": groups["nmae"].mean(),
                                "mae": cases.select(error.mean()).item()})
            retained = next(r for r in results if r["method"] == "retained")
            for category, row in sorted(group_results["retained"].items()):
                zero = group_results["zero"][category]["nmae"]
                mean = group_results["pooled_mean"][category]["nmae"]
                categories.append({"channel": scope, "target": target, "category": category, "n": row["n"],
                                   "zero_nmae": zero, "pooled_mean_nmae": mean, "retained_nmae": row["nmae"],
                                   "zero_reduction_pct": 100 * (1 - row["nmae"] / zero) if zero else None,
                                   "mean_reduction_pct": 100 * (1 - row["nmae"] / mean) if mean else None})
            for r in results:
                reduction = r["nmae"] - retained["nmae"]
                scores.append({**r, "retained_nmae": retained["nmae"], "retained_mae": retained["mae"],
                               "reduction_pp": reduction,
                               "relative_reduction_pct": 100 * reduction / r["nmae"] if r["nmae"] else None})
    return {"period": "final", "test_start": forecasts["DATE"].min().isoformat(),
            "test_end": forecasts["DATE"].max().isoformat(),
            "train_end": {"TV": tv_train["BD_END_DT"].max().isoformat(), "online": online_train["DATE"].max().isoformat()},
            "scores": scores, "categories": categories}


def campaign_errors(final, source):
    raw = pl.read_parquet(source / "data/promotions.parquet", columns=["PROMO_CODE","PROMO_START_DT","PROMO_END_DT"])
    scheduled = raw.select(C("PROMO_CODE").alias("ELIGIBLE_PROMO_CODE"),
                           first=C("PROMO_START_DT").dt.date(),
                           last=(C("PROMO_END_DT") - pl.duration(seconds=1)).dt.date())
    groups = (final.filter(C("ELIGIBLE_PROMO_CODE").is_not_null())
              .group_by("CHANNEL", "MGROUP", "target", "ELIGIBLE_PROMO_CODE").agg(
                  C("DATE").min().alias("first_observed"), C("DATE").max().alias("last_observed"), pl.len().alias("days"),
                  C("actual", "baseline", "forecast", "scale").sum())
              .join(scheduled, on="ELIGIBLE_PROMO_CODE", validate="m:1")
              .filter((C("first") == C("first_observed")) & (C("last") == C("last_observed"))
                      & (C("days") == (C("last") - C("first")).dt.total_days()+1))
              .with_columns(error=(C("forecast")-C("actual")).abs(), base_error=(C("baseline")-C("actual")).abs()))
    summary = groups.group_by("CHANNEL","target","MGROUP").agg(
        pl.len().alias("n_campaigns"), C("days").sum().alias("n_cells"),
        nmae=(100*C("error")/C("scale")).mean(), base_nmae=(100*C("base_error")/C("scale")).mean(),
        errors=C("error").sum(), base_errors=C("base_error").sum())
    return (summary.group_by("CHANNEL","target").agg(C("n_campaigns","n_cells").sum(), C("nmae","base_nmae").mean(),
                C("MGROUP").n_unique().alias("represented_categories"),
                mae=C("errors").sum()/C("n_campaigns").sum(), base_mae=C("base_errors").sum()/C("n_campaigns").sum())
            .rename({"CHANNEL":"channel"}).sort("channel","target").to_dicts())


def run(panel, online_panel, source, forecast_output=None):
    frozen = histories.prepare(online_panel, source)
    metrics, decisions, categories, examples, sparse = [], [], [], [], []
    locked, audit = {}, {}
    for period, origin, end in [*PERIODS[:-1], AUDIT, PERIODS[-1]]:
        if period == "audit25":
            locked = development_selection(metrics)
        prepared = airings.prepare(tv.prepare(panel, origin), panel)
        train, test = split(prepared, origin, end)
        # No focal outcomes, realized exposures or unverified plan fields are visible to predictors at scoring time.
        forbidden_tv = [*TV_OUTCOMES, "ORD_AMT", "NET_SALE_AMT", "VIEWER_CNT", "PSAL_GOAL_AMT", "SALE_EXPT_CQTY",
                        "EXPT_CONV_RATE", "goal_to_prior_net_sales", "CARD_RQT_DC_AMT"]
        predictions = tv_forecasts(train, test.drop(forbidden_tv, strict=False))
        results = [evaluate_scope(period, "TV", train, test, predictions, locked, audit)]
        window = frozen.filter(C("return_observed") & (C("DATE") >= origin.date()) & (C("DATE") < end.date()))
        historical = frozen.filter(C("return_observed") & (C("DATE") < window["history_asof"].min() - MATURITY))
        if not set(historical["ELIGIBLE_PROMO_CODE"].drop_nulls()).isdisjoint(window["ELIGIBLE_PROMO_CODE"].drop_nulls()):
            raise ValueError("Overlapping campaigns across the fit and validation dates")
        predictors = window.drop("SESSION_CNT", *(name for name in window.columns if name.startswith("sample_")))
        predicted = online_forecasts(historical, predictors)
        for ch in ("EC", "ETV"):
            mask = window["CHANNEL"] == ch
            results.append(evaluate_scope(period, ch, historical, window.filter(mask),
                           {key: val[mask.to_numpy()] for key, val in predicted.items()}, locked, audit))
        for p, d, c, e in results:
            metrics.extend(p)
            decisions.extend(d)
            categories.extend(c)
            examples.extend(e)
            if period == "audit25":
                audit.update({(r["channel"], r["target"], r["method"]): r["macro"] for r in p})
        if period == "final":
            sparse = window.group_by("CHANNEL","MGROUP").agg(pl.len().alias("test_n"),
                     mean_units=C("sample_net_units").mean(), median_units=C("sample_net_units").median(),
                     zero_units=(C("sample_net_units")==0).sum()).rename({"CHANNEL":"channel","MGROUP":"category"}).sort("channel","category").to_dicts()
    forecasts = pl.concat(examples, how="diagonal_relaxed").sort("scope","target","DATE","MGROUP","BD_PRGM_ID")
    if forecast_output is not None:
        with NamedTemporaryFile(dir=forecast_output.parent, delete=False) as temp:
            forecasts.write_parquet(temp)
        Path(temp.name).replace(forecast_output)
    return {"periods": metrics, "decisions": decisions, "categories": categories, "sparsity": sparse,
            "low_information": low_information_benchmarks(forecasts, train, historical),
            "campaigns": campaign_errors(forecasts, source), "by_format": format_scores(forecasts)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data/processed/homeshop")
    parser.add_argument("--source", type=Path, default=root / "data/raw/홈쇼핑_AX_Challenge_데이터")
    args = parser.parse_args()
    result = run(pl.read_parquet(args.data / "stage2_broadcast_panel.parquet"), build_panel(args.source), args.source,
                 args.data / "stage1_selected_forecasts.parquet")
    save_json(result, args.data / "stage1_forecast_improvement.json")
