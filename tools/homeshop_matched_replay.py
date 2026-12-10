"""Compare same-content registered-offer forecasts with held-out matched arm means."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from homeshop_candidate_study import save_json
from homeshop_adopted_model import MANIFEST
from homeshop_content_online import GRAIN, STRATUM, build_panel
from homeshop_content_att_results import contrasts
from homeshop_content_tv import eligible_airings, with_net_units
from homeshop_control_overlap import SLOT_QUARTER
from homeshop_dose_regression import END, FINAL, MATURITY
from homeshop_forecast_improvement import predict_selected
import homeshop_tree_online as online
import homeshop_tree_tv as tv
import homeshop_tv_demand_candidates as tv_demand


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
C = pl.col
TARGETS = ("units", "profit")
TV_KEY = ["BD_PRGM_ID"]


def attach_archive(cases, scores, keys, outcome_columns):
    """Require both stored forecast outcomes to agree with the source by content identifier."""
    for target, actual_name in zip(TARGETS, outcome_columns, strict=True):
        archive = scores.filter(C("target") == target).select(
            *keys, C("actual").alias("archive_actual"), C("scale").alias(f"scale_{target}"),
            C("retained").alias(f"pred_{target}"))
        cases = cases.join(archive, on=keys, how="left", validate="1:1", maintain_order="left")
        if cases.height != archive.height or not cases.select(
            (C("archive_actual") == C(actual_name)).fill_null(False).all()
            & (C(f"scale_{target}") > 0).all() & C(f"pred_{target}").is_finite().all()
        ).item():
            raise ValueError(f"Missing or mismatched source observations in {target} replay")
        cases = cases.with_columns(C(actual_name).alias(f"obs_{target}")).drop("archive_actual")
    return cases


def eligible(frame, treatment=None):
    registered = C("registered_benefit")
    if treatment is None:
        treatment = ((registered == "coupon") & (C("DC_SAVU_RATE") == 5)).fill_null(False)
    return frame.filter((registered == "none") | treatment).with_columns(treatment.alias("treated"))


def shared(pool, keys):
    blocks = pool.group_by(keys).agg(C("treated").sum().alias("nt"), (~C("treated")).sum().alias("nc"))
    return pool.join(blocks.filter((C("nt") > 0) & (C("nc") > 0)).select(keys), on=keys, how="semi")


def without_offer(plans):
    terms = ("ELIGIBLE_PROMO_CODE", "DC_SAVU_RATE", "COUPON_DIV_CODE", "MAX_DC_SAVU_AMT",
             "GIFT_CODE", "OPRI", "PUAMT")
    return plans.with_columns(
        pl.lit("none").alias("registered_benefit"),
        *[pl.lit(None, dtype=plans.schema[k]).alias(k) for k in terms if k in plans.columns])


def add_scenarios(rows, identifiers, train, observed_plans, no_offer_plans, scope, decisions):
    """Re-score actual plans, validate against archive, then toggle only the registered offer."""
    identical = [*identifiers, "SALE_EXPT_CQTY"] if scope == "TV" else identifiers
    if not observed_plans.select(identical).equals(no_offer_plans.select(identical)):
        raise ValueError("The two scenarios must retain identical content IDs and TV planned quantity")
    plans = pl.concat([observed_plans, no_offer_plans], how="vertical")
    estimate = predict_selected(train, plans, scope, decisions)
    n = observed_plans.height
    if not np.isfinite(estimate).all():
        raise ValueError("A replay forecast is not finite")
    keyed = observed_plans.select(identifiers)
    for i, target in enumerate(TARGETS):
        keyed = keyed.with_columns(pl.Series(f"check_{target}", estimate[:n, i]),
                                   pl.Series(f"no_offer_{target}", estimate[n:, i]))
    result = rows.join(keyed, on=identifiers, how="left", validate="1:1", maintain_order="left")
    fitted = result.filter(C("treated"))
    for target in TARGETS:
        if not np.allclose(fitted[f"check_{target}"].to_numpy(), fitted[f"pred_{target}"].to_numpy(),
                           atol=1e-5, rtol=1e-10):
            raise ValueError(f"{scope}/{target}: rescored factual predictions differ from locked archive")
    return result


def list_members(frame, tv_case, extended=False):
    columns = ["DATE", "ELIGIBLE_PROMO_CODE", "MGROUP", "CATEGORY_NM", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT",
               "COUPON_DIV_CODE", "planning_asof", "registered_benefit"]
    if tv_case:
        columns += ["BD_PRGM_ID", "BD_START_DT", "BASE_PRICE", "GOODS_CODE", "SALE_EXPT_CQTY"]
    if extended:
        columns += [key for key in ("CHANNEL", "LIVE_YN", "EXPT_RUN_MTIME", "GIFT_CODE", "OPRI", "PUAMT",
                                    "scale_units", "scale_profit") if key in frame.columns]
    return frame.sort("DATE", *TV_KEY if tv_case else []).select(
        *columns, *[f"{prefix}_{t}" for t in TARGETS for prefix in ("obs", "pred", "no_offer")]).to_dicts()


def cell_summary(group, keys):
    controls, trials = group.filter(~C("treated")), group.filter(C("treated"))
    case = dict(stratum=group.select(keys).row(0, named=True), n_control=controls.height, n_treated=trials.height)
    for target in TARGETS:
        actual_c, actual_t = (float(arm[f"obs_{target}"].mean()) for arm in (controls, trials))
        pred_c, pred_t = (float(arm[f"pred_{target}"].mean()) for arm in (controls, trials))
        denominator = (controls[f"scale_{target}"].mean() + trials[f"scale_{target}"].mean()) / 2
        factual_gap = actual_t - actual_c
        predicted_gap = pred_t - pred_c
        cf = float(trials[f"no_offer_{target}"].mean())
        scenario_gap = pred_t - cf
        case[target] = dict(control_actual=actual_c, treated_actual=actual_t,
                            control_predicted=pred_c, treated_predicted=pred_t, actual_delta=factual_gap,
                            predicted_delta=predicted_gap, abs_error=abs(predicted_gap - factual_gap),
                            scale=denominator, treated_predicted_without_offer=cf, scenario_delta=scenario_gap,
                            scenario_abs_error=abs(scenario_gap - factual_gap))
    for mode, metric in [("joint_error", "abs_error"), ("scenario_joint_error", "scenario_abs_error")]:
        case[mode] = float(100 * np.mean([case[t][metric] / case[t]["scale"] for t in TARGETS]))
    case["observed_net_units_delta"] = float(trials["net_units"].mean() - controls["net_units"].mean())
    return case


def summarize(channel, cases, pool, matched, keys, contrast="coupon5", include_members=False):
    tv_case = channel in ("LIVE", "ONETV")
    result = dict(channel=channel, contrast=contrast, all_rows=cases.height,
                  eligible_control=pool.filter(~C("treated")).height, eligible_treated=pool.filter(C("treated")).height,
                  cells=0, matched_control=0, matched_treated=0, metrics=None, best=None, closest_scenario=None,
                  largest_overlap=None, distribution=None, all_cells=[], observed_net_units_delta=None)
    if matched.is_empty():
        return result
    groups = matched.sort(keys).partition_by(keys, maintain_order=True)
    cells = [cell_summary(group, keys) for group in groups]
    weight = np.array([c["n_treated"] for c in cells])
    result.update(cells=len(cells), matched_control=sum(c["n_control"] for c in cells),
                  matched_treated=int(weight.sum()), metrics={},
                  observed_net_units_delta=float(np.average([c["observed_net_units_delta"] for c in cells], weights=weight)))
    for target in TARGETS:
        measures = [c[target] for c in cells]
        def average(field):
            return float(np.average([m[field] for m in measures], weights=weight))
        metrics = {k: average(k) for k in ("control_actual", "treated_actual", "actual_delta",
                                           "predicted_delta", "scenario_delta")}
        for field, name in [("abs_error", "abs_error"), ("scenario_abs_error", "scenario_abs_error")]:
            errors = [m[field] for m in measures]
            metrics[name + "_mean"] = average(field)
            metrics[name + "_median"] = float(np.median(errors))
            metrics[name + "_p90"] = float(np.quantile(errors, .9))
        if include_members:
            zero_errors = np.abs([m["actual_delta"] for m in measures])
            denom = np.array([m["scale"] for m in measures])
            metrics["zero_mae"] = float(np.average(zero_errors, weights=weight))
            metrics["zero_nmae_pct"] = float(100 * np.average(zero_errors / denom, weights=weight))
            metrics["scenario_nmae_pct"] = float(100 * np.average(
                [m["scenario_abs_error"] / m["scale"] for m in measures], weights=weight))
            if metrics["zero_mae"] > 0:
                metrics["relative_mae_reduction_pct"] = 100 * (1 - metrics["scenario_abs_error_mean"] / metrics["zero_mae"])
            else:
                metrics["relative_mae_reduction_pct"] = None
        result["metrics"][target] = metrics
    selected = {name: min(range(len(cells)), key=lambda i: cells[i][metric]) for name, metric in
                [("best", "joint_error"), ("closest_scenario", "scenario_joint_error")]}
    # This example depends only on assignment counts and matching keys, not fitted or actual outcomes.
    selected["largest_overlap"] = max(range(len(cells)), key=lambda i: (
        min(cells[i]["n_control"], cells[i]["n_treated"]), cells[i]["n_control"] + cells[i]["n_treated"]))
    for output_key, i in selected.items():
        group = groups[i]
        result[output_key] = dict(**cells[i], control_rows=list_members(group.filter(~C("treated")), tv_case),
                                  treated_rows=list_members(group.filter(C("treated")), tv_case))
    result["distribution"] = {field: {q: float(np.quantile([c[field] for c in cells], percentile))
        for q, percentile in [("minimum", 0), ("median", .5), ("p90", .9), ("maximum", 1)]}
        for field in ("joint_error", "scenario_joint_error")}
    if include_members:
        for cell, group in zip(cells, groups, strict=True):
            cell["control_rows"] = list_members(group.filter(~C("treated")), tv_case, extended=True)
            cell["treated_rows"] = list_members(group.filter(C("treated")), tv_case, extended=True)
    result["all_cells"] = cells
    return result


def channel_results(channel, cases, scored, keys, offers, multi):
    summaries = []
    for code, _, treatment, _ in offers:
        pool = eligible(cases, treatment)
        matched = shared(eligible(scored, treatment), keys)
        summaries.append(summarize(channel, cases, pool, matched, keys, code, multi))
    return summaries


def check_registered_types(cases, criteria):
    multiplicity = pl.sum_horizontal([condition.cast(pl.Int8) for condition in criteria])
    if cases.filter(multiplicity != (C("registered_benefit") != "none").cast(pl.Int8)).height:
        raise ValueError("Observed registered offer does not belong to exactly one tested regime")


def run(directory=DATA, source=SOURCE, multi=False):
    decisions = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    archive = pl.read_parquet(directory / decisions["ledger"])
    raw = pl.read_parquet(directory / "stage2_broadcast_panel.parquet")
    offers = [contrast for contrast in contrasts(True) if contrast[0] != "promo" and (multi or contrast[0] == "coupon5")]
    criteria = [condition for _, _, condition, _ in offers]
    any_treatment = pl.any_horizontal(criteria)
    tv_train, tv_test = tv.prepare_fold(raw, FINAL, END, include_planned_units=True)
    if tv_train["BD_END_DT"].max() > FINAL - MATURITY:
        raise ValueError("TV fit used outcomes that were not mature at the forecast origin")
    meta = with_net_units(eligible_airings(raw)).join(tv_test.select(TV_KEY), on=TV_KEY, how="semi").with_columns(
        C("BD_START_DT").dt.date().alias("DATE"), C("BD_START_DT").dt.truncate("1q").alias("quarter"),
        net_units=C("net_units_derived"), planning_asof=pl.lit(FINAL))
    factual_tv = attach_archive(meta, archive.filter(C("scope") == "TV"), TV_KEY, list(tv.TARGETS.values()))
    if multi:
        check_registered_types(factual_tv, criteria)
        gift_map = pl.read_parquet(source / "data/promotion_gifts.parquet", columns=["PROMO_CODE", "GIFT_CODE", "PUAMT"])
        gift_value = pl.read_parquet(source / "data/gifts.parquet", columns=["PROL_GIFT_CODE", "OPRI"])
        gift_map = gift_map.join(gift_value, left_on="GIFT_CODE", right_on="PROL_GIFT_CODE", validate="m:1")
        factual_tv = factual_tv.join(gift_map, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
        if factual_tv.filter((C("registered_benefit") == "gift") & C("OPRI").is_null()).height:
            raise ValueError("Missing gift metadata for a registered TV gift")
    tv_pool = eligible(factual_tv, any_treatment)
    tv_matched = shared(tv_pool, SLOT_QUARTER)
    treated = tv_matched.filter(C("treated")).sort("BD_START_DT", "BD_PRGM_ID")
    if treated.height:
        past = raw.filter(C("BD_END_DT") <= FINAL)
        plans = treated.select(tv_demand.PLAN_FIELDS)
        with_offer = tv_demand.prepare(plans, past, as_of=FINAL)
        baseline = tv_demand.prepare(without_offer(plans), past, as_of=FINAL)
        tv_matched = add_scenarios(tv_matched, TV_KEY, tv_train, with_offer, baseline, "TV", decisions)
    results = []
    for channel in ("LIVE", "ONETV"):
        same = C("CHANNEL") == channel
        results.extend(channel_results(channel, factual_tv.filter(same), tv_matched.filter(same), SLOT_QUARTER, offers, multi))

    online_panel = online.prepare(build_panel(source), source)
    online_train, online_test = online.prepare_fold(online_panel, FINAL, END)
    if online_train["DATE"].max() >= online_test["history_asof"].min() - MATURITY:
        raise ValueError("Online fit used outcomes that were not mature at the earliest offer launch")
    for channel in ("EC", "ETV"):
        factual = attach_archive(online_test.filter(C("CHANNEL") == channel),
            archive.filter(C("scope") == channel), GRAIN, list(online.TARGETS.values())).with_columns(
                net_units=C("sample_net_units"), planning_asof=C("history_asof"))
        if multi:
            check_registered_types(factual, criteria)
        pool = eligible(factual, any_treatment)
        matched = shared(pool, STRATUM)
        treated = matched.filter(C("treated")).select(GRAIN)
        if treated.height:
            plans = online_test.join(treated, on=GRAIN, how="semi")
            plans = plans.drop(*[k for k in plans.columns if k.startswith("sample_")], "SESSION_CNT")
            matched = add_scenarios(matched, GRAIN, online_train, plans, without_offer(plans), channel, decisions)
        results.extend(channel_results(channel, factual, matched, STRATUM, offers, multi))
    result = {
        "model_selection": MANIFEST,
        "contrast": "registered 5% coupon versus no registered offer; both arms permit realized card discounts",
        "period": ["2026-08-01", archive["DATE"].max().isoformat()],
        "training": {"TV": {"n": tv_train.height, "latest_outcome_end": tv_train["BD_END_DT"].max().isoformat()},
                     "online": {"n": online_train.height, "latest_sale_date": online_train["DATE"].max().isoformat(),
                                "earliest_holdout_planning_date": online_test["history_asof"].min().isoformat()}},
        "factual_prediction": "Mean of actual-plan forecasts for treated minus mean of actual-plan forecasts for controls.",
        "same_content_prediction": "For each treated row hold its planning-date information fixed and remove its registered "
            "coupon terms. Rebuild TV offer-dependent historical references. Average the two-plan differences on treated rows.",
        "reference": "Both predictions are compared to realized treated minus control means in the stratum. The individual "
            "untreated potential outcome of a treated broadcast or selling date is unobserved.",
        "selection": "Minimum retrospective per-stratum mean of absolute unit/profit contrast errors divided by their "
            "training-only scales (equally weighted arm means). Stable sort of matching keys breaks ties. Both targets "
            "have 50% weight. Closest examples use test outcomes and cannot establish accuracy. The separate largest_overlap "
            "example maximizes the smaller arm size, then total size, with ties broken by matching keys.",
        "aggregation": "Channel means and mean absolute errors weight strata by treated count. Median and p90 give one vote "
            "to each shared stratum. Every exact shared stratum is included. The final period was reused in model review.",
        "targets": "TV uses gross ordered item quantity, online uses sample net units. Profit is signed contribution KRW. "
            "The observed net-unit contrast is also reported for TV, without a TV forecast for that outcome.",
        "channels": results,
    }
    if multi:
        result.update(
            contrast="One matched comparison per registered coupon rate, points rate, and gift presence, each versus no registered offer. Both arms permit realized card discounts.",
            contrasts={code: label for code, label, _, _ in offers},
            same_content_prediction="Hold each treated row and planning-time history fixed. Toggle its observed registered offer plus its associated rate, cap, coupon class or gift to no registration. Recompute TV offer-dependent historical references.",
            gift_inputs="TV uses gift registration and gift-specific historical demand and margin. Gift ID, face value and cost are metadata there. Online uses registration and the gift face value.",
            scope="Each registered holdout case belongs to exactly one tested regime. Controls can recur in different regime-versus-none contrasts. Unsupported channel-regimes are reported with zero shared cells. Card rate is not a signed pre-decision predictor in the adopted models.",
        )
    return json.loads(json.dumps(result, default=lambda value: value.isoformat(), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--multi", action="store_true", help="Evaluate all registered regimes and archive every matched row.")
    args = parser.parse_args()
    replay = run(args.data, args.source, args.multi)
    save_json(replay, args.data / ("stage2_multi_offer_replay.json" if args.multi else "stage2_matched_replay.json"))
    print([(r["channel"], r["contrast"], r["cells"], r["matched_control"], r["matched_treated"]) for r in replay["channels"]])
