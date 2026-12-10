"""Rank matched historical TV plans by fixed-context offer sensitivity and factual estimated profit lift."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
import polars as pl

from homeshop_adopted_model import MANIFEST
from homeshop_candidate_study import save_json
from homeshop_content_models import RATES
from homeshop_control_overlap import SLOT_QUARTER
from homeshop_dose_regression import FINAL, END
from homeshop_forecast_improvement import predict_selected
from homeshop_matched_replay import DATA, SOURCE
from homeshop_planning_cards import catalogs
import homeshop_tree_tv as tv
import homeshop_tv_demand_candidates as demand


C = pl.col
OUTPUT = "stage2_dashboard_demo_cases.json"
OFFER_FIELDS = ["registered_benefit", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "COUPON_DIV_CODE"]


def scenario_grid(train):
    counts = Counter(train.select(OFFER_FIELDS).iter_rows())
    grid = []
    for kind in ("none", "coupon", "points", "gift"):
        rates = RATES.get(kind, [0] if kind == "gift" else [None])
        for rate in rates:
            # This common coupon class and these caps are also present across every observed rate.
            terms = (kind, rate, {"coupon": 25_000, "points": 12_000, "gift": 0}.get(kind),
                     "MD" if kind == "coupon" else None)
            if not counts[terms]:
                raise ValueError(f"No training support for dashboard terms {terms}")
            code = kind + str(rate) if kind in RATES else kind
            grid.append(dict(code=code, benefit=kind, rate_pct=rate, cap_krw=terms[2], coupon_class=terms[3],
                             training_count=counts[terms]))
    return grid


def support_counts(frame, keys):
    return Counter(frame.select(*keys, *OFFER_FIELDS).iter_rows())


def evaluate(train, base, history, grid, decisions):
    inputs = []
    for offer in grid:
        terms = (offer["benefit"], offer["rate_pct"], offer["cap_krw"], offer["coupon_class"])
        scenario = base.with_columns(*[pl.lit(value, dtype=base.schema[field]).alias(field)
                                       for field, value in zip(OFFER_FIELDS, terms, strict=True)])
        inputs.append(demand.prepare(scenario, history, as_of=FINAL))
    # Include actual plan terms separately so original PL/MK coupons remain reproducible.
    inputs.append(demand.prepare(base, history, as_of=FINAL))
    for input_rows in inputs:
        if input_rows["BD_PRGM_ID"].to_list() != base["BD_PRGM_ID"].to_list():
            raise ValueError("Scenario preparation changed the order of broadcast identifiers")
    predictions = predict_selected(train, pl.concat(inputs), "TV", decisions)
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite forecast for a dashboard scenario")
    return predictions.reshape(len(inputs), len(base), 2)


def run(directory=DATA, source=SOURCE):
    replay = json.loads((directory/"stage2_multi_offer_replay.json").read_text(encoding="utf-8"))
    decisions = json.loads((directory/MANIFEST).read_text(encoding="utf-8"))
    if replay["model_selection"] != MANIFEST:
        raise ValueError("Different model versions in the factual and scenario forecasts")
    matches = {}
    for channel in replay["channels"]:
        if channel["channel"] not in ("LIVE", "ONETV"):
            continue
        for cell in channel["all_cells"]:
            for row in cell["treated_rows"]:
                plan_id = row["BD_PRGM_ID"]
                if plan_id in matches:
                    raise ValueError(f"Duplicate historical plan {plan_id}")
                matches[plan_id] = (row, cell["control_rows"], channel["contrast"])
    panel = pl.read_parquet(directory/"stage2_broadcast_panel.parquet").with_columns(
        C("BD_START_DT").dt.truncate("1q").alias("quarter"))
    training, holdout = tv.prepare_fold(panel, FINAL, END, include_planned_units=True)
    history = panel.filter(C("BD_END_DT") <= FINAL)
    training_source = panel.join(training.select("BD_PRGM_ID"), on="BD_PRGM_ID", how="semi")
    holdout_source = panel.join(holdout.select("BD_PRGM_ID"), on="BD_PRGM_ID", how="semi")
    grid = scenario_grid(training_source)
    sku_term_counts = support_counts(training_source, ["GOODS_CODE", "CHANNEL"])
    holdout_strata = support_counts(holdout_source, SLOT_QUARTER)
    candidates = holdout_source.filter(C("BD_PRGM_ID").is_in(list(matches))).sort("BD_PRGM_ID")
    products, gifts = catalogs(source)
    raw_goals = pl.read_parquet(source/"data/broadcasts.parquet", columns=["BD_PRGM_ID", "PSAL_GOAL_AMT"])
    candidates = candidates.join(raw_goals.rename({"PSAL_GOAL_AMT": "source_goal"}), on="BD_PRGM_ID", validate="1:1",
                                 maintain_order="left")
    if len(candidates) != len(matches) or not candidates.select(
        ((C("PSAL_GOAL_AMT") == C("source_goal")) & (C("source_goal") > 0)).fill_null(False).all()).item():
        raise ValueError("Every matched promo plan needs a valid raw broadcast target")
    scores = evaluate(training, candidates.select(demand.PLAN_FIELDS), history, grid, decisions)
    plans = []
    for i, row in enumerate(candidates.iter_rows(named=True)):
        broadcast_id = row["BD_PRGM_ID"]
        archived, controls, code = matches[broadcast_id]
        factual_score, off = scores[-1, i], scores[0, i]
        np.testing.assert_allclose(factual_score, [archived["pred_units"], archived["pred_profit"]], atol=1e-5, rtol=1e-10)
        np.testing.assert_allclose(off, [archived["no_offer_units"], archived["no_offer_profit"]], atol=1e-5, rtol=1e-10)
        strata = tuple(row[key] for key in SLOT_QUARTER)
        scenarios = []
        for j, item in enumerate(grid):
            terms = tuple(item[k] for k in ("benefit", "rate_pct", "cap_krw", "coupon_class"))
            total = holdout_strata[(*strata, *terms)]
            same_terms = terms == tuple(row[k] for k in OFFER_FIELDS)
            if same_terms:
                np.testing.assert_allclose(factual_score, scores[j, i], atol=1e-5, rtol=1e-10)
            units, profit = map(float, scores[j, i])
            scenarios.append(dict(code=item["code"], predicted_units=units, predicted_profit_krw=profit,
                                  delta_units=units-off[0], delta_profit_krw=profit-off[1],
                                  train_sku_channel_count=sku_term_counts[(row["GOODS_CODE"], row["CHANNEL"], *terms)],
                                  holdout_same_stratum_count=total, holdout_other_count=total-int(same_terms)))
        ranges = np.ptp(scores[:-1, i], axis=0)
        scales = np.array([archived["scale_units"], archived["scale_profit"]])
        if not (scales > 0).all():
            raise ValueError("Nonpositive training scale")
        normal = 100 * ranges / scales
        variation = dict(score_pct=float(normal.mean()), units_range=float(ranges[0]), profit_range_krw=float(ranges[1]),
                         units_range_pct=float(normal[0]), profit_range_pct=float(normal[1]),
                         units_scale=scales[0], profit_scale_krw=scales[1])
        observed_t = [row["ORD_CQTY"], row["CONTB_PRFT_AMT"]]
        observed_c = np.mean([[r["obs_units"], r["obs_profit"]] for r in controls], axis=0)
        factual = dict(code=code, benefit=archived["registered_benefit"], rate_pct=archived["DC_SAVU_RATE"],
                       coupon_class=archived["COUPON_DIV_CODE"], cap_krw=archived["MAX_DC_SAVU_AMT"],
                       campaign=archived["ELIGIBLE_PROMO_CODE"], predicted_units=factual_score[0],
                       predicted_profit_krw=factual_score[1], delta_units=factual_score[0]-off[0],
                       delta_profit_krw=factual_score[1]-off[1], actual_units=observed_t[0], actual_profit_krw=observed_t[1],
                       actual_net_sales_krw=row["NET_SALE_AMT"], observed_delta_units=observed_t[0]-observed_c[0],
                       observed_delta_profit_krw=observed_t[1]-observed_c[1])
        if factual["benefit"] == "gift":
            gift = gifts[factual["campaign"]]
            factual.update(gift_code=gift["GIFT_CODE"], gift_name=gift["MODEL_NM"], gift_face_value_krw=gift["OPRI"])
        plans.append(dict(broadcast_id=broadcast_id, channel=row["CHANNEL"], starts_at=row["BD_START_DT"].isoformat(),
                          duration_minutes=row["EXPT_RUN_MTIME"], sku=row["GOODS_CODE"], product=products[row["GOODS_CODE"]],
                          category_code=row["MGROUP"], category=row["CATEGORY_NM"], base_price_krw=row["BASE_PRICE"],
                          planned_units=row["SALE_EXPT_CQTY"], original_goal_krw=row["source_goal"], live=row["LIVE_YN"]=="Y",
                          best_common_grid_code=max(scenarios, key=lambda s: s["predicted_profit_krw"])["code"],
                          variation=variation, factual=factual,
                          matched_controls=[dict(broadcast_id=r["BD_PRGM_ID"], starts_at=r["BD_START_DT"],
                                                 planned_units=r["SALE_EXPT_CQTY"], actual_units=r["obs_units"],
                                                 actual_profit_krw=r["obs_profit"]) for r in controls], scenarios=scenarios))
    stable = sorted(plans, key=lambda p: (p["variation"]["score_pct"], p["broadcast_id"]))
    best = sorted(plans, key=lambda p: (-p["factual"]["delta_profit_krw"], p["broadcast_id"]))
    for name, ordered in (("stability_rank", stable), ("estimated_effect_rank", best)):
        for rank, p in enumerate(ordered, 1):
            p[name] = rank
    complete = sum(all(s["holdout_same_stratum_count"] for s in p["scenarios"]) for p in plans)
    result = dict(period=replay["period"], planning_asof=FINAL.isoformat(), model=MANIFEST,
                  matched_replay="stage2_multi_offer_replay.json", grid=grid,
                  counts=dict(eligible_matched_tv_plans=len(plans), scenarios=len(grid), full_grid_observed_plans=complete,
                              test_tv_airings=holdout.height, training_tv_airings=training.height,
                              all_channel_matched_plans=sum(r["matched_treated"] for r in replay["channels"])),
                  ranking="Ascending mean of (max - min) / training merchandise scale for gross item units and signed "
                          "contribution profit over the same ten single-offer scenarios, times 100. Each target weighs 50%.",
                  optimality="Ranked by predicted contribution-profit difference for the actually executed offer against "
                             "no registered offer on the same broadcast. Observed matched differences are stored separately.",
                  goal_source="broadcasts.PSAL_GOAL_AMT in KRW, joined by BD_PRGM_ID and verified against the panel.",
                  support="Both matched arms allow realized card discounts. Holdout counts use the original TV stratum and "
                          "the precise registration, rate, cap and coupon class. Other scenario scores are model projections.",
                  plans=stable, stability_top10=[p["broadcast_id"] for p in stable[:10]],
                  effect_top10=[p["broadcast_id"] for p in best[:10]])
    save_json(result, directory/OUTPUT)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    print(run(args.data, args.source)["counts"])
