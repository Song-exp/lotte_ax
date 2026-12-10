"""Compare planning-time sales features with the existing TV and EC/ETV baselines."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

import homeshop_content_online_features as online
import homeshop_content_tv_forecast as tv
from homeshop_candidate_contrasts import run as contrasts
from homeshop_content_online import build_panel
from homeshop_dose_regression import DEVELOPMENT, END, FINAL, MATURITY, split
from homeshop_goal_difficulty import GOAL_NUMERIC, add_goal_difficulty, goal_eda
from homeshop_relative_price import PRICE_FEATURES, add_relative_price, price_eda
from homeshop_scaled_error import make_scale, summarize_scale
from homeshop_retail_calendar import (
    CALENDAR_NUMERIC, HOLIDAY_NUMERIC, SEASON_NUMERIC, add_calendar, calendar_support,
)


C = pl.col
PERIODS = [
    ("chuseok25", datetime(2025, 8, 1), datetime(2025, 11, 1)),
    ("seollal26", datetime(2026, 1, 1), datetime(2026, 4, 1)),
    ("development", DEVELOPMENT, FINAL - MATURITY),
    ("final", FINAL, END),
]
TV_GROUPS = {"base": [], "price": PRICE_FEATURES, "season": SEASON_NUMERIC,
             "holiday": HOLIDAY_NUMERIC, "calendar": CALENDAR_NUMERIC,
             "price_calendar": PRICE_FEATURES + CALENDAR_NUMERIC,
             "history_sales": ["goal_history_net_sales"], "raw_goal": ["PSAL_GOAL_AMT"], "goal": GOAL_NUMERIC}
ONLINE_GROUPS = {"base": [], "season": SEASON_NUMERIC, "holiday": HOLIDAY_NUMERIC, "calendar": CALENDAR_NUMERIC}


def paired_interval(errors, clusters):
    """Resample independent units of aggregation with the same draw for both predictions."""
    _, index = np.unique(clusters, return_inverse=True)
    n = np.bincount(index)
    sums = np.bincount(index, weights=errors)
    rng = np.random.default_rng(20261124)
    draw = rng.integers(0, len(n), size=(1500, len(n)))
    averages = sums[draw].sum(axis=1) / n[draw].sum(axis=1)
    return [float(x) for x in np.quantile(averages, [.025, .975])]


def metric(period, channel, group, target, errors, base, clusters, train_n):
    difference = errors - base
    return {"period": period, "channel": channel, "group": group, "target": target,
            "train_n": train_n, "test_n": len(errors), "clusters": len(np.unique(clusters)),
            "mae": float(np.mean(errors)), "delta_mae": float(np.mean(difference)),
            "interval": paired_interval(difference, clusters) if period == "final" and group != "base" else None}


def normalized_interval(scale, error_diff, clusters, channel):
    denominator = scale["scale"].to_numpy()
    category = scale["MGROUP"].to_numpy()
    draws = []
    for i, name in enumerate(sorted(set(category))):
        keep = (category == name) & np.isfinite(denominator) & (denominator > 0)
        if not keep.any():
            continue
        _, labels = np.unique(clusters[keep], return_inverse=True)
        sizes = np.bincount(labels)
        sums = np.bincount(labels, weights=100 * error_diff[keep] / denominator[keep])
        # The seven online categories share the same selling weeks. Resample them in sync.
        seed = 20261124 + (i if channel == "TV" else 0)
        draw = np.random.default_rng(seed).integers(len(sizes), size=(1500, len(sizes)))
        draws.append(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1))
    return list(np.quantile(np.mean(draws, axis=0), [.025, .975])) if draws else None


def save_json(result, path):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(path)


def run(panel, online_panel, source, sku_output=None):
    rows, support = [], {}
    inventory = {}
    normalized, intervals, sku_rows = [], [], []

    def score(channel, group, target, values, base, clusters, train_n, scale):
        rows.append(metric(period, channel, group, target, values, base, clusters, train_n))
        keys = {"period": period, "channel": channel, "group": group, "target": target}
        normalized.extend({**keys, **r} for r in summarize_scale(scale, values))
        if period == "final" and group != "base":
            intervals.append({**keys, "interval": normalized_interval(scale, values - base, clusters, channel)})
        if sku_output and period == "final" and channel == "TV":
            scored = scale.with_columns(pl.Series("absolute_error", values))
            sku_rows.append(scored.group_by("MGROUP", "GOODS_CODE", "source", "scale").agg(
                test_n=pl.len(), mae=C("absolute_error").mean(),
                nmae_pct=(100 * C("absolute_error") / C("scale")).mean(),
            ).with_columns(group=pl.lit(group), target=pl.lit(target)))

    daily, _ = online.freeze_at_start(online.add_history(online_panel), source)
    daily = add_calendar(daily, "DATE")
    for period, origin, end in PERIODS:
        frame = add_calendar(tv.prepare(panel, origin), "BD_START_DT")
        frame = add_goal_difficulty(add_relative_price(frame, panel), panel)
        training, testing = split(frame, origin, end)
        if period == "final":
            inventory.update(price=price_eda(frame), price_final=price_eda(testing),
                             goal=goal_eda(frame, source), goal_final=goal_eda(testing, source))
        if period == "development":
            inventory["price_development"] = price_eda(training)
            inventory["calendar_train_tv"] = calendar_support(training, "BD_START_DT", "ORD_CQTY")
        base_errors = {}
        tv_scales = {target: make_scale(training, testing, "TV", target) for target in tv.TARGETS}
        for group, fields in TV_GROUPS.items():
            errors = tv.absolute_errors(training, testing, tv.CATEGORIES + tv.OFFER_CATEGORIES + tv.REPEAT_CATEGORIES,
                                        tv.NUMERIC + tv.OFFER_NUMERIC + tv.REPEAT_NUMERIC + fields)
            if group == "base":
                base_errors = errors
            for target, values in errors.items():
                score("TV", group, target, values, base_errors[target], testing["GOODS_CODE"].to_numpy(),
                      training.height, tv_scales[target])

        first, last = origin.date(), end.date()
        online_test = daily.filter(C("return_observed") & (C("DATE") >= first) & (C("DATE") < last))
        fit_origin = online_test["history_asof"].min()
        # Preserve the previously selected Ridge pipeline for each target.
        variants = {target + "_" + group: online.VARIANTS[baseline] + extra
                    for target, baseline in (("units", "traffic"), ("profit", "combined"))
                    for group, extra in ONLINE_GROUPS.items()}
        online_errors = {}
        online_scales = {}

        def collect(channel, variant, testing_rows, errors):
            target, group = variant.split("_", 1)
            values = errors[:, 0 if target == "units" else 1]
            if group == "base":
                online_errors[channel, target] = values
                online_scales[channel, target] = make_scale(online_train, testing_rows, channel, target)
            weeks = testing_rows["DATE"].dt.truncate("1w").to_numpy()
            score(channel, group, target, values, online_errors[channel, target], weeks,
                  online_counts[channel], online_scales[channel, target])

        online_train = daily.filter(C("return_observed") & (C("DATE") < fit_origin - MATURITY))
        if period == "development":
            inventory["calendar_train_online"] = calendar_support(online_train, "DATE", "sample_net_units")
        online_counts = dict(online_train.group_by("CHANNEL").len().rows())
        online.evaluate(daily, period, first, last, variants, fit_origin, collect)
        support[period] = {
            "tv": calendar_support(testing, "BD_START_DT", "ORD_CQTY")["windows"],
            "online": calendar_support(online_test, "DATE", "sample_net_units")["windows"],
            "first": first.isoformat(), "last_tv": testing["BD_START_DT"].max().date().isoformat(),
            "last_online": online_test["DATE"].max().isoformat(), "online_fit": fit_origin.isoformat(),
        }

    inventory["calendar"] = calendar_support(daily.filter(C("return_observed")), "DATE", "sample_net_units")
    # Retrospective comparisons get only the history available at each observation's own month start.
    eligible = tv.eligible_airings(panel).filter(C("return_observed")).with_columns(
        history_cutoff=C("BD_START_DT").dt.truncate("1mo"))
    comparison_tv = add_calendar(add_relative_price(eligible, panel), "BD_START_DT")
    scored = pl.DataFrame(normalized)
    keys = ["period", "channel", "target", "category"]
    baseline = scored.filter(C("group") == "base").select(*keys, C("nmae_pct").alias("base_pct"))
    difference = C("nmae_pct") - C("base_pct")
    scored = scored.join(baseline, on=keys, validate="m:1").with_columns(
        delta_pp=pl.when(difference.abs() < 1e-10).then(0.0).otherwise(difference))
    macro = scored.filter(C("period") == "final").group_by("period", "channel", "target", "group").agg(
        C("delta_pp").mean())
    uncertainty = pl.DataFrame(intervals).join(macro, on=["period", "channel", "target", "group"], validate="1:1")
    if sku_rows:
        breakdown = pl.concat(sku_rows).sort("MGROUP", "GOODS_CODE", "target", "group")
        with NamedTemporaryFile(dir=sku_output.parent, delete=False) as temp:
            breakdown.write_parquet(temp)
        Path(temp.name).replace(sku_output)
    return {"metrics": rows, "normalized": scored.to_dicts(), "normalized_intervals": uncertainty.to_dicts(),
            "support": support, "eda": inventory,
            "contrasts": contrasts(comparison_tv, daily),
            "promo_contrasts": contrasts(comparison_tv, daily, question="promo")}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data/processed/homeshop")
    parser.add_argument("--source", type=Path, default=root / "data/raw/홈쇼핑_AX_Challenge_데이터")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(pl.read_parquet(args.data / "stage2_broadcast_panel.parquet"), build_panel(args.source), args.source,
                 args.output.with_name("stage1_tv_sku_errors.parquet") if args.output else None)
    if args.output:
        save_json(result, args.output)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
