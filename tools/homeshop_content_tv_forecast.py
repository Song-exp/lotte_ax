"""Compare TV demand and profit forecasts with and without the registered offer."""

from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from homeshop_content_tv import eligible_airings
from homeshop_dose_regression import DEVELOPMENT, END, FINAL, MATURITY, split


C = pl.col
HISTORY_KEYS = ["GOODS_CODE", "CHANNEL", "EXPT_RUN_MTIME"]
PRODUCT_CHANNEL = ["GOODS_CODE", "CHANNEL"]
SLOT_KEYS = ["CHANNEL", "MGROUP", "start_hour", "EXPT_RUN_MTIME"]
CATEGORIES = ["CHANNEL", "MGROUP", "LIVE_YN", "weekday", "start_hour", "EXPT_RUN_MTIME"]
NUMERIC = ["BASE_PRICE", "month_sin", "month_cos", "prior_airings", "prior_units", "prior_profit"]
OFFER_CATEGORIES = ["registered_benefit", "coupon_class"]
OFFER_NUMERIC = ["offer_rate_pct", "offer_cap_krw"]
TARGETS = {"units": ("ORD_CQTY", "poisson"), "profit": ("CONTB_PRFT_AMT", "squared_error")}
REPEAT_CATEGORIES = ["previous_offer_kind"]
REPEAT_NUMERIC = ["days_since_product_airing", "previous_offer_rate_pct", "recent_units_change"]
SLOT_NUMERIC = ["slot_airings_90d", "slot_avg_views_90d", "slot_units_per_1000_views_90d",
                "slot_return_share_90d"]


def prepare(panel, origin=FINAL):
    panel = eligible_airings(panel)
    start = C("BD_START_DT")
    phase = start.dt.month().cast(pl.Float64) * (2 * np.pi / 12)
    observation_start = panel["BD_START_DT"].min()
    cases = panel.filter(C("return_observed")).with_columns(
        month_sin=phase.sin(), month_cos=phase.cos(), weekday=start.dt.weekday(),
        history_cutoff=pl.min_horizontal(start.dt.truncate("1mo"), pl.lit(origin)),
        coupon_class=C("COUPON_DIV_CODE").fill_null("none"),
        offer_rate_pct=C("DC_SAVU_RATE").fill_null(0),
        offer_cap_krw=C("MAX_DC_SAVU_AMT").fill_null(0),
    )
    batches = []
    for cutoff in cases["history_cutoff"].unique().sort():
        known = panel.filter(C("BD_END_DT") <= cutoff).sort("BD_END_DT", "BD_PRGM_ID")
        previous = known.group_by(PRODUCT_CHANNEL).agg(
            C("BD_END_DT").last().alias("previous_product_end"),
            C("registered_benefit").last().alias("previous_offer_kind"),
            pl.when(C("registered_benefit").is_in(["coupon", "points"])).then(C("DC_SAVU_RATE"))
            .last().alias("previous_offer_rate_pct"),
        )
        mature_end = cutoff - MATURITY
        history = known.filter(C("return_observed") & (C("BD_END_DT") <= mature_end))
        past = history.group_by(HISTORY_KEYS).agg(
            pl.len().alias("prior_airings"), C("ORD_CQTY").mean().alias("prior_units"),
            C("CONTB_PRFT_AMT").mean().alias("prior_profit"),
            C("ORD_CQTY").diff().last().alias("recent_units_change"),
        )
        window_start = mature_end - timedelta(days=90)
        slot = history.filter(C("BD_END_DT") > window_start).group_by(SLOT_KEYS).agg(
            pl.len().alias("slot_airings_90d"), C("VIEWER_CNT").mean().alias("slot_avg_views_90d"),
            pl.when(C("VIEWER_CNT").sum() > 0).then(
                1000 * C("ORD_CQTY").sum() / C("VIEWER_CNT").sum()).alias("slot_units_per_1000_views_90d"),
            pl.when(C("ORDER_COUNT").sum() > C("CANCELLED_COUNT").sum()).then(
                C("RETURNED_COUNT").sum() / (C("ORDER_COUNT").sum() - C("CANCELLED_COUNT").sum())
            ).alias("slot_return_share_90d"),
        )
        batch = (cases.filter(C("history_cutoff") == cutoff)
                 .join(past, on=HISTORY_KEYS, how="left", validate="m:1")
                 .join(previous, on=PRODUCT_CHANNEL, how="left", validate="m:1")
                 .join(slot, on=SLOT_KEYS, how="left", validate="m:1")
                 .with_columns(C("prior_airings", "slot_airings_90d").fill_null(0),
                               C("previous_offer_kind").fill_null("no_history"),
                               (start - C("previous_product_end")).dt.total_seconds()
                               .truediv(86400).alias("days_since_product_airing")))
        if window_start < observation_start:
            batch = batch.with_columns(pl.lit(None, dtype=batch.schema[key]).alias(key) for key in SLOT_NUMERIC)
        batches.append(batch)
    return pl.concat(batches).sort("BD_START_DT", "BD_PRGM_ID")


def design(train, test, categories, numeric):
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    categorical = [C(k).cast(pl.String) for k in categories]
    train_cat = encoder.fit_transform(train.select(categorical).to_numpy())
    test_cat = encoder.transform(test.select(categorical).to_numpy())
    return (np.column_stack((train_cat, train.select(numeric).to_numpy())),
            np.column_stack((test_cat, test.select(numeric).to_numpy())))


def absolute_errors(train, test, categories, numeric):
    x_train, x_test = design(train, test, categories, numeric)
    errors = {}
    with threadpool_limits(limits=1):
        for outcome, (field, loss) in TARGETS.items():
            model = HistGradientBoostingRegressor(
                loss=loss, learning_rate=0.08, max_iter=75, max_leaf_nodes=15,
                min_samples_leaf=60, l2_regularization=1.0, early_stopping=False,
                categorical_features=list(range(len(categories))), random_state=42,
            )
            model.fit(x_train, train[field].to_numpy())
            errors[outcome] = np.abs(model.predict(x_test) - test[field].to_numpy())
    return errors


def evaluate(panel, origin, end):
    train, test = split(prepare(panel, origin), origin, end)
    errors = test.select("EXPT_RUN_MTIME")
    variants = {"x": (CATEGORIES, NUMERIC)}
    for label, extra_cats, extra_numeric in [
        ("xt", [], []), ("repeat", REPEAT_CATEGORIES, REPEAT_NUMERIC), ("slot", [], SLOT_NUMERIC),
        ("combined", REPEAT_CATEGORIES, REPEAT_NUMERIC + SLOT_NUMERIC),
    ]:
        variants[label] = (CATEGORIES + OFFER_CATEGORIES + extra_cats, NUMERIC + OFFER_NUMERIC + extra_numeric)
    for label, (categories, numeric) in variants.items():
        for outcome, mae in absolute_errors(train, test, categories, numeric).items():
            errors = errors.with_columns(pl.Series(f"{label}_{outcome}_mae", mae))
    mae_columns = [pl.exclude("EXPT_RUN_MTIME").mean()]
    overall = errors.select(pl.len().alias("test_n"), *mae_columns).row(0, named=True)
    rows = (errors.group_by("EXPT_RUN_MTIME").agg(pl.len().alias("test_n"), *mae_columns)
            .join(train.group_by("EXPT_RUN_MTIME").len(name="train_n"), on="EXPT_RUN_MTIME", validate="1:1")
            .sort("EXPT_RUN_MTIME").to_dicts())
    return {
        "origin": origin.date().isoformat(), "maturity_days": MATURITY.days,
        "last_train_end": train["BD_END_DT"].max().isoformat(),
        "first_test_start": test["BD_START_DT"].min().isoformat(), "last_test_end": test["BD_END_DT"].max().isoformat(),
        "overall": {**overall, "train_n": train.height}, "durations": rows,
    }


def run(directory):
    panel = pl.read_parquet(Path(directory) / "stage2_broadcast_panel.parquet")
    if panel["BD_PRGM_ID"].n_unique() != panel.height:
        raise ValueError("TV forecasts require one row per broadcast.")
    development = evaluate(panel, DEVELOPMENT, FINAL - MATURITY)
    final = evaluate(panel, FINAL, END)
    return {
        **final, "development": development, "x": CATEGORIES + NUMERIC, "t": OFFER_CATEGORIES + OFFER_NUMERIC,
        "history_keys": HISTORY_KEYS, "targets": {k: v[0] for k, v in TARGETS.items()},
        "candidate_groups": {"repeat": REPEAT_CATEGORIES + REPEAT_NUMERIC, "slot": SLOT_NUMERIC},
    }
