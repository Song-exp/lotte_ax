"""Day-ahead EC/ETV demand forecasts using only prior category-level information."""

from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from homeshop_content_models import FINAL, ONLINE_TARGETS, online_design
from homeshop_content_online import FOLLOWUP_DAYS
from homeshop_dose_regression import DEVELOPMENT


C = pl.col
CONTENT = ["CHANNEL", "MGROUP"]
GROUPS = {
    "traffic": ["sessions_mean_7d", "sessions_same_weekday_4w", "sessions_change_7v28"],
    "demand": ["mature_units_mean_28d", "mature_profit_mean_28d", "mature_units_change_7v28"],
    "offer_history": ["registered_share_28d", "coupon_share_28d", "days_since_registered"],
}
VARIANTS = {"base": [], **GROUPS, "combined": sum(GROUPS.values(), [])}


def add_history(panel):
    """Exposure/registration through yesterday; settled outcomes at least 22 calendar dates earlier."""
    frame = panel.sort(*CONTENT, "DATE")
    gaps = frame.select(C("DATE").diff().over(CONTENT).dt.total_days().drop_nulls())
    if not (gaps["DATE"] == 1).all():
        raise ValueError("Daily windows require complete, unique dates in each EC/ETV category")
    prior_sessions = C("SESSION_CNT").shift(1)
    mature_units = C("sample_net_units").shift(FOLLOWUP_DAYS + 1)
    mature_profit = C("sample_profit_krw").shift(FOLLOWUP_DAYS + 1)
    observed_offer = C("registered_benefit") != "none"
    # Use full windows. The estimator gets an explicit indicator when earlier history is absent.
    frame = frame.with_columns(
        sessions_mean_7d=prior_sessions.rolling_mean(7).over(CONTENT),
        sessions_mean_28d=prior_sessions.rolling_mean(28).over(CONTENT),
        sessions_same_weekday_4w=sum(C("SESSION_CNT").shift(n).over(CONTENT) for n in (7, 14, 21, 28)) / 4,
        mature_units_mean_28d=mature_units.rolling_mean(28).over(CONTENT),
        mature_units_mean_7d=mature_units.rolling_mean(7).over(CONTENT),
        mature_profit_mean_28d=mature_profit.rolling_mean(28).over(CONTENT),
        registered_share_28d=observed_offer.shift(1).rolling_mean(28).over(CONTENT),
        coupon_share_28d=(C("registered_benefit") == "coupon").shift(1).rolling_mean(28).over(CONTENT),
        previous_offer_date=pl.when(observed_offer).then(C("DATE")).shift(1).forward_fill().over(CONTENT),
    )
    return frame.with_columns(
        sessions_change_7v28=pl.when(C("sessions_mean_28d") > 0).then(C("sessions_mean_7d") / C("sessions_mean_28d") - 1),
        mature_units_change_7v28=C("mature_units_mean_7d") - C("mature_units_mean_28d"),
        days_since_registered=(C("DATE") - C("previous_offer_date")).dt.total_days(),
    ).drop("sessions_mean_28d", "mature_units_mean_7d", "previous_offer_date").sort("DATE", *CONTENT)


def ridge_predictions(train, test, variants):
    """Predict each specified prior-history variant in test row order."""
    enc = DictVectorizer()
    x_train = enc.fit_transform(online_design(train, True))
    x_test = enc.transform(online_design(test, True))
    y_train = train.select(ONLINE_TARGETS).to_numpy()
    for group, columns in variants.items():
        train_matrix, test_matrix = x_train, x_test
        if columns:
            train_block, test_block = train.select(columns).to_numpy(), test.select(columns).to_numpy()
            fit_rows = (train["CHANNEL"] == "ETV").to_numpy() if group == "tv_history" else np.ones(len(train), dtype=bool)
            imputer = SimpleImputer(strategy="median", add_indicator=True)
            scale = StandardScaler()
            scale.fit(imputer.fit_transform(train_block[fit_rows]))
            train_add = scale.transform(imputer.transform(train_block))
            test_add = scale.transform(imputer.transform(test_block))
            if group == "tv_history":
                train_add[~fit_rows] = 0
                test_add[(test["CHANNEL"] != "ETV").to_numpy()] = 0
            train_matrix = sparse.hstack([x_train, train_add], format="csr")
            test_matrix = sparse.hstack([x_test, test_add], format="csr")
        model = Ridge(alpha=5, solver="lsqr", tol=1e-7).fit(train_matrix, y_train)
        pred = model.predict(test_matrix)
        pred[:, 0] = np.maximum(0, pred[:, 0])
        yield group, pred


def evaluate(history, period, origin, end, variants, fit_origin=None, collect_errors=None):
    complete = history.filter(C("return_observed"))
    train = complete.filter(C("DATE") < (fit_origin or origin) - timedelta(days=FOLLOWUP_DAYS))
    test = complete.filter((C("DATE") >= origin) & (C("DATE") < end))
    if not set(train["ELIGIBLE_PROMO_CODE"].drop_nulls()).isdisjoint(test["ELIGIBLE_PROMO_CODE"].drop_nulls()):
        raise ValueError("A campaign appears on both sides of the train/evaluation split")
    y_test = test.select(ONLINE_TARGETS).to_numpy()
    rows = []
    for group, pred in ridge_predictions(train, test, variants):
        for channel in sorted(test["CHANNEL"].unique()):
            if group == "tv_history" and channel != "ETV":
                continue
            mask = (test["CHANNEL"] == channel).to_numpy()
            errors = np.abs(pred[mask] - y_test[mask])
            if collect_errors is not None:
                collect_errors(channel, group, test.filter(pl.Series(mask)), errors)
            units, profit = errors.mean(axis=0)
            rows.append({"period": period, "channel": channel, "group": group,
                         "train_n": int((train["CHANNEL"] == channel).sum()), "test_n": int(mask.sum()),
                         "units_mae": float(units), "profit_mae": float(profit)})
    return rows


def select_on_development(development, final):
    selection = []
    for channel in sorted({r["channel"] for r in development}):
        candidates = [r for r in development if r["channel"] == channel]
        for target, metric in [("units", "units_mae"), ("profit", "profit_mae")]:
            winner = min(candidates, key=lambda r: r[metric])
            performance = next(r for r in final if r["channel"] == channel and r["group"] == winner["group"])
            final_base = next(r for r in final if r["channel"] == channel and r["group"] == "base")
            selection.append({"channel": channel, "target": target, "group": winner["group"],
                              "development_mae": winner[metric], "final_mae": performance[metric],
                              "final_baseline_mae": final_base[metric]})
    return selection


def windows(history):
    return [("development", DEVELOPMENT.date(), FINAL - timedelta(days=FOLLOWUP_DAYS)),
            ("final", FINAL, history["DATE"].max() + timedelta(days=1))]


def run(panel, extra_groups=None):
    """Benchmark fixed Ridge models on two chronological windows, updating prior data before each selling day."""
    history = add_history(panel)
    variants = {**VARIANTS, **(extra_groups or {})}
    development, final = [evaluate(history, period, origin, end, variants) for period, origin, end in windows(history)]
    return {"metrics": development + final, "selection": select_on_development(development, final),
            "fields": {**GROUPS, **(extra_groups or {})}}


def freeze_at_start(history, source):
    """Replace the nine history predictors with their values at the actual registered campaign start."""
    registered = history.filter(C("ELIGIBLE_PROMO_CODE").is_not_null())
    observed = registered.group_by("ELIGIBLE_PROMO_CODE", *CONTENT).agg(
        C("DATE").min().alias("first_observed"), C("DATE").max().alias("last_observed"), pl.len().alias("observed_days"))
    offers = pl.read_parquet(Path(source) / "data/promotions.parquet",
                             columns=["PROMO_CODE", "CHANNEL", "PROMO_START_DT", "PROMO_END_DT"])
    offers = offers.filter(C("CHANNEL").is_in(["EC", "ETV"])).rename({"PROMO_CODE": "ELIGIBLE_PROMO_CODE"})
    calendars = observed.join(offers, on=["ELIGIBLE_PROMO_CODE", "CHANNEL"], validate="1:1")
    if calendars.height != observed.height:
        raise ValueError("Online campaign without a registered start and end")
    calendars = calendars.with_columns(
        actual_start=C("PROMO_START_DT").dt.date(),
        actual_end=(C("PROMO_END_DT") - pl.duration(seconds=1)).dt.date(),
        scheduled_days=(C("PROMO_END_DT") - C("PROMO_START_DT")).dt.total_days(),
    )
    first = history["DATE"].min()
    last = history["DATE"].max()
    valid = ((C("PROMO_START_DT") == C("PROMO_START_DT").dt.truncate("1d"))
             & (C("PROMO_END_DT") == C("PROMO_END_DT").dt.truncate("1d"))
             & (C("first_observed") == pl.max_horizontal("actual_start", pl.lit(first)))
             & (C("last_observed") == pl.min_horizontal("actual_end", pl.lit(last)))
             & (C("observed_days") == (C("last_observed") - C("first_observed")).dt.total_days() + 1))
    if not calendars.select(valid.fill_null(False).all()).item():
        raise ValueError("Unexpected difference between registered online dates and observed category-days")
    fields = VARIANTS["combined"]
    asof = history.drop(fields).join(calendars.select("ELIGIBLE_PROMO_CODE", *CONTENT, "actual_start"),
                                    on=["ELIGIBLE_PROMO_CODE", *CONTENT], how="left", validate="m:1")
    asof = asof.with_columns(history_asof=pl.coalesce("actual_start", "DATE")).drop("actual_start")
    snapshots = history.select(*CONTENT, C("DATE").alias("history_asof"), *fields)
    frozen = asof.join(snapshots, on=[*CONTENT, "history_asof"], how="left", validate="m:1").sort("DATE", *CONTENT)
    coverage = calendars.group_by("CHANNEL").agg(
        pl.len().alias("campaigns"), (C("actual_start") < first).sum().alias("left_censored"),
        C("scheduled_days").mean().alias("mean_days"), C("scheduled_days").min().alias("min_days"),
        C("scheduled_days").max().alias("max_days"), (C("scheduled_days") > 1).sum().alias("multi_day_campaigns"),
        C("observed_days").mean().alias("mean_observed_days"),
    ).sort("CHANNEL").to_dicts()
    return frozen, coverage


def run_at_campaign_start(panel, source):
    """Compare history frozen at campaign launch with daily updates on identical train and test rows."""
    daily = add_history(panel)
    frozen, coverage = freeze_at_start(daily, source)
    fixed_metrics, daily_metrics, boundaries = {}, {}, []
    for period, origin, end in windows(daily):
        testing = frozen.filter(C("return_observed") & (C("DATE") >= origin) & (C("DATE") < end))
        # Some events start before the first reporting day. Their forecast must also use a model fitted by then.
        fit_origin = testing["history_asof"].min()
        fixed_metrics[period] = evaluate(frozen, period, origin, end, VARIANTS, fit_origin)
        daily_metrics[period] = evaluate(daily, period, origin, end, VARIANTS, fit_origin)
        boundaries.append({"period": period, "origin": origin.isoformat(), "fit_origin": fit_origin.isoformat(),
                           "last_target": testing["DATE"].max().isoformat()})
    fixed_dev, fixed_final = fixed_metrics["development"], fixed_metrics["final"]
    daily_dev, daily_final = daily_metrics["development"], daily_metrics["final"]
    return {"metrics": fixed_dev + fixed_final, "selection": select_on_development(fixed_dev, fixed_final),
            "daily_metrics": daily_dev + daily_final, "daily_selection": select_on_development(daily_dev, daily_final),
            "coverage": coverage, "boundaries": boundaries, "fields": GROUPS}
