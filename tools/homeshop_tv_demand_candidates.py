"""TV demand forecasts using matured schedule and product histories."""

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import homeshop_content_tv_forecast as tv
from homeshop_dose_regression import MATURITY
from homeshop_goal_difficulty import add_history_net_sales


C = pl.col
FORMAT = ["CHANNEL", "EXPT_RUN_MTIME", "registered_benefit"]
SLOT = [*FORMAT, "start_hour"]
CATEGORY_SLOT = [*SLOT, "MGROUP"]
CATEGORIES = tv.CATEGORIES + tv.OFFER_CATEGORIES + tv.REPEAT_CATEGORIES
BASE_NUMERIC = tv.NUMERIC + tv.OFFER_NUMERIC + tv.REPEAT_NUMERIC
NEW_NUMERIC = [
    "historical_slot_units", "historical_unit_estimate", "historical_margin",
    "sku_prior_n", "sku_units_relative_to_slot", "effective_unit_benefit_rate",
]
METHODS = ["naive", "base", "history", "residual", "decomposition"]
LEGACY_PLAN_FIELDS = ["BD_PRGM_ID", "BD_START_DT", "GOODS_CODE", "CHANNEL", "LIVE_YN", "MGROUP", "EXPT_RUN_MTIME",
                      "BASE_PRICE", "registered_benefit", "COUPON_DIV_CODE", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT"]
PLAN_FIELDS = [*LEGACY_PLAN_FIELDS, "SALE_EXPT_CQTY"]


def _mean_units(frame, keys, name, parent=None):
    summary = frame.group_by(keys).agg(pl.len().alias("n"), C("ORD_CQTY").sum().alias("qty"))
    if parent is None:
        return summary.select(*keys, (C("qty") / C("n")).alias(name))
    parent_table, parent_keys, parent_name = parent
    summary = summary.join(parent_table, on=parent_keys, validate="m:1")
    # Eight historical airings pull sparse hours/categories toward the broader format.
    return summary.select(*keys, ((C("qty") + 8 * C(parent_name)) / (C("n") + 8)).alias(name))


def _history_for_batch(cases, known):
    format_mean = _mean_units(known, FORMAT, "format_units")
    slot = _mean_units(known, SLOT, "slot_units", (format_mean, FORMAT, "format_units"))
    category_slot = _mean_units(known, CATEGORY_SLOT, "category_slot_units", (slot, SLOT, "slot_units"))
    # Normalize sales by the historical slots in which each SKU previously appeared.
    # This allows a SKU's LIVE and ONETV history to inform each other without equating those formats.
    sku = (known.join(category_slot, on=CATEGORY_SLOT, validate="m:1").group_by("GOODS_CODE")
           .agg(pl.len().alias("sku_prior_n"), C("ORD_CQTY").sum().alias("qty"),
                C("category_slot_units").sum().alias("expected"))
           .select("GOODS_CODE", "sku_prior_n",
                   (1 + (C("qty") / C("expected") - 1) * C("sku_prior_n") / (C("sku_prior_n") + 4))
                   .alias("sku_units_relative_to_slot")))
    # Revenue-weighted margin from earlier comparable offers. Zero-quantity rows contribute
    # their actual costs to the numerator, without creating a per-order division by zero.
    margin_keys = [*FORMAT, "MGROUP"]
    totals = known.group_by(margin_keys).agg(
        C("CONTB_PRFT_AMT").sum().alias("profit"), C("ORD_AMT").sum().alias("gross")
    )
    margin = totals.select(*margin_keys, pl.when(C("gross") > 0).then(C("profit") / C("gross"))
                           .alias("historical_margin"))
    avg_qty, gross_profit, gross_sale = known.select(
        C("ORD_CQTY").mean(), C("CONTB_PRFT_AMT").sum(), C("ORD_AMT").sum()
    ).row(0)
    # With no matured rows the ratio predictors stay missing for learned models.
    default_margin = gross_profit / gross_sale if gross_sale else None
    return (cases.join(format_mean, on=FORMAT, how="left", validate="m:1")
            .join(slot, on=SLOT, how="left", validate="m:1")
            .join(category_slot, on=CATEGORY_SLOT, how="left", validate="m:1")
            .join(sku, on="GOODS_CODE", how="left", validate="m:1")
            .join(margin, on=margin_keys, how="left", validate="m:1")
            .with_columns(historical_slot_units=pl.coalesce("category_slot_units", "slot_units", "format_units",
                                                           pl.lit(avg_qty, dtype=pl.Float64)),
                          historical_margin=pl.coalesce("historical_margin", pl.lit(default_margin, dtype=pl.Float64)),
                          sku_units_relative_to_slot=C("sku_units_relative_to_slot").fill_null(1),
                          sku_prior_n=C("sku_prior_n").fill_null(0))
            .with_columns(historical_unit_estimate=C("historical_slot_units") * C("sku_units_relative_to_slot"))
            .drop("slot_units", "category_slot_units", "format_units"))


def _planning_inputs(plans, raw_panel):
    """Rebuild the repeat-model features for new schedules with no current results."""
    start = C("BD_START_DT")
    phase = start.dt.month().cast(pl.Float64) * (2 * np.pi / 12)
    plans = plans.with_columns(start_hour=start.dt.hour(), weekday=start.dt.weekday(), month_sin=phase.sin(),
                               month_cos=phase.cos(), coupon_class=C("COUPON_DIV_CODE").fill_null("none"),
                               offer_rate_pct=C("DC_SAVU_RATE").fill_null(0),
                               offer_cap_krw=C("MAX_DC_SAVU_AMT").fill_null(0))
    raw = tv.eligible_airings(raw_panel)
    batches = []
    for cutoff in plans["history_cutoff"].unique():
        aired = raw.filter(C("BD_END_DT") <= cutoff).sort("BD_END_DT", "BD_PRGM_ID")
        previous = aired.group_by(tv.PRODUCT_CHANNEL).agg(
            C("BD_END_DT").last().alias("previous_product_end"),
            C("registered_benefit").last().alias("previous_offer_kind"),
            pl.when(C("registered_benefit").is_in(["coupon", "points"])).then(C("DC_SAVU_RATE"))
            .last().alias("previous_offer_rate_pct"),
        )
        settled = aired.filter(C("return_observed") & (C("BD_END_DT") <= cutoff - MATURITY))
        history = settled.group_by(tv.HISTORY_KEYS).agg(
            pl.len().alias("prior_airings"), C("ORD_CQTY").mean().alias("prior_units"),
            C("CONTB_PRFT_AMT").mean().alias("prior_profit"),
            C("ORD_CQTY").diff().last().alias("recent_units_change"),
        )
        current = plans.filter(C("history_cutoff") == cutoff).select("BD_PRGM_ID", "BD_START_DT", *tv.HISTORY_KEYS)
        batch = (current.join(previous, on=tv.PRODUCT_CHANNEL, how="left", validate="m:1")
                 .join(history, on=tv.HISTORY_KEYS, how="left", validate="m:1")
                 .with_columns(prior_airings=C("prior_airings").fill_null(0),
                               previous_offer_kind=C("previous_offer_kind").fill_null("no_history"),
                               days_since_product_airing=(start - C("previous_product_end")).dt.total_seconds() / 86400))
        batches.append(batch.select("BD_PRGM_ID", "prior_airings", "prior_units", "prior_profit",
                                    *tv.REPEAT_CATEGORIES, *tv.REPEAT_NUMERIC))
    return plans.join(pl.concat(batches), on="BD_PRGM_ID", how="left", validate="1:1", maintain_order="left")


def prepare(prepared, raw_panel, *, as_of=None):
    """Prepare model features from tv.prepare output, or PLAN_FIELDS and an explicit as_of.

    Pass each scenario for the same broadcast separately. Its historical reference is conditioned
    on its proposed registered offer. Pass the original raw history for every scenario.
    """
    fields = PLAN_FIELDS if "SALE_EXPT_CQTY" in prepared.columns else LEGACY_PLAN_FIELDS
    if as_of is not None:
        # Rebuild histories if the caller moves the planning time or changes the underlying offer.
        prepared = prepared.select(fields).with_columns(
            history_cutoff=pl.min_horizontal(C("BD_START_DT").dt.truncate("1mo"), pl.lit(as_of)))
    if "history_cutoff" not in prepared.columns:
        raise ValueError("Supply the planning as_of timestamp or a frozen history_cutoff for each row.")
    if not set(CATEGORIES + BASE_NUMERIC) <= set(prepared.columns):
        if prepared.filter(~C("EXPT_RUN_MTIME").is_in([40, 60]) | ~C("CHANNEL").is_in(["LIVE", "ONETV"])).height:
            raise ValueError("TV planning supports LIVE/ONETV broadcasts of 40 or 60 minutes.")
        prepared = _planning_inputs(prepared.select(*fields, "history_cutoff"), raw_panel)
    if "goal_history_net_sales" not in prepared.columns:
        prepared = add_history_net_sales(prepared, raw_panel)
    history = tv.eligible_airings(raw_panel).filter(C("return_observed"))
    if history["BD_PRGM_ID"].n_unique() != history.height:
        raise ValueError("Historical outcomes require one row per broadcast.")
    keys = ["BD_PRGM_ID", "GOODS_CODE", *CATEGORY_SLOT]
    batches = []
    for cutoff in prepared["history_cutoff"].unique():
        known = history.filter(C("BD_END_DT") <= cutoff - MATURITY)
        current = prepared.filter(C("history_cutoff") == cutoff).select(keys)
        batches.append(_history_for_batch(current, known).drop(*keys[1:]))
    benefit = pl.min_horizontal(C("offer_rate_pct"), 100 * C("offer_cap_krw") / C("BASE_PRICE"))
    return (prepared.join(pl.concat(batches), on="BD_PRGM_ID", how="left", validate="1:1", maintain_order="left")
            .with_columns(effective_unit_benefit_rate=pl.when(C("registered_benefit").is_in(["coupon", "points"]))
                          .then(benefit).otherwise(0.0)))


def _regressor(train_x, y, loss, sample_weight=None):
    model = HistGradientBoostingRegressor(
        loss=loss, learning_rate=0.08, max_iter=75, max_leaf_nodes=15, min_samples_leaf=60,
        l2_regularization=1.0, early_stopping=False, categorical_features=list(range(len(CATEGORIES))),
        random_state=42,
    )
    return model.fit(train_x, y, sample_weight=sample_weight)


def _fit(train_x, test_x, y, loss, sample_weight=None):
    return _regressor(train_x, y, loss, sample_weight).predict(test_x)


def fit_decomposition(train_x, y_units, y_profit, price, prior):
    """Train the shared components for evaluation and portable serving."""
    sold = y_units > 0
    zero_profit = np.where(sold, 0, y_profit)
    return {
        "units": _regressor(train_x, y_units, "poisson"),
        "multiplier": _regressor(train_x, y_units / prior, "poisson", prior),
        "margin": _regressor(train_x[sold], y_profit[sold] / (price[sold] * y_units[sold]),
                             "squared_error", y_units[sold]),
        "zero_profit": _regressor(train_x, zero_profit, "squared_error") if np.any(zero_profit) else None,
    }


def predict(train, test, *, extra_numeric=(), decomposition_only=False):
    """Forecast in test row order; optionally fit only the retained TV decomposition."""
    y_units = train["ORD_CQTY"].to_numpy()
    y_profit = train["CONTB_PRFT_AMT"].to_numpy()
    train_price = train["BASE_PRICE"].to_numpy()
    test_price = test["BASE_PRICE"].to_numpy()
    if np.any(train_price <= 0) or np.any(test_price <= 0):
        raise ValueError("The profit decomposition requires positive list prices.")
    # Only the cold-start rows with no matured history use these training-set estimates.
    default_units = max(np.mean(y_units), 1)
    prior_train = train["historical_unit_estimate"].fill_null(default_units).to_numpy()
    prior_test = test["historical_unit_estimate"].fill_null(default_units).to_numpy()
    prior_train, prior_test = np.maximum(prior_train, 1), np.maximum(prior_test, 1)
    estimates = {}
    with threadpool_limits(limits=1):
        if not decomposition_only:
            default_margin = y_profit.sum() / np.sum(y_units * train_price)
            margin_test = test["historical_margin"].fill_null(default_margin).to_numpy()
            estimates["naive"] = np.column_stack((prior_test, prior_test * test_price * margin_test))
            x_train, x_test = tv.design(train, test, CATEGORIES, BASE_NUMERIC)
            base_units = _fit(x_train, x_test, y_units, "poisson")
            x_train, x_test = tv.design(train, test, CATEGORIES, BASE_NUMERIC + ["goal_history_net_sales"])
            estimates["base"] = np.column_stack((base_units, _fit(x_train, x_test, y_profit, "squared_error")))
        x_train, x_test = tv.design(train, test, CATEGORIES, BASE_NUMERIC + ["goal_history_net_sales"] + NEW_NUMERIC
                                   + list(extra_numeric))
        fitted = fit_decomposition(x_train, y_units, y_profit, train_price, prior_train)
        history_units = fitted["units"].predict(x_test)
        # The prior is a planning-time exposure. Poisson loss for units / prior with prior
        # weights is the count model with log(prior) as offset. The forecast is a mean count.
        unit_multiplier = fitted["multiplier"].predict(x_test)
        corrected_units = prior_test * unit_multiplier
        if not decomposition_only:
            estimates["history"] = np.column_stack((history_units, _fit(x_train, x_test, y_profit, "squared_error")))
            # This divisor is determined by X. Restoring it targets expected signed contribution profit.
            profit_per_expected_gross = _fit(x_train, x_test, y_profit / (train_price * prior_train), "squared_error")
            estimates["residual"] = np.column_stack((corrected_units, test_price * prior_test * profit_per_expected_gross))
        margin = fitted["margin"].predict(x_test)
        # Quantity weighting estimates profit per sold unit, not an unweighted average
        # of broadcast margins. Add the unconditional cost of zero-unit broadcasts.
        zero_unit_component = fitted["zero_profit"].predict(x_test) if fitted["zero_profit"] is not None else 0.0
        # A pooled demand forecast limits sensitivity to a single target transformation.
        blended_units = (history_units + corrected_units) / 2
        expected_profit = blended_units * test_price * margin + zero_unit_component
        estimates["decomposition"] = np.column_stack((blended_units, expected_profit))
    return estimates
