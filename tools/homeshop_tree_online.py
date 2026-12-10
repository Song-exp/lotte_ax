"""Same planning rows and information for every EC/ETV tree-family comparison."""

from math import tau

import polars as pl

from homeshop_content_models import ONLINE_TARGETS
from homeshop_content_online import GRAIN
from homeshop_content_online_features import VARIANTS
from homeshop_dose_regression import MATURITY
from homeshop_online_history_candidates import prepare as launch_histories


C = pl.col
TARGETS = dict(zip(("units", "profit"), ONLINE_TARGETS, strict=True))
CATEGORIES = ["CHANNEL", "MGROUP", "weekday", "registered_benefit", "COUPON_DIV_CODE"]
NUMERIC = ["annual_sin", "annual_cos", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "OPRI"]


def fields(enriched=False):
    """Return the registered terms and pre-decision features visible to the estimator."""
    return list(CATEGORIES), NUMERIC + (VARIANTS["combined"] if enriched else [])


def with_seasonality(frame):
    """Build the shared calendar inputs without reordering selling dates or plans."""
    day = C("DATE")
    year_days = pl.when(day.dt.is_leap_year()).then(366).otherwise(365)
    phase = tau * (day.dt.ordinal_day() - 1) / year_days
    return frame.with_columns(phase.sin().alias("annual_sin"), phase.cos().alias("annual_cos"))


def prepare(panel, source):
    """Keep prior forecasts reproducible on the same rows, including incomplete campaigns."""
    frozen = launch_histories(panel, source)
    return with_seasonality(frozen).sort("DATE", "CHANNEL", "MGROUP")


def prepare_fold(prepared, origin, end):
    """Train by the earliest test planning date and preserve the full channel-category-day grain."""
    mature = prepared.filter(C("return_observed"))
    test = mature.filter(C("DATE").is_between(origin.date(), end.date(), closed="left"))
    if test.is_empty():
        raise ValueError("No mature online evaluation days in this window")
    train = mature.filter(C("DATE") < test["history_asof"].min() - MATURITY)
    if train.is_empty() or test.select(GRAIN).n_unique() != test.height:
        raise ValueError("The online fold requires training history and unique evaluation rows")
    train_campaigns = set(train["ELIGIBLE_PROMO_CODE"].drop_nulls())
    if not train_campaigns.isdisjoint(test["ELIGIBLE_PROMO_CODE"].drop_nulls()):
        raise ValueError("A registered campaign occurs in both sides of the online fold")
    return train, test
