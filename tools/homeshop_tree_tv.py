"""TV input sets for the Stage 1 controlled comparison of tree estimators.

The two direct regression targets remain in their original units: total units
ordered per broadcast and signed contribution profit in won per broadcast.
"""

import polars as pl

import homeshop_content_tv_forecast as tv
import homeshop_tv_demand_candidates as demand
from homeshop_dose_regression import split


TARGETS = {"units": "ORD_CQTY", "profit": "CONTB_PRFT_AMT"}
BASE_CATEGORICAL = [*tv.CATEGORIES, *tv.OFFER_CATEGORIES]
BASE_NUMERIC = ["BASE_PRICE", "month_sin", "month_cos", *tv.OFFER_NUMERIC]
ADDED_CATEGORICAL = [*tv.REPEAT_CATEGORIES]
ADDED_NUMERIC = [
    "prior_airings", "prior_units", "prior_profit", *tv.REPEAT_NUMERIC,
    "goal_history_net_sales", *demand.NEW_NUMERIC,
]


def fields(enriched=False):
    """Raw planning and registered offer features, optionally with the adopted EDA features."""
    if enriched:
        return BASE_CATEGORICAL + ADDED_CATEGORICAL, BASE_NUMERIC + ADDED_NUMERIC
    return list(BASE_CATEGORICAL), list(BASE_NUMERIC)


def prepare_fold(panel, origin, end, *, include_planned_units=False):
    """Return chronological, row-aligned training and evaluation broadcasts.

    The forecast origin freezes all test histories. A training broadcast's
    history is available as of its own month start; sales/returns mature after
    21 days. SKU and broadcast IDs are retained for scoring, not as predictors.
    """
    available = panel.filter(pl.col("BD_START_DT") <= end)
    prepared = demand.prepare(tv.prepare(available, origin), available)
    categories, numeric = fields(enriched=True)
    identifiers = ["BD_PRGM_ID", "GOODS_CODE", "BD_START_DT", "BD_END_DT", "history_cutoff",
                   "return_observed", "CATEGORY_NM"]
    # The historical tree study and original feature ablation use the smaller schema.
    if include_planned_units:
        numeric = [*numeric, "SALE_EXPT_CQTY"]
    return split(prepared.select(*identifiers, *categories, *numeric, *TARGETS.values()), origin, end)
