"""Planning-time TV price position within the product's merchandise group."""

from bisect import bisect_left
from datetime import timedelta

import polars as pl

from homeshop_content_tv import eligible_airings


C = pl.col
WINDOW = timedelta(days=90)
PRICE_FEATURES = ["relative_price_ratio_90d"]
RATIO = PRICE_FEATURES[0]
REFERENCE = "peer_price_median_90d"
COUNT = "peer_price_skus_90d"
KEYS = ["history_cutoff", "MGROUP", "GOODS_CODE"]


def _peer_median(sorted_prices, own_price):
    """Take the exact median, skipping one occurrence of the product's prior price."""
    skip = len(sorted_prices) if own_price is None else bisect_left(sorted_prices, own_price)
    n = len(sorted_prices) - int(own_price is not None)
    if not n:
        return None, 0
    left, right = (n - 1) // 2, n // 2
    return (sorted_prices[left + (skip <= left)] + sorted_prices[right + (skip <= right)]) / 2, n


def add_relative_price(prepared, raw_panel):
    """Add a relative list price, using peer SKUs in (cutoff - 90 days, cutoff].

    The forecast preparation supplies the month-start cutoff capped at its origin.
    Both TV channels contribute, with one most recent positive base price per
    other SKU, irrespective of replay frequency. Incomplete windows are unknown.
    """
    active = eligible_airings(raw_panel)
    first_start = active["BD_START_DT"].min()
    quotes = (active.filter(C("BASE_PRICE").is_finite() & (C("BASE_PRICE") > 0)
                            & C("MGROUP").is_not_null() & C("GOODS_CODE").is_not_null())
              .select("BD_END_DT", "BD_PRGM_ID", "MGROUP", "GOODS_CODE", "BASE_PRICE")
              .sort("BD_END_DT", "BD_PRGM_ID"))
    keys = prepared.select(KEYS).unique()
    records = []
    for cutoff in keys["history_cutoff"].drop_nulls().unique().sort():
        if first_start is None or cutoff - WINDOW < first_start:
            continue
        previous = (quotes.filter(C("BD_END_DT").is_between(cutoff - WINDOW, cutoff, closed="right"))
                    .group_by("MGROUP", "GOODS_CODE").agg(C("BASE_PRICE").last()))
        price_by_group = {}
        for category, sku, price in previous.iter_rows():
            price_by_group.setdefault(category, {})[sku] = price
        sorted_by_group = {category: sorted(prices.values()) for category, prices in price_by_group.items()}
        for _, category, sku in keys.filter(C("history_cutoff") == cutoff).iter_rows():
            if category is None or sku is None:
                continue
            own_price = price_by_group.get(category, {}).get(sku)
            median, count = _peer_median(sorted_by_group.get(category, []), own_price)
            records.append((cutoff, category, sku, median, count))
    schema = {key: prepared.schema[key] for key in KEYS}
    refs = pl.DataFrame(records, schema={**schema, REFERENCE: pl.Float64, COUNT: pl.UInt32}, orient="row")
    return (prepared.join(refs, on=KEYS, how="left", validate="m:1", maintain_order="left")
            .with_columns(pl.when(C("BASE_PRICE").is_finite() & (C("BASE_PRICE") > 0) & (C(REFERENCE) > 0))
                          .then(C("BASE_PRICE") / C(REFERENCE)).alias(RATIO)))


def price_eda(enriched):
    """Return coverage and empirical price-position dispersion on the supplied sample."""
    measurements = [
        pl.len().alias("rows"), C(RATIO).count().alias("covered"),
        C(COUNT).min().alias("peer_skus_min"), C(COUNT).median().alias("peer_skus_median"),
        C(COUNT).max().alias("peer_skus_max"), C(REFERENCE).median().alias("reference_median_krw"),
        *[C(RATIO).quantile(q, interpolation="linear").alias(f"ratio_p{int(q * 100)}")
          for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
    ]
    return {
        "overall": enriched.select(*measurements).row(0, named=True),
        "by_category": enriched.group_by("MGROUP").agg(*measurements).sort("MGROUP").to_dicts(),
    }
