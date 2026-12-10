"""Audit the 40- and 60-minute TV broadcasts used by the content models."""

from pathlib import Path

import polars as pl

from homeshop_control_definition import classify_controls
from homeshop_control_overlap import SLOT_QUARTER


C = pl.col
ARMS = ("none", "coupon", "points", "gift")
ACTIVE_MINUTES = (40, 60)
# The two registered-offer arms in each contrast permit realized card discounts.
CONTRASTS = {
    "registered": ("none", "registered_offer"),
    "strict": ("strict_none", "strict_offer"),
    "coupon": ("none", "coupon"),
    "points": ("none", "points"),
    "gift": ("none", "gift"),
    "card_only": ("strict_none", "unregistered_card"),
}


def eligible_airings(panel):
    """Select the same TV durations before constructing outcomes, history and contrasts."""
    return panel.filter(C("EXPT_RUN_MTIME").is_in(ACTIVE_MINUTES))


def with_net_units(panel):
    """Recover final retained units for this fixed-price, one-product broadcast dataset."""
    price = C("BASE_PRICE")
    net_value_before_coupon = C("NET_SALE_AMT") + C("DRT_SPAMT_COUPON_AMT")
    if not panel.select((price > 0).fill_null(False).all()).item():
        raise ValueError("Positive broadcast unit prices are required to derive retained units.")
    recovered = panel.with_columns(net_units_derived=net_value_before_coupon // price)
    removed = C("CANCELLED_COUNT") + C("RETURNED_COUNT")
    qty, net = C("ORD_CQTY"), C("net_units_derived")
    valid = (
        (C("ORD_AMT") == qty * price) & (net_value_before_coupon % price == 0)
        & (net >= C("orders_net")) & (net <= qty - removed)
        & ((removed > 0) | (net == qty))
        & ((C("orders_net") > 0) | (net == 0))
    )
    if not recovered.select(valid.fill_null(False).all()).item():
        raise ValueError("The fixed-price monetary identity or retained-unit bounds failed.")
    return recovered


def check_sample_units(directory, panel):
    sample = (pl.scan_parquet(Path(directory) / "stage2_order_sample.parquet")
              .filter(C("CHANNEL").is_in(["LIVE", "ONETV"]))
              .select("BD_PRGM_ID", "ORD_NO", "SALE_UNPR", "ORD_CQTY", "NET_SALE_AMT",
                      "DRT_SPAMT_COUPON_AMT", "ORD_STAT_CODE")
              .collect()
              .join(panel.select("BD_PRGM_ID", "EXPT_RUN_MTIME", "BASE_PRICE"),
                    on="BD_PRGM_ID", how="left", validate="m:1"))
    if sample["EXPT_RUN_MTIME"].null_count():
        raise ValueError("A sampled TV order has no matching broadcast or planned duration.")
    sample = eligible_airings(sample)
    status = C("ORD_STAT_CODE")
    before_coupon = C("NET_SALE_AMT") + C("DRT_SPAMT_COUPON_AMT")
    agrees = (status.is_in(["OK", "RT", "CN"]) & (C("BASE_PRICE") == C("SALE_UNPR"))
              & (before_coupon == C("BASE_PRICE") * C("ORD_CQTY") * (status == "OK")))
    if sample["ORD_NO"].n_unique() != sample.height or not sample.select(agrees.fill_null(False).all()).item():
        raise ValueError("The derived unit identity failed against directly observed sample order quantities.")
    return {"sample_orders": sample.height,
            "by_status": dict(sample.group_by("ORD_STAT_CODE").len().rows()),
            "basis": "Constant listed unit price and completed-order instant coupon restoration; recheck when prices, refunds or basket structure change."}


def describe(frame):
    mature = frame.filter(C("return_observed"))
    counts = mature.select(
        C("GOODS_CODE").n_unique().alias("mature_skus"),
        (C("registered_benefit") != "none").sum().alias("registered_offer"),
        *[(C("registered_benefit") == arm).sum().alias(f"registered_{arm}") for arm in ARMS],
        C("is_control").sum().alias("strict_none"),
        (~C("is_control")).sum().alias("strict_offer"),
        C("ORD_CQTY").sum().alias("gross_units"),
        C("net_units_derived").sum(),
        C("ORDER_COUNT").sum().alias("gross_orders"),
        C("orders_net").sum().alias("net_orders"),
    ).row(0, named=True)
    cells = mature.group_by(SLOT_QUARTER).agg(
        *[(C("registered_benefit") == arm).sum().alias(arm) for arm in ARMS],
        C("is_control").sum().alias("strict_none"),
        (~C("is_control")).sum().alias("strict_offer"),
    ).with_columns(
        registered_offer=C("coupon") + C("points") + C("gift"),
        unregistered_card=C("none") - C("strict_none"),
    )
    matched = {}
    for name, (control, offer) in CONTRASTS.items():
        common = cells.filter((C(control) > 0) & (C(offer) > 0))
        matched.update({
            f"{name}_matched_none": int(common[control].sum()),
            f"{name}_matched_offer": int(common[offer].sum()),
            f"{name}_matched_cells": common.height,
            f"{name}_matched_skus": common["GOODS_CODE"].n_unique(),
        })
    return {
        "all": frame.height, "all_skus": frame["GOODS_CODE"].n_unique(),
        "mature": mature.height, **counts, **matched,
    }


def grouped_descriptions(panel, keys):
    return [
        {**dict(zip(keys, key, strict=True)), **describe(group)}
        for key, group in sorted(panel.partition_by(keys, as_dict=True).items())
    ]


def run(directory, source):
    """Return JSON-ready counts. Arm, matched and outcome totals use mature broadcasts."""
    panel = pl.read_parquet(Path(directory) / "stage2_broadcast_panel.parquet")
    source_ids = pl.read_parquet(Path(source) / "data/broadcast_results.parquet",
                                 columns=["BD_PRGM_ID", "ORD_CQTY", "ORDER_COUNT"])
    audited = panel.select(source_ids.columns).sort("BD_PRGM_ID")
    if not (audited.equals(source_ids.sort("BD_PRGM_ID"))
            and panel["BD_PRGM_ID"].n_unique() == panel.height):
        raise ValueError("Broadcast key, gross unit count or order count differs from raw results.")
    valid = (C("CHANNEL").is_in(["LIVE", "ONETV"]) & C("return_observed").is_not_null()
             & (C("ORD_CQTY") >= C("ORDER_COUNT"))
             & (C("orders_net") == C("ORDER_COUNT") - C("CANCELLED_COUNT") - C("RETURNED_COUNT")))
    if not panel.select(valid.fill_null(False).all()).item():
        raise ValueError("Unexpected channel, unit count or order outcome in full TV panel.")
    unit_audit = check_sample_units(directory, panel)
    panel = with_net_units(classify_controls(eligible_airings(panel))).with_columns(quarter=C("BD_START_DT").dt.truncate("1q"))
    format_keys = ["CHANNEL", "EXPT_RUN_MTIME", "LIVE_YN"]
    category_keys = ["MGROUP", "CATEGORY_NM"]
    return {
        "grain": "BD_PRGM_ID",
        "match_keys": SLOT_QUARTER,
        "count_scope": "40- and 60-minute broadcasts; arm, match and outcome totals require return_observed",
        "outcomes": {"gross_units": "ORD_CQTY", "gross_orders": "ORDER_COUNT", "net_orders": "orders_net",
                     "net_units": None, "net_units_derived": "(NET_SALE_AMT + DRT_SPAMT_COUPON_AMT) / BASE_PRICE",
                     "profit": "CONTB_PRFT_AMT"},
        "net_units_audit": unit_audit,
        "contrast_definitions": CONTRASTS,
        "summary": describe(panel),
        "formats": grouped_descriptions(panel, format_keys),
        "durations": grouped_descriptions(panel, ["EXPT_RUN_MTIME"]),
        "categories": grouped_descriptions(panel, category_keys),
        "format_categories": grouped_descriptions(panel, format_keys + category_keys),
    }
