"""Count within-issuer comparisons supported by realized discounts in the TV payment sample."""

import json
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "data/processed/homeshop"
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
SLOT = ["GOODS_CODE", "CHANNEL", "start_hour", "EXPT_RUN_MTIME", "LIVE_YN"]
OFFER = ["registered_benefit", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "COUPON_DIV_CODE", "gift_terms"]
C = pl.col


def compare_rates(airings, keys):
    counts = airings.group_by(keys).agg(
        (C("rate") == 7).sum().alias("n7"), (C("rate") == 10).sum().alias("n10"),
        (C("positive_sample_orders") == 1).sum().alias("one_discounted_order"),
    ).filter((C("n7") > 0) & (C("n10") > 0))
    return {
        "shared_cells": len(counts), "skus": counts["GOODS_CODE"].n_unique(),
        "airings_7": counts["n7"].sum(), "airings_10": counts["n10"].sum(),
        "one_to_one_cells": counts.filter((C("n7") == 1) & (C("n10") == 1)).height,
        "airings_with_one_positive_order": counts["one_discounted_order"].sum(),
    }


def run(directory=PANELS, source=SOURCE):
    panel = pl.read_parquet(directory / "stage2_broadcast_panel.parquet").filter(
        C("EXPT_RUN_MTIME").is_in([40, 60]) & C("return_observed")
    )
    payments = (
        pl.read_parquet(directory / "stage2_order_sample.parquet")
        .join(panel.select("BD_PRGM_ID", "CHANNEL"), on=["BD_PRGM_ID", "CHANNEL"], validate="m:1")
        .filter((C("SETL_DIV_CODE") == "CD") & (C("SETL_STAT_CODE") == "OK"))
    )
    discounted = payments.filter(C("CARD_DC_AMT") > 0)
    if set(discounted["CARD_DC_RATE"]) != {7, 10} or discounted["CARD_BANK_CODE"].null_count():
        raise ValueError("Observed discounted issuer or rate differs from expected 7% and 10% data")
    issuer_rates = discounted.group_by("CARD_BANK_CODE", "CARD_BANK_NM", "CARD_DC_RATE").len()
    mixed_issuer = discounted.group_by("BD_PRGM_ID", "CARD_BANK_CODE").agg(
        C("CARD_DC_RATE").n_unique().alias("rates")
    ).filter(C("rates") > 1)
    classification = discounted.group_by("BD_PRGM_ID").agg(
        C("CARD_BANK_CODE").n_unique().alias("issuers"),
        C("CARD_DC_RATE").n_unique().alias("rates"),
        C("CARD_BANK_CODE").first().alias("issuer"), C("CARD_DC_RATE").first().alias("rate"),
        pl.len().alias("positive_sample_orders"),
    )
    # A zero-discount payment carries no evidence on the offered rate. Multiple
    # positive issuers or rates leave the broadcast ambiguous and are excluded.
    single = classification.filter((C("issuers") == 1) & (C("rates") == 1))
    # Include the actual gift terms rather than requiring the campaign ID itself
    # to repeat. Campaign IDs distinguish otherwise identical offers.
    terms = pl.read_parquet(source / "data/promotion_gifts.parquet").group_by("PROMO_CODE").agg(
        pl.concat_str("GIFT_CODE", "PUAMT", "GIFT_PRVS_ESSN_YN", separator="/")
        .sort().str.join("|").alias("gift_terms")
    )
    airings = (
        single.join(panel, on="BD_PRGM_ID", validate="1:1")
        .join(terms, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
        .with_columns(quarter=C("BD_START_DT").dt.truncate("1q"))
    )
    designs = {
        "same_issuer_product_channel": ["issuer", "GOODS_CODE", "CHANNEL"],
        "same_issuer_slot": ["issuer", *SLOT],
        "same_issuer_slot_quarter": ["issuer", *SLOT, "quarter"],
        "same_issuer_slot_quarter_registered_type": ["issuer", *SLOT, "quarter", "registered_benefit"],
        "same_issuer_slot_quarter_offer_terms": ["issuer", *SLOT, "quarter", *OFFER],
    }
    strict = designs["same_issuer_slot_quarter_offer_terms"]
    return {
        "mature_long_airings": len(panel), "completed_card_payments": len(payments),
        "airings_with_completed_card_payment": payments["BD_PRGM_ID"].n_unique(),
        "discounted_payments": len(discounted), "airings_with_discounted_payment": len(classification),
        "single_issuer_single_positive_rate_airings": len(single),
        "single_airings_with_one_positive_order": single.filter(C("positive_sample_orders") == 1).height,
        "multiple_issuer_airings": classification.filter(C("issuers") > 1).height,
        "multiple_positive_rate_airings": classification.filter(C("rates") > 1).height,
        "airings_with_same_issuer_both_positive_rates": mixed_issuer["BD_PRGM_ID"].n_unique(),
        "observed_issuer_rate_payments": issuer_rates.sort("CARD_BANK_CODE", "CARD_DC_RATE").to_dicts(),
        "single_airings_by_rate": single.group_by("rate").len().sort("rate").to_dicts(),
        "overlap": {label: compare_rates(airings, keys) for label, keys in designs.items()},
        "strict_with_at_least_two_positive_sample_orders_per_airing": compare_rates(
            airings.filter(C("positive_sample_orders") >= 2), strict
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
