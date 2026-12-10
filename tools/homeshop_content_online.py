"""Build EC/ETV category-day offer panels from traffic and sampled order outcomes."""

from datetime import timedelta
from pathlib import Path

import polars as pl


GRAIN = ["DATE", "CHANNEL", "MGROUP"]
STRATUM = ["CHANNEL", "MGROUP", "weekday", "quarter"]
ARMS = {"DC": "coupon", "PT": "points", "GF": "gift"}
OUTCOMES = ["sample_orders", "sample_net_orders", "sample_units", "sample_net_units",
            "sample_profit_krw", "sample_card_discount_orders"]
FOLLOWUP_DAYS = 21
c = pl.col


def build_panel(source):
    """One row per observed traffic cell; zero-fill sampled totals, never sessions or offers."""
    data = Path(source) / "data"
    traffic = pl.read_parquet(data / "online_daily_traffic.parquet").with_columns(c("DATE").cast(pl.Date))
    if traffic.select(pl.struct(GRAIN).n_unique()).item() != len(traffic):
        raise ValueError("Expected unique online date, channel and category keys")
    if set(traffic["CHANNEL"].unique()) != {"EC", "ETV"}:
        raise ValueError("Unexpected channel in online traffic")
    products = pl.read_parquet(data / "products.parquet", columns=["GOODS_CODE", "MGROUP", "CATEGORY_NM"])
    benefits = pl.read_parquet(data / "promotion_benefits.parquet", columns=[
        "PROMO_CODE", "PROMO_TYPE_CODE", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "COUPON_DIV_CODE"])
    gifts = (pl.read_parquet(data / "promotion_gifts.parquet", columns=["PROMO_CODE", "GIFT_CODE", "PUAMT"])
             .join(pl.read_parquet(data / "gifts.parquet", columns=["PROL_GIFT_CODE", "OPRI"]),
                   left_on="GIFT_CODE", right_on="PROL_GIFT_CODE", how="left", validate="m:1"))
    traffic = (traffic.join(products.select("MGROUP", "CATEGORY_NM").unique(), on="MGROUP",
                           how="left", validate="m:1")
               .join(benefits, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
               .join(gifts, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1"))
    if traffic["CATEGORY_NM"].null_count() or traffic.filter(
        c("ELIGIBLE_PROMO_CODE").is_not_null() & c("PROMO_TYPE_CODE").is_null()
    ).height:
        raise ValueError("Missing online category label or registered benefit terms")
    if traffic.filter((c("PROMO_TYPE_CODE") == "GF") & c("OPRI").is_null()).height:
        raise ValueError("Missing gift value for an eligible online campaign")

    orders = (pl.scan_parquet(data / "orders/*.parquet")
              .filter(c("CHANNEL").is_in(["EC", "ETV"]))
              .select("ORD_NO", "GOODS_CODE", c("ORD_DT").dt.date().alias("DATE"), "CHANNEL",
                      "ELIGIBLE_PROMO_CODE", "ORD_STAT_CODE", "ORD_CQTY", "CONTB_PRFT_AMT").collect())
    payments = pl.read_parquet(data / "order_payments/*.parquet", columns=["ORD_NO", "CARD_DC_AMT", "CNCL_DT"])
    refund_cutoff = payments["CNCL_DT"].max()
    orders = (orders.join(products.select("GOODS_CODE", "MGROUP"), on="GOODS_CODE", how="left", validate="m:1")
              .join(payments.select("ORD_NO", "CARD_DC_AMT"), on="ORD_NO", how="left", validate="1:1"))
    if orders.select(pl.any_horizontal(c("MGROUP", "DATE", "CARD_DC_AMT", "ORD_CQTY",
                                         "CONTB_PRFT_AMT", "ORD_STAT_CODE").is_null()).any()).item():
        raise ValueError("Incomplete sampled order inputs")
    if not set(orders["ORD_STAT_CODE"].unique()) <= {"OK", "CN", "RT"}:
        raise ValueError("Unexpected online order status")
    assignment = traffic.select(*GRAIN, c("ELIGIBLE_PROMO_CODE").alias("cell_promo"))
    labeled = orders.join(assignment, on=GRAIN, how="inner", validate="m:1")
    if (len(labeled) != len(orders)
            or not labeled.select(c("ELIGIBLE_PROMO_CODE").eq_missing(c("cell_promo")).all()).item()):
        raise ValueError("Sampled online order and traffic cell eligibility disagree")

    completed = c("ORD_STAT_CODE") == "OK"
    outcomes = labeled.group_by(GRAIN).agg(
        pl.len().alias("sample_orders"), completed.sum().alias("sample_net_orders"),
        c("ORD_CQTY").sum().alias("sample_units"),
        c("ORD_CQTY").filter(completed).sum().alias("sample_net_units"),
        c("CONTB_PRFT_AMT").sum().alias("sample_profit_krw"),
        (c("CARD_DC_AMT") > 0).sum().alias("sample_card_discount_orders"),
    )
    # The last logged refund is the observation boundary used by the broadcast panel.
    # A complete online day ends at 23:59:59 KST (the resolution of order timestamps).
    last_eligible_time = refund_cutoff - timedelta(days=FOLLOWUP_DAYS)
    end_of_day = c("DATE").cast(pl.Datetime) + pl.duration(days=1, seconds=-1)
    return (traffic.join(outcomes, on=GRAIN, how="left", validate="1:1")
            .with_columns(c(OUTCOMES).fill_null(0), refund_cutoff=pl.lit(refund_cutoff),
                          return_observed=end_of_day <= last_eligible_time, weekday=c("DATE").dt.weekday(),
                          quarter=c("DATE").dt.truncate("1q"),
                          registered_benefit=c("PROMO_TYPE_CODE").replace_strict(ARMS).fill_null("none"),
                          DC_SAVU_RATE=pl.when(c("PROMO_TYPE_CODE").is_in(["DC", "PT"])).then(c("DC_SAVU_RATE")))
            .drop("PROMO_TYPE_CODE").sort(GRAIN))


def support(panel):
    """Count maturity-filtered O/X overlap for each channel, category and offer contrast."""
    counts = panel.group_by(STRATUM).agg(
        *[(c("registered_benefit") == arm).sum().alias(arm) for arm in ["none", *ARMS.values()]],
        (c("registered_benefit") != "none").sum().alias("any"),
    )
    channels, categories = [], []
    for arm in ("any", *ARMS.values()):
        overlap = counts.filter((c("none") > 0) & (c(arm) > 0))
        for keys, output in [(["CHANNEL"], channels), (["CHANNEL", "MGROUP"], categories)]:
            grouped = overlap.group_by(keys).agg(
                pl.len().alias("blocks"), c("none").sum().alias("control"),
                c(arm).sum().alias("treated"),
            ).with_columns(contrast=pl.lit(arm)).sort(keys)
            output.extend(grouped.to_dicts())
    return channels, categories


def audit_grain(panel, directory, source):
    offers = panel.select("CHANNEL", "MGROUP", "ELIGIBLE_PROMO_CODE").drop_nulls().unique()
    targets = pl.read_parquet(Path(source) / "data/promotion_targets.parquet",
                              columns=["PROMO_CODE", "TRG_SEL_LEVEL_CODE", "TRG_CODE_VAL"])
    checked = offers.join(targets, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
    valid = (c("TRG_SEL_LEVEL_CODE") == "MG") & (c("TRG_CODE_VAL") == c("MGROUP"))
    if not checked.select(valid.fill_null(False).all()).item():
        raise ValueError("A registered online offer has a target outside its daily product category")
    sampled = (pl.scan_parquet(Path(directory) / "stage2_order_sample.parquet")
               .filter(c("CHANNEL").is_in(["EC", "ETV"])).group_by("CHANNEL")
               .agg(c("GOODS_CODE").n_unique().alias("skus")).collect())
    return (checked.group_by("CHANNEL").agg(c("ELIGIBLE_PROMO_CODE").n_unique().alias("campaigns"))
            .join(sampled, on="CHANNEL", validate="1:1").sort("CHANNEL").to_dicts())


def summarize(panel):
    mature = panel.filter(c("return_observed"))
    channels = (panel.group_by("CHANNEL").agg(
        pl.len().alias("all_cells"), c("return_observed").sum().alias("mature_cells"),
        c("ELIGIBLE_PROMO_CODE").drop_nulls().n_unique().alias("all_campaigns"),
        c("ELIGIBLE_PROMO_CODE").filter(c("return_observed")).drop_nulls().n_unique().alias("mature_campaigns"),
        c("SESSION_CNT").sum().alias("sessions"),
        *[c(k).sum().alias(k) for k in OUTCOMES],
        c("sample_orders").filter(c("return_observed")).sum().alias("mature_sample_orders"),
        (c("sample_orders") == 0).sum().alias("zero_sample_cells"),
        *[(c("return_observed") & (c("registered_benefit") == arm)).sum().alias(arm)
          for arm in ("none", *ARMS.values())],
    ).sort("CHANNEL").to_dicts())
    rates = mature.group_by("CHANNEL", "registered_benefit", "DC_SAVU_RATE").agg(
        pl.len().alias("cells"), c("ELIGIBLE_PROMO_CODE").drop_nulls().n_unique().alias("campaigns"),
    ).sort("CHANNEL", "registered_benefit", "DC_SAVU_RATE").to_dicts()
    contrasts, categories = support(mature)
    return {"channels": channels, "contrasts": contrasts, "categories": categories, "rates": rates,
            "cutoff": panel["refund_cutoff"].max().isoformat(), "last_mature_day": mature["DATE"].max().isoformat(),
            "followup_days": FOLLOWUP_DAYS, "eligibility_mismatches": 0}


def run(source):
    return summarize(build_panel(source))
