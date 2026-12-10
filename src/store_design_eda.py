"""Descriptive promotion and same-SKU store diagnostics for notebook 05."""

from datetime import date, timedelta

import polars as pl

from src.causal_eda import CUTOFF, MAIN_ARMS, START


RECEIPT_ARMS = ["gift_1p1", "gift_2p1", "disc_uncond"]


def registered_inventory(promos, blocks):
    """Count registration rows and same-SKU continuous events separately."""
    records = promos.filter(pl.col("start").is_between(date(2025, 2, 1), CUTOFF))
    inventory = records.group_by(pl.col("arm").fill_null("excluded").alias("arm")).agg(
        registrations=pl.len(), sku_count=pl.col("item").n_unique(),
        event_codes=pl.col("event_code").drop_nulls().n_unique(),
        median_days=((pl.col("end") - pl.col("start")).dt.total_days() + 1).median(),
        censored_at_year_end=(pl.col("end") == date(2025, 12, 31)).sum(),
    ).sort("arm")

    # Attribute a continuous block to its opening type before testing any later change.
    openings = promos.group_by("item", "start").agg(
        opening_count=pl.col("arm").n_unique(), opening_arm=pl.col("arm").first(),
    ).with_columns(opening_arm=pl.when(pl.col("opening_count") == 1).then(pl.col("opening_arm"))
                   .otherwise(pl.lit("mixed_at_start")).fill_null("excluded"))
    cohorts = (blocks.filter(pl.col("start").is_between(date(2025, 2, 1), CUTOFF - timedelta(days=27)))
               .join(openings.select("item", "start", "opening_arm"), on=["item", "start"], validate="1:1"))
    maintenance = cohorts.group_by("opening_arm").agg(
        blocks=pl.len(), duration_7=(pl.col("duration") >= 7).sum(), duration_14=(pl.col("duration") >= 14).sum(),
        duration_28=(pl.col("duration") >= 28).sum(),
        single_28=(pl.col("pure28") & (pl.col("duration") >= 28)).sum(),
        median_days=pl.col("duration").median(),
    ).with_columns(share_single_28=pl.col("single_28") / pl.col("blocks")).sort("opening_arm")
    boundary = (blocks.filter(pl.col("start") <= CUTOFF)
                .with_columns(month=pl.col("start").dt.month())
                .group_by("month").agg(events=pl.len(),
                    full_pre28=(pl.col("start") >= START + timedelta(days=28)).sum(),
                    full_first28=(pl.col("start") <= CUTOFF - timedelta(days=27)).sum(),
                    full_after_end28=(pl.col("end") <= CUTOFF - timedelta(days=28)).sum(),
                    no_repromo_after28=((pl.col("end") <= CUTOFF - timedelta(days=28)) & (pl.col("gap_after") >= 28)).sum(),
                ).sort("month"))
    return inventory, maintenance, boundary


def select_store_events(blocks, promos, master):
    """All observable 28-day single-arm blocks, before sales eligibility filters."""
    candidates = (blocks.filter(pl.col("pure28"), pl.col("duration") >= 28,
                                pl.col("start").is_between(START + timedelta(days=28), CUTOFF - timedelta(days=27)),
                                pl.col("arm").is_in(RECEIPT_ARMS))
                  .join(master.select("item", "mddv"), on="item", how="left", validate="m:1"))
    discounts = (candidates.filter(pl.col("arm") == "disc_uncond")
                 .join(promos.filter(pl.col("arm") == "disc_uncond").select(
                     "item", pl.col("start").alias("promo_start"), pl.col("end").alias("promo_end"), "disc_price"), on="item")
                 .filter((pl.col("promo_start") <= pl.col("start") + timedelta(days=27)) & (pl.col("promo_end") >= pl.col("start")))
                 .group_by("onset_id").agg(prices=pl.col("disc_price").n_unique(), discount_price=pl.col("disc_price").first(),
                                           invalid_price=(pl.col("disc_price").fill_null(0) <= 0).any())
                 .filter((pl.col("prices") == 1) & ~pl.col("invalid_price")))
    return (candidates.join(discounts.select("onset_id", "discount_price"), on="onset_id", how="left", validate="1:1")
            .with_columns(rule_observable=(pl.col("arm") != "disc_uncond") | pl.col("discount_price").is_not_null())
            .sort("item", "start"))


def scan_pos(root):
    path, = (root / "data/raw_convenience").glob("pos_data*.parquet")
    return (pl.scan_parquet(path).filter(pl.col("영업일자").is_between(20250101, 20250930))
            .select(day=pl.col("영업일자"), store=pl.col("점포코드"), receipt=pl.col("거래_고유키"),
                    item=pl.col("상품코드"), units=pl.col("매출수량"), revenue=pl.col("매출금액")))


def read_receipts(scan, events):
    first = max(START, events["start"].min() - timedelta(days=84))
    last = events["start"].max() + timedelta(days=27)
    return (scan.filter(pl.col("item").is_in(events["item"].unique().implode()), pl.col("receipt").is_not_null(),
                        pl.col("day").is_between(int(first.strftime("%Y%m%d")), int(last.strftime("%Y%m%d"))))
            .group_by("store", "day", "receipt", "item").agg(
                   units=pl.col("units").cast(pl.Float64).sum(), revenue=pl.col("revenue").cast(pl.Float64).sum(),
                   has_return=((pl.col("units") < 0) | (pl.col("revenue") < 0)).any(),
            ).drop("receipt").with_columns(date=pl.col("day").cast(pl.String).str.to_date("%Y%m%d"))
            .drop("day").collect(engine="streaming"))


def evaluate_stores(events, traffic, receipts):
    event_cols = ["onset_id", "item", "start", "arm", "discount_price", "gap_before", "mddv"]
    events = events.select(event_cols)
    calendar = (events.select("onset_id", "item", "start")
                .with_columns(date=pl.date_ranges(pl.col("start") - timedelta(days=84), pl.col("start") + timedelta(days=27)))
                .explode("date").with_columns(rel=(pl.col("date") - pl.col("start")).dt.total_days()))
    observed = (receipts.join(calendar, on=["item", "date"]).join(events.drop("item", "start"), on="onset_id"))
    pre_receipts = observed.filter(pl.col("rel").is_between(-28, -1), pl.col("rel") >= -pl.col("gap_before"),
                                   ~pl.col("has_return"), pl.col("units") > 0, pl.col("revenue") > 0)
    pre = (pre_receipts
           .group_by("onset_id", "store").agg(price_n=pl.len(), store_normal=(pl.col("revenue") / pl.col("units")).median()))
    network = pre_receipts.group_by("onset_id").agg(network_n=pl.len(), network_normal=(pl.col("revenue") / pl.col("units")).median())
    x = observed.join(pre, on=["onset_id", "store"], how="left").join(network, on="onset_id", how="left").with_columns(
        normal=pl.when(pl.col("price_n") >= 5).then(pl.col("store_normal"))
        .when(pl.col("network_n") >= 5).then(pl.col("network_normal")),
        target_qty=pl.col("arm").replace_strict({"gift_1p1": 2, "gift_2p1": 3, "disc_uncond": 1}),
    ).with_columns(
        target_total=pl.when(pl.col("arm") == "disc_uncond").then(pl.col("discount_price"))
        .otherwise((pl.col("target_qty") - 1) * pl.col("normal")),
        normal_total=pl.col("target_qty") * pl.col("normal"),
        qualified=(~pl.col("has_return")) & (pl.col("units") == pl.col("target_qty")) & (pl.col("revenue") > 0),
    ).with_columns(
        qualified=pl.col("qualified") & (pl.col("target_total") < 0.90 * pl.col("normal_total")),
    ).with_columns(
        match=pl.col("qualified") & ((pl.col("revenue") / pl.col("target_total") - 1).abs() <= 0.05),
        at_normal=pl.col("qualified") & ((pl.col("revenue") / pl.col("normal_total") - 1).abs() <= 0.05),
    )
    evidence = (x.filter(pl.col("rel").is_between(-28, 27), pl.col("rel") >= -pl.col("gap_before")).group_by("onset_id", "store").agg(
        pre_qualified=pl.col("qualified").filter(pl.col("rel") < 0).sum(),
        pre_match=pl.col("match").filter(pl.col("rel") < 0).sum(),
        qualified=pl.col("qualified").filter(pl.col("rel") >= 0).sum(),
        matches=pl.col("match").filter(pl.col("rel") >= 0).sum(),
        normal=pl.col("at_normal").filter(pl.col("rel") >= 0).sum(),
        usable_price=(pl.col("target_total") < 0.90 * pl.col("normal_total")).fill_null(False).any(),
    ))
    sku_days = observed.group_by("onset_id", "store", "date").agg(units=pl.col("units").sum(), revenue=pl.col("revenue").sum())
    # Require pre-event SKU evidence; a missing SKU line on an observed store-day is a POS zero, with availability unknown.
    pairs = (observed.filter(pl.col("rel").is_between(-28, 27), pl.col("units") > 0)
             .group_by("onset_id", "store").agg(pre_sku_sale=(pl.col("rel") < 0).any()))
    days = (pairs.join(calendar.drop("item", "start"), on="onset_id").join(traffic, on=["store", "date"], how="left")
            .join(sku_days, on=["onset_id", "store", "date"], how="left")
            .with_columns(units=pl.when(pl.col("transactions").fill_null(0) > 0).then(pl.col("units").fill_null(0)),
                          revenue=pl.when(pl.col("transactions").fill_null(0) > 0).then(pl.col("revenue").fill_null(0)),
                          week=pl.col("rel") // 7))
    weeks = (days.group_by("onset_id", "store", "week").agg(
        observed_days=pl.col("units").count(), units=pl.col("units").sum(), revenue=pl.col("revenue").sum(),
        traffic=pl.col("transactions").sum(),
    ).filter(pl.col("observed_days") == 7))
    baselines = (weeks.filter(pl.col("week").is_between(-4, -1)).group_by("onset_id", "store")
                 .agg(pre_weeks=pl.len(), selling_weeks=(pl.col("units") > 0).sum(), pre_units=pl.col("units").mean(),
                      pre_sd=pl.col("units").std(), pre_traffic=pl.col("traffic").mean()))
    design = (pairs.join(events, on="onset_id").join(evidence, on=["onset_id", "store"], how="left")
              .join(baselines, on=["onset_id", "store"], how="left")
              .join(pre, on=["onset_id", "store"], how="left")
              .with_columns(pl.col("pre_qualified", "pre_match", "qualified", "matches", "normal").fill_null(0),
                            pl.col("usable_price").fill_null(False))
              .with_columns(status=pl.when((pl.col("matches") >= 2) & (pl.col("matches") * 2 >= pl.col("qualified")))
                            .then(pl.lit("applied_signal"))
                            .when((pl.col("qualified") >= 5) & (pl.col("matches") == 0) & (pl.col("normal") == pl.col("qualified")))
                            .then(pl.lit("no_signal_candidate")).otherwise(pl.lit("inconclusive"))))
    return design, days, weeks


def store_summaries(events, design, daily, weeks):
    counts = design.group_by("arm", "status").agg(
        sku_store_events=pl.len(), events=pl.col("onset_id").n_unique(),
        eligible_receipts=pl.col("qualified").sum(), match_receipts=pl.col("matches").sum(),
        pre_eligible_receipts=pl.col("pre_qualified").sum(), pre_match_receipts=pl.col("pre_match").sum(),
        median_pre_units=pl.col("pre_units").median(), median_pre_transactions=pl.col("pre_traffic").median(),
    ).sort("arm", "status")
    comparable = design.filter(pl.col("pre_sku_sale"), pl.col("gap_before") >= 28, pl.col("pre_weeks") == 4)
    pairs = (comparable.group_by("onset_id").agg(
        applied=(pl.col("status") == "applied_signal").sum(),
        no_signal=(pl.col("status") == "no_signal_candidate").sum(),
    ))
    event_price = design.group_by("onset_id").agg(usable_prices=pl.col("usable_price").any(), observed_pairs=pl.len())
    pairs = (events.select("onset_id", "arm", "rule_observable").join(pairs, on="onset_id", how="left")
             .join(event_price, on="onset_id", how="left").group_by("arm").agg(
                 events=pl.len(), rule_events=pl.col("rule_observable").sum(),
                 seen_in_pos=pl.col("observed_pairs").is_not_null().sum(),
                 price_evaluable=pl.col("usable_prices").fill_null(False).sum(),
                 events_with_both=((pl.col("applied").fill_null(0) > 0) & (pl.col("no_signal").fill_null(0) > 0)).sum(),
             ).sort("arm"))
    complete = comparable
    size = (complete.with_columns(size=pl.col("pre_traffic").qcut(4, labels=["Q1", "Q2", "Q3", "Q4"], allow_duplicates=True))
            .group_by("size").agg(sku_store_events=pl.len(), median_food_tx_week=pl.col("pre_traffic").median(),
                median_units_week=pl.col("pre_units").median(), all_four_selling=(pl.col("selling_weeks") == 4).mean()).sort("size"))
    within = (complete.with_columns(
        units_centered=(pl.col("pre_units") - pl.col("pre_units").mean().over("onset_id")),
        traffic_centered=(pl.col("pre_traffic") - pl.col("pre_traffic").mean().over("onset_id")),
    ).select(pl.corr("units_centered", "traffic_centered").alias("within_event_corr"), pl.len().alias("sku_store_events")))
    detectability = (complete.with_columns(sales_band=pl.col("pre_units").cut([1, 3, 7, 15]))
                     .group_by("arm", "sales_band").agg(
                         pairs=pl.len(), median_pre_units=pl.col("pre_units").median(),
                         median_eligible=pl.col("qualified").median(),
                         post_match_rate=pl.col("matches").sum() / pl.col("qualified").sum().replace(0, None),
                         applied_share=(pl.col("status") == "applied_signal").mean(),
                         inconclusive_share=(pl.col("status") == "inconclusive").mean()).sort("arm", "median_pre_units"))
    weekly = weeks.filter(pl.col("week").is_between(-4, 3)).select(
        pl.lit("week").alias("unit"), pl.lit(design.height * 8, dtype=pl.UInt32).alias("cells"),
        pl.len().alias("observed"), (pl.col("units") == 0).mean().alias("observed_zero"),
        (pl.col("units") < 0).mean().alias("observed_negative"))
    bounded = (weeks.filter(pl.col("week").is_between(-4, -1)).join(comparable.select("onset_id", "store", "arm", "status"),
                    on=["onset_id", "store"]).filter(pl.col("status") != "inconclusive")
               .group_by("onset_id", "week", "status").agg(stores=pl.len(), mean_units=pl.col("units").mean())
               .pivot(on="status", index=["onset_id", "week"], values=["stores", "mean_units"])
               .filter(pl.col("mean_units_applied_signal").is_not_null(), pl.col("mean_units_no_signal_candidate").is_not_null())
               .join(design.select("onset_id", "arm").unique(), on="onset_id").sort("arm", "onset_id", "week"))
    return counts, pairs, size, within, detectability, pl.concat([daily, weekly]), bounded


def baseline_validation(design, weeks):
    """Use the same 12 complete, promotion-free weeks for every baseline length."""
    fixed = (weeks.filter(pl.col("week").is_between(-12, -1))
             .join(design.filter(pl.col("gap_before") >= 84).select("onset_id", "store", "arm"), on=["onset_id", "store"])
             .group_by("onset_id", "store", "arm").agg(
                 n=pl.len(), target=pl.col("units").filter(pl.col("week").is_between(-4, -1)).mean(),
                 prior_selling=(pl.col("units").filter(pl.col("week").is_between(-12, -5)) > 0).sum(),
                 later_zero=(pl.col("units").filter(pl.col("week").is_between(-4, -1)) == 0).mean(),
                 **{f"base{w}": pl.col("units").filter(pl.col("week").is_between(-4-w, -5)).mean() for w in (2, 4, 8)},
             ).filter(pl.col("n") == 12))
    error = (fixed.unpivot(on=["base2", "base4", "base8"], index=["onset_id", "store", "arm", "target"],
                           variable_name="window", value_name="estimate")
             .group_by("window").agg(stores_events=pl.len(), events=pl.col("onset_id").n_unique(),
                                     mae=((pl.col("estimate") - pl.col("target")).abs()).mean(),
                                     median_abs_error=((pl.col("estimate") - pl.col("target")).abs()).median()).sort("window"))
    reliability = fixed.group_by("prior_selling").agg(
        pairs=pl.len(), mean_later_zero=pl.col("later_zero").mean(), median_target_units=pl.col("target").median(),
    ).sort("prior_selling")
    return error, reliability


def category_context(root, events, design, master):
    """B4 category proxies at the store, with fixed pre-event peers."""
    processed = root / "data/processed"
    peers = (events.select("onset_id", "mddv", "start", pl.col("item").alias("focal"))
             .join(master, on="mddv").filter(pl.col("item") != pl.col("focal")).drop("focal", "mddv"))
    promo_days = pl.scan_parquet(processed / "item_day_treatment.parquet").select("item", "date")
    previously_promoted = (peers.lazy().join(promo_days, on="item")
                           .filter(pl.col("date").is_between(pl.col("start") - timedelta(days=28), pl.col("start") - timedelta(days=1)))
                           .select("onset_id", "item", day=pl.col("date").dt.strftime("%Y%m%d").cast(pl.Int64)).unique())
    flags = (peers.lazy().join(promo_days, on="item")
             .filter(pl.col("date").is_between(pl.col("start"), pl.col("start") + timedelta(days=27)))
             .select("onset_id", "item").unique().with_columns(registered=pl.lit(True)).collect())
    window = (peers.with_columns(day=pl.date_ranges(pl.col("start") - timedelta(days=28), pl.col("start") - timedelta(days=1)))
              .explode("day").with_columns(pl.col("day").dt.strftime("%Y%m%d").cast(pl.Int64)).drop("start"))
    path, = (root / "data/raw_convenience").glob("pos_data*.parquet")
    pre = (pl.scan_parquet(path).select(day=pl.col("영업일자"), store=pl.col("점포코드"), item=pl.col("상품코드"),
                                      q=pl.col("매출수량"), rev=pl.col("매출금액"))
           .filter(pl.col("day").is_between(window["day"].min(), window["day"].max()),
                   pl.col("item").is_in(peers["item"].unique().implode()), pl.col("q") > 0, pl.col("rev") > 0)
           .join(window.lazy(), on=["item", "day"])
           .join(design.select("onset_id", "store").lazy(), on=["onset_id", "store"], how="semi")
           .join(previously_promoted, on=["onset_id", "item", "day"], how="anti")
           .group_by("onset_id", "store", "item").agg(peer_price=pl.col("rev").sum() / pl.col("q").sum())
           .collect(engine="streaming"))
    local = (pre.join(flags, on=["onset_id", "item"], how="left").group_by("onset_id", "store").agg(
        peer_skus=pl.len(), peer_price=pl.col("peer_price").median(), registered_peer_share=pl.col("registered").fill_null(False).mean(),
    ))
    return (design.select("onset_id", "store", "arm", "status", "store_normal").join(local, on=["onset_id", "store"], how="left")
            .with_columns(relative_price=pl.col("store_normal") / pl.col("peer_price")))


def run_store_eda(root, events, master, batch_size=128):
    """Partition events to bound raw receipt and peer joins, with exact final aggregates."""
    scan = scan_pos(root)
    traffic = (scan.group_by("store", "day").agg(transactions=pl.col("receipt").drop_nulls().n_unique())
               .with_columns(date=pl.col("day").cast(pl.String).str.to_date("%Y%m%d"))
               .drop("day").collect(engine="streaming"))
    designs, weekly_frames, contexts, daily_counts, daily_totals = [], [], [], [], []
    for batch in events.iter_slices(batch_size):
        design, days, weeks = evaluate_stores(batch, traffic, read_receipts(scan, batch))
        designs.append(design)
        weekly_frames.append(weeks)
        contexts.append(category_context(root, batch, design, master))
        days = days.filter(pl.col("rel").is_between(-28, 27))
        daily_counts.append(days.select(
            cells=pl.len(), observed=pl.col("units").count(), zero=(pl.col("units") == 0).sum(),
            negative=(pl.col("units") < 0).sum(),
        ))
        complete = weeks.filter(pl.col("week").is_between(-4, 3)).select("onset_id", "store", "week")
        daily_totals.append(days.join(complete, on=["onset_id", "store", "week"], how="semi")
                            .select(pl.col("units").sum(), pl.col("revenue").sum()))
    daily = pl.concat(daily_counts).sum().select(
        pl.lit("day").alias("unit"), "cells", "observed", observed_zero=pl.col("zero") / pl.col("observed"),
        observed_negative=pl.col("negative") / pl.col("observed"),
    )
    context = (pl.concat(contexts).group_by("arm", "status").agg(
        pairs=pl.len(), peer_observed=pl.col("peer_price").count(), relative_price_observed=pl.col("relative_price").count(),
        median_peers=pl.col("peer_skus").median(), median_registered_peer_share=pl.col("registered_peer_share").median(),
        median_relative_price=pl.col("relative_price").median()).sort("arm", "status"))
    return pl.concat(designs), pl.concat(weekly_frames), daily, pl.concat(daily_totals).sum(), context


def recovery_and_holdout(processed, blocks):
    paths = pl.read_parquet(processed / "causal_eda/post_end_paths.parquet").filter(
        pl.col("arm").is_in(MAIN_ARMS), pl.col("ratio").is_finite(), pl.col("control_ratio").is_finite(),
    )
    fixed = (paths.filter(pl.col("e") < 8).group_by("onset_id").agg(weeks=pl.col("e").n_unique())
             .filter(pl.col("weeks") == 8).select("onset_id"))
    recovery = (paths.filter(pl.col("e") < 8).with_columns(gap=pl.col("ratio") - pl.col("control_ratio"))
                .join(fixed.with_columns(fixed=pl.lit(True)), on="onset_id", how="left")
                .group_by("arm", "e").agg(
                    events=pl.len(), fixed_events=pl.col("fixed").fill_null(False).sum(),
                    fixed_mean_gap=pl.col("gap").filter(pl.col("fixed")).mean(),
                    fixed_median_gap=pl.col("gap").filter(pl.col("fixed")).median(),
                ).sort("arm", "e"))
    holdout = (blocks.filter(pl.col("start").dt.month().is_between(10, 11), pl.col("arm").is_in(MAIN_ARMS))
               .with_columns(month=pl.col("start").dt.month()).group_by("month", "arm").agg(
                   registered_blocks=pl.len(), first28_observable=((pl.col("duration") >= 28) &
                    (pl.col("start") <= date(2025, 12, 31) - timedelta(days=27))).sum(),
               ).sort("month", "arm"))
    return recovery, holdout
