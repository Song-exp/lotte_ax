"""Scale forecast errors by factual outcome magnitudes in each training window."""

import numpy as np
import polars as pl


C = pl.col
TV_CHANNELS = {"TV", "LIVE", "ONETV"}


def make_scale(train, test, channel, target):
    """Return a row-aligned error denominator without reading test outcomes.

    TV uses the same SKU's training mean absolute outcome across channels
    when at least three finite outcomes and a positive mean are available.
    Otherwise it uses the training merchandise-group mean. Online uses the
    channel and merchandise-group mean directly. A missing or all-zero group
    has no scale. Zero observations contribute to the estimates.
    """
    tv = channel in TV_CHANNELS
    if not tv and channel not in {"EC", "ETV"}:
        raise ValueError(f"Unknown sales channel {channel!r}")
    aliases = {"units": "ORD_CQTY" if tv else "sample_net_units",
               "profit": "CONTB_PRFT_AMT" if tv else "sample_profit_krw"}
    field = target if target in train.columns else aliases.get(target, target)
    group = ["MGROUP"] if tv else ["CHANNEL", "MGROUP"]
    identifiers = [*group, "GOODS_CODE"] if tv else group
    rows = test.select(identifiers)
    observation = C(field).cast(pl.Float64)
    history = train.filter(observation.is_finite()).select(
        *identifiers, observation.abs().alias("magnitude"),
    )
    category_means = history.group_by(group).agg(C("magnitude").mean().alias("category_mean"))
    rows = rows.join(category_means, on=group, how="left", validate="m:1", maintain_order="left")
    if tv:
        sku_means = history.group_by("GOODS_CODE").agg(
            pl.len().alias("observations"), C("magnitude").mean().alias("sku_mean"),
        ).filter((C("observations") >= 3) & (C("sku_mean") > 0))
        rows = rows.join(sku_means.select("GOODS_CODE", "sku_mean"), on="GOODS_CODE", how="left",
                         validate="m:1", maintain_order="left")
    else:
        rows = rows.with_columns(pl.lit(None, dtype=pl.Float64).alias("sku_mean"))
    rows = rows.with_columns(
        scale=pl.coalesce("sku_mean", pl.when(C("category_mean") > 0).then(C("category_mean"))),
        source=pl.when(C("sku_mean").is_not_null()).then(pl.lit("sku"))
        .when(C("category_mean") > 0).then(pl.lit("category")).otherwise(pl.lit("unscaled")),
    )
    return rows.select(*identifiers, "scale", "source")


def summarize_scale(scale, absolute_errors):
    """Report raw MAE for all rows and normalized errors for rows with positive training scale."""
    errors = np.asarray(absolute_errors, dtype=float)
    if errors.ndim != 1 or len(errors) != scale.height:
        raise ValueError("One absolute error per test row, in test order, is required")
    if not (np.isfinite(errors) & (errors >= 0)).all():
        raise ValueError("Absolute errors must be finite and nonnegative")
    tv = "GOODS_CODE" in scale.columns
    rows = scale.with_columns(pl.Series("error", errors)).with_columns(
        row_pct=100 * C("error") / C("scale"),
    )
    summary = rows.group_by("MGROUP").agg(
        pl.len().alias("test_n"), (C("source") == "sku").sum().alias("sku_scale_n"),
        (C("source") == "category").sum().alias("category_scale_n"),
        (C("source") == "unscaled").sum().alias("unscaled_n"),
        C("error").mean().alias("mae"), C("row_pct").mean().alias("nmae_pct"),
    ).with_columns(fallback_n=C("category_scale_n") if tv else pl.lit(0))
    if tv:
        sku = (rows.drop_nulls(["row_pct", "GOODS_CODE"]).group_by("MGROUP", "GOODS_CODE")
               .agg(C("row_pct").mean().alias("sku_pct")).group_by("MGROUP")
               .agg(pl.len().alias("sku_n"), C("sku_pct").mean().alias("sku_macro_pct")))
        summary = summary.join(sku, on="MGROUP", how="left", validate="1:1", nulls_equal=True).with_columns(
            C("sku_n").fill_null(0))
    else:
        summary = summary.with_columns(sku_n=pl.lit(None, dtype=pl.UInt32),
                                       sku_macro_pct=pl.lit(None, dtype=pl.Float64))
    return summary.rename({"MGROUP": "category"}).sort("category").to_dicts()
