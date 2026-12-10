"""Choose auditable factual examples from the paired, archived holdout forecasts."""

import numpy as np
import polars as pl

from homeshop_content_online import build_panel


C = pl.col
CHANNELS = ("LIVE", "ONETV", "EC", "ETV")


def factual_examples(directory, source, ledger):
    predictions = pl.read_parquet(directory / ledger)
    broadcasts = pl.read_parquet(directory / "stage2_broadcast_panel.parquet").with_columns(
        C("BD_START_DT").dt.date().alias("DATE"))
    online = build_panel(source)
    all_results = []
    for channel in CHANNELS:
        tv = channel in ("LIVE", "ONETV")
        frame = predictions.filter(C("CHANNEL") == channel)
        keys = ["CHANNEL", "DATE", "MGROUP"] + (["BD_PRGM_ID","GOODS_CODE"] if tv else [])
        metadata = (broadcasts if tv else online).filter(C("CHANNEL") == channel)
        cols = ["CATEGORY_NM", "registered_benefit", "DC_SAVU_RATE", "ELIGIBLE_PROMO_CODE"]
        if tv:
            cols.extend(["EXPT_RUN_MTIME", "BD_START_DT", "SALE_EXPT_CQTY"])
        y1, y2 = ("ORD_CQTY","CONTB_PRFT_AMT") if tv else ("sample_net_units","sample_profit_krw")
        meta = metadata.select(*keys, *cols, C(y1).alias("units_source"), C(y2).alias("profit_source"))

        def target_rows(target):
            return frame.filter(C("target") == target).select(
                *keys, *[C(x).alias(f"{target}_{x}") for x in ("retained","actual","scale")])

        paired = (target_rows("units").join(target_rows("profit"), on=keys, validate="1:1")
                  .join(meta, on=keys, validate="1:1").sort(keys))
        if len(paired)*2 != len(frame):
            raise ValueError(f"Only part of {channel} joined to source and to both forecasts")
        for target in ("units","profit"):
            if not np.array_equal(paired[f"{target}_source"].to_numpy(), paired[f"{target}_actual"].to_numpy()):
                raise ValueError(f"Archived {channel}/{target} outcome disagrees with source")
            div = paired[f"{target}_scale"].to_numpy()
            if not np.all(np.isfinite(div) & (div > 0)):
                raise ValueError("A strictly positive training scale is needed per outcome")
        paired = paired.with_columns([
            (C(f"{t}_retained")-C(f"{t}_actual")).abs().alias(f"{t}_ae") for t in ("units","profit")
        ]).with_columns(joint=50*(C("units_ae")/C("units_scale") + C("profit_ae")/C("profit_scale")))
        if not paired["joint"].is_finite().all():
            raise ValueError("Invalid joint row error")
        median = float(paired["joint"].median())
        best = paired.sort("joint", *keys).row(0, named=True)
        typical = (paired.with_columns(distance=(C("joint")-median).abs())
                   .sort("distance", *keys).row(0, named=True))
        all_results.append(dict(channel=channel, n=len(paired), median=median,
            p90=float(np.quantile(paired["joint"].to_numpy(), .90)), best=best, typical=typical,
            mean_units=float(paired["units_ae"].mean()), mean_profit=float(paired["profit_ae"].mean())))
    return all_results
