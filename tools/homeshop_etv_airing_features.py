"""Prior long-form TV programming for the ETV category-day forecast."""

from datetime import timedelta

import numpy as np
import polars as pl

from homeshop_content_tv import eligible_airings


FIELDS = ("etv_tv_minutes_7d", "etv_tv_offer_share_7d", "etv_tv_hours_since_last", "etv_tv_unique_skus_7d")


def add_airing_history(online_panel, tv_panel):
    """Count completed airings strictly before each ETV day starts, in KST."""
    tv = eligible_airings(tv_panel).sort("BD_END_DT")
    first_day = tv["BD_START_DT"].min().date()
    tv_groups = tv.partition_by("MGROUP", as_dict=True)
    online = online_panel.filter(pl.col("CHANNEL") == "ETV").select("DATE", "MGROUP")
    rows = []
    for key, days in online.partition_by("MGROUP", as_dict=True).items():
        broadcasts = tv_groups[key]
        ends = broadcasts["BD_END_DT"].to_numpy()
        durations = broadcasts["EXPT_RUN_MTIME"].to_numpy()
        has_offer = (broadcasts["registered_benefit"] != "none").to_numpy()
        skus = broadcasts["GOODS_CODE"].to_numpy()
        for day in days["DATE"]:
            cutoff = np.datetime64(day, "us")
            start, stop = ends.searchsorted([cutoff - np.timedelta64(7, "D"), cutoff], side="left")
            previous_week = slice(start, stop)
            minutes = share = unique_skus = gap = None
            if stop:
                gap = float((cutoff - ends[stop - 1]) / np.timedelta64(1, "h"))
            if day >= first_day + timedelta(days=7):
                minutes = int(durations[previous_week].sum())
                unique_skus = len(set(skus[previous_week]))
                if stop > start:
                    share = float(has_offer[previous_week].mean())
            rows.append((day, "ETV", key[0], minutes, share, gap, unique_skus))
    history = pl.DataFrame(rows, schema=["DATE", "CHANNEL", "MGROUP", *FIELDS], orient="row",
                           schema_overrides={name: pl.Float64 for name in FIELDS}, infer_schema_length=None)
    return online_panel.join(history, on=["DATE", "CHANNEL", "MGROUP"], how="left", validate="1:1")
