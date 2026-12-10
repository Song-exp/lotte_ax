"""Compare conversion in shared Lotte broadcast slots and describe the sampled buyers."""

from pathlib import Path

import polars as pl

from homeshop_control_overlap import SLOT_QUARTER
from homeshop_observed_increment import estimate, shared


DATA = Path(__file__).resolve().parents[1] / "data/processed/homeshop"
C = pl.col


def conversion(panel, benefit, rate=None):
    """Apply the same slot weights to both arms, with SKU-clustered uncertainty."""
    offered = C("registered_benefit") == benefit
    if rate is not None:
        offered = offered & (C("DC_SAVU_RATE") == rate)
    eligible = panel.filter(C("return_observed") & ((C("registered_benefit") == "none") | offered))
    paired = shared(eligible.with_columns(trial=offered, quarter=C("BD_START_DT").dt.truncate("1q")))
    groups = [*SLOT_QUARTER, "trial"]
    cells = paired.group_by(groups).agg(
        orders=C("ORDER_COUNT").sum(), exposures=C("VIEWER_CNT").sum(), airings=pl.len(),
    )
    if cells.is_empty() or cells["exposures"].min() <= 0:
        raise ValueError("The comparison requires shared slots with positive exposure in both arms")
    cells = cells.with_columns(conversion_pct=100 * C("orders") / C("exposures"))
    weights = cells.filter(C("trial")).select(*SLOT_QUARTER, weight=C("airings"))
    rates = (
        cells.join(weights, on=SLOT_QUARTER, validate="m:1")
        .group_by("trial").agg(rate=(C("weight") * C("conversion_pct")).sum() / C("weight").sum())
    )
    observed = paired.join(cells.select(*groups, "conversion_pct"), on=groups, validate="m:1")
    return dict(rates=rates.sort("trial").rows(), **estimate(observed, ["conversion_pct"]))


if __name__ == "__main__":
    panel = pl.read_parquet(DATA / "stage2_broadcast_panel.parquet").filter(
        C("CHANNEL").is_in(["LIVE", "ONETV"]) & C("EXPT_RUN_MTIME").is_in([40, 60])
    )
    for benefit, rate in [("coupon", 5), ("points", 5), ("gift", None)]:
        print(benefit, rate, conversion(panel, benefit, rate))

    coupon = panel.filter((C("registered_benefit") == "coupon") & (C("DC_SAVU_RATE") == 5))
    orders = pl.read_parquet(DATA / "stage2_order_sample.parquet").join(
        coupon.select("BD_PRGM_ID", "CHANNEL"), on=["BD_PRGM_ID", "CHANNEL"], how="semi",
    )
    print(orders.select(orders=pl.len(), age_50_60=C("AGEB_CODE").is_in(["50", "60"]).sum()).to_dicts())
