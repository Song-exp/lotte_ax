"""Free units that post-settled 1+1 and 2+1 events leave out of the POS quantity (docs/실험_검토기록.md R07-10).

Pre-settled 1+1/2+1 record the free unit in the sales quantity, at a lower unit price. Post-settled events record the
paid units only, at the regular price. This check puts the free units back from the receipts, assuming every paying
receipt took them (1+1: one per paid unit, 2+1: one per two paid units in a receipt), which is the most they can be.

1. units lift with and without the free units, by benefit and settlement
2. E4 profit when the supplier reimburses 100% (the recorded figure), 50% or 0% of the cost of those free units

Sensitivity only: nothing in the pipeline reads its output.
Run after the pipeline: .venv/Scripts/python.exe tools/free_unit_check.py   (writes data/processed/free_unit_check/)
"""

from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import START  # noqa: E402
from src.profit import supplier_shares  # noqa: E402
from src.proxy_experiments import ARM_NAMES  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402

OUT = ROOT / "data/processed/free_unit_check"
PAID_PER_FREE = {"gift_1p1": 1, "gift_2p1": 2}
POST = "사후정산(원가)"


def free_units(events):
    """Free units per post-settled gift event, from receipts of its first 28 days."""
    raw, = (ROOT / "data/raw_convenience").glob("pos_data*.parquet")
    target = events.filter(pl.col("arm").is_in(list(PAID_PER_FREE)), pl.col("settle") == POST)
    keys = pl.DataFrame(
        [(r["item"], int((START + timedelta(days=r["day"] + k)).strftime("%Y%m%d")), r["id"], PAID_PER_FREE[r["arm"]])
         for r in target.iter_rows(named=True) for k in range(28)],
        schema={"item": pl.String, "day": pl.Int64, "id": target.schema["id"], "per": pl.Int64}, orient="row")
    assert keys.select("item", "day").is_unique().all(), "an item-day belongs to two events"
    receipts = (pl.scan_parquet(raw)
                .select(day=pl.col("영업일자").cast(pl.Int64), item=pl.col("상품코드").str.strip_chars().str.zfill(6),
                        receipt=pl.col("거래_고유키"), units=pl.col("매출수량").cast(pl.Float64))
                .join(keys.lazy(), on=["item", "day"], how="inner")
                .group_by("id", "per", "receipt").agg(units=pl.col("units").sum())
                .collect(engine="streaming"))
    return (receipts.group_by("id").agg(
        pos_units=pl.col("units").sum(),
        free=(pl.col("units").clip(0) // pl.col("per")).sum(),
        receipts=(pl.col("units") > 0).sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = (recorded_basis(pl.read_parquet(ROOT / "data/processed/causal_model/events.parquet"))
              .join(pl.read_parquet(ROOT / "data/processed/proxy_experiments/event_attributes.parquet").select("id", "settle"), on="id")
              .filter(pl.col("arm").is_in(list(PAID_PER_FREE))))
    free = free_units(events)
    e = events.join(free, on="id", how="left").with_columns(pl.col("free").fill_null(0.0), price=pl.col("log_price").exp())
    covered = e.filter(pl.col("settle") == POST)
    ratio = (covered["pos_units"] / covered["actual_units"]).drop_nulls().drop_nans()
    print(f"영수증 수량 합 ÷ 행사표 수량: 중앙 {ratio.median():.3f}, q10 {ratio.quantile(.1):.3f}, q90 {ratio.quantile(.9):.3f} "
          f"(사후정산 {covered.height}건 중 영수증이 잡힌 {covered['pos_units'].is_not_null().sum()}건)")

    def lift(frame, extra=0.0):
        return float(100 * ((frame["actual_units"].sum() + extra) / frame["cf_units"].sum() - 1))

    rows = []
    for (arm, settle), g in sorted(e.group_by("arm", "settle"), key=lambda t: t[0]):
        if g.height >= 5:
            rows.append({"arm": ARM_NAMES[arm], "settle": settle, "events": g.height,
                         "free_units_per_event": float(g["free"].mean()),
                         "free_to_recorded_pct": float(100 * g["free"].sum() / g["actual_units"].sum()),
                         "units_lift_recorded_pct": lift(g), "units_lift_with_free_pct": lift(g, g["free"].sum()),
                         "revenue_lift_pct": float(100 * (g["actual_revenue"].sum() / g["cf_revenue"].sum() - 1))})
    for (arm,), g in sorted(e.group_by("arm"), key=lambda t: t[0]):
        rows.append({"arm": ARM_NAMES[arm], "settle": "전체", "events": g.height, "free_units_per_event": float(g["free"].mean()),
                     "free_to_recorded_pct": float(100 * g["free"].sum() / g["actual_units"].sum()),
                     "units_lift_recorded_pct": lift(g), "units_lift_with_free_pct": lift(g, g["free"].sum()),
                     "revenue_lift_pct": float(100 * (g["actual_revenue"].sum() / g["cf_revenue"].sum() - 1))})
    units = pl.DataFrame(rows)

    # E4 with the free units: their cost is real; what is unknown is how much of it the supplier reimburses.
    p = e.filter(pl.col("promo_cost").is_not_null(), pl.col("regular_cost").is_not_null())
    share = supplier_shares(p["arm"].to_list())
    benefit = np.maximum(p["actual_units"].to_numpy() * p["price"].to_numpy() - p["actual_revenue"].to_numpy(), 0)
    recorded = ((p["actual_revenue"] - p["cf_revenue"]).to_numpy()
                - (p["actual_units"] - p["cf_units"]).to_numpy() * p["regular_cost"].to_numpy() + share * benefit)
    free_cost = p["free"].to_numpy() * p["regular_cost"].to_numpy()
    p = p.with_columns(recorded=recorded, free_cost=free_cost)
    rng = np.random.default_rng(11)
    out = []
    for key, g in [((ARM_NAMES[a], s), p.filter(pl.col("arm") == a, pl.col("settle") == s)) for a in PAID_PER_FREE for s in (POST,)] \
            + [((ARM_NAMES[a], "전체"), p.filter(pl.col("arm") == a)) for a in PAID_PER_FREE]:
        rec, cost = g["recorded"].to_numpy(), g["free_cost"].to_numpy()
        idx = rng.integers(0, len(rec), size=(2000, len(rec)))
        row = {"arm": key[0], "settle": key[1], "events": g.height, "free_cost_per_event": float(cost.mean())}
        for label, r in (("reimbursed_100", 1.0), ("reimbursed_50", .5), ("reimbursed_0", 0.0)):
            value = rec - (1 - r) * cost
            lo, hi = np.percentile(value[idx].mean(axis=1), [2.5, 97.5])
            row |= {f"profit_{label}": float(value.mean()), f"low_{label}": float(lo), f"high_{label}": float(hi)}
        row["breakeven_reimbursement_pct"] = float(100 * (1 - rec.mean() / cost.mean())) if cost.mean() > 0 else None
        out.append(row)
    profit = pl.DataFrame(out)

    units.write_parquet(OUT / "units.parquet")
    profit.write_parquet(OUT / "profit.parquet")
    with pl.Config(tbl_rows=40, tbl_cols=16, tbl_width_chars=230, float_precision=1):
        print(units)
        print(profit.with_columns(pl.col("^(profit|low|high|free_cost).*$") / 1e4))


if __name__ == "__main__":
    main()
