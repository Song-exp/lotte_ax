"""Paid units: the POS quantity of a promotion event without the free units it contains.

Pre-settled 1+1 / 2+1 / N+M events record the free unit in the sales quantity (two units at half price);
post-settled events record the paid units only (docs/실험_검토기록.md R07-10). Read as it stands, the POS quantity
mixes the two. The 08 model and the home-shopping transfer table use paid units: they match an order count, they
make the settlement difference disappear, and the rolling error is lowest with them (docs/실험결과_기록.md 14.2).

Three quantities per event (first 28 days):
- paid     = recorded − free units inside the recorded quantity (pre-settled gifts). The model's label.
- recorded = the POS quantity (`goods_units` in the event table). Profit uses it: the free units a pre-settled
             event records are goods the retailer buys at the promotion cost.
- received = recorded + free units the POS does not record (post-settled gifts). The stock a promotion takes.
"""

from datetime import timedelta
from pathlib import Path
import hashlib
import json

import polars as pl

from src.causal_experiment import START
from src.causal_pos_panel import input_stamp

PRE, POST = "사전정산", "사후정산(원가)"
GIFT_TERMS = {"gift_1p1": (1, 1), "gift_2p1": (2, 1)}


def recorded_basis(events):
    """The 08 event table with the recorded POS quantity back in `actual_units`.

    For analyses that keep the POS basis (within-item contrasts, free-unit and supplier-share measurements, the
    review checks): the 08 table stores paid units in `actual_units` and the recorded quantity in `goods_units`."""
    return events.with_columns(actual_units=pl.col("goods_units")) if "goods_units" in events.columns else events


def gift_terms(promo, events):
    """{event id: (n, m)} for gift events; N+M terms come from the B5 registrations in force at the onset."""
    by_item = {k[0]: g for k, g in promo.filter(pl.col("arm") == "gift_nm").group_by("item")}
    terms = {}
    for r in events:
        if r["arm"] in GIFT_TERMS:
            terms[r["id"]] = GIFT_TERMS[r["arm"]]
        elif r["arm"] == "gift_nm" and r["item"] in by_item:
            start = START + timedelta(days=r["day"])
            nm = (by_item[r["item"]].filter(pl.col("start") <= start, pl.col("end") >= start)["nm"]
                  .drop_nulls().mode().sort())
            if nm.len() and "+" in nm[0]:
                n, m = (int(v) for v in nm[0].split("+"))
                terms[r["id"]] = (n, m)
    return terms


def _free_units(root, rows, name):
    """{event id: Σ over paying receipts of ⌊quantity ÷ k⌋ × m}; rows = (item, yyyymmdd, id, k, m)."""
    if not rows:
        return {}
    root = Path(root)
    keys = pl.DataFrame(rows, schema={"item": pl.String, "day": pl.Int64, "id": pl.String, "k": pl.Int64, "m": pl.Int64},
                        orient="row")
    assert keys.select("item", "day").is_unique().all(), "an item-day belongs to two events"
    raw, = (root / "data/raw_convenience").glob("pos_data*.parquet")
    stamp = {"input": input_stamp(raw),
             "keys": hashlib.sha256(keys.sort("item", "day").write_csv().encode()).hexdigest()}
    out = root / "data/processed/unit_basis"
    cache, manifest = out / f"{name}.parquet", out / f"{name}.json"
    if cache.exists() and manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) == stamp:
        return dict(pl.read_parquet(cache).iter_rows())
    free = (pl.scan_parquet(raw)
            .select(day=pl.col("영업일자").cast(pl.Int64), item=pl.col("상품코드").str.strip_chars().str.zfill(6),
                    receipt=pl.col("거래_고유키"), units=pl.col("매출수량").cast(pl.Float64))
            .join(keys.lazy(), on=["item", "day"], how="inner")
            .group_by("id", "k", "m", "receipt").agg(q=pl.col("units").sum())
            .filter(pl.col("q") > 0)
            .group_by("id").agg(free=((pl.col("q") // pl.col("k")) * pl.col("m")).sum())
            .collect(engine="streaming"))
    out.mkdir(parents=True, exist_ok=True)
    free.write_parquet(cache)
    manifest.write_text(json.dumps(stamp, ensure_ascii=False), encoding="utf-8")
    return dict(free.iter_rows())


def _rows(promo, events, settle, kind, divisor):
    terms = gift_terms(promo, events)
    return [(r["item"], int((START + timedelta(days=r["day"] + k)).strftime("%Y%m%d")), r["id"],
             divisor(*terms[r["id"]]), terms[r["id"]][1])
            for r in events if settle.get(r["id"]) == kind and r["id"] in terms for k in range(28)]


def recorded_free_units(root, promo, events, settle):
    """{event id: free units inside the recorded quantity of its first 28 days}.

    events: dicts with id, item, day, arm (design.matches). settle: {id: settlement}. Only pre-settled gift events
    have any (a receipt of n + m units holds m free ones); everything else is absent from the result (zero)."""
    return _free_units(root, _rows(promo, events, settle, PRE, lambda n, m: n + m), "free_units")


def missing_free_units(root, promo, events, settle):
    """{event id: free units handed out but not in the recorded quantity of its first 28 days}.

    Only post-settled gift events have any: the POS records the n paid units, the m free ones are not in it."""
    return _free_units(root, _rows(promo, events, settle, POST, lambda n, m: n), "missing_units")
