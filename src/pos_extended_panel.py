"""Full-POS extended daily panel for notebook 07 (receipts, basket, online channel).

Same grain as the 06 panel plus an `online` flag, so `read_daily` can read it.
Store bands repeat the 06 January rule; the manifest cutoffs are asserted equal.
"""

from pathlib import Path
import hashlib
import json

import polars as pl

from src.causal_pos_panel import input_stamp

QUARTERS = list(zip([20250101, 20250401, 20250701, 20251001], [20250401, 20250701, 20251001, 20260101]))


def _source(path):
    return pl.scan_parquet(path).select(
        day=pl.col("영업일자"), item=pl.col("상품코드").str.strip_chars().str.zfill(6),
        store=pl.col("점포코드"), hour=pl.col("판매시간대"), pos=pl.col("POS번호"),
        deal=pl.col("거래번호"), receipt=pl.col("거래_고유키"),
        units=pl.col("매출수량").cast(pl.Float64), revenue=pl.col("매출금액").cast(pl.Float64),
    )


def _online_keys(path):
    """B3 order-linked POS transactions as integer keys."""
    return (pl.scan_csv(path, infer_schema_length=0)
            .select(store=pl.col("STR_CD").cast(pl.Int64), day=pl.col("BUSI_YMD").cast(pl.Int64),
                    pos=pl.col("POS_NO").cast(pl.Int64), deal=pl.col("DEAL_NO").cast(pl.Int64))
            .unique().with_columns(online=pl.lit(True)))


def store_bands(source):
    january = (
        source.filter(pl.col("day").is_between(20250101, 20250131), pl.col("store").is_not_null())
        .group_by("store", "day")
        .agg(receipts=pl.struct("pos", "deal").filter(
            pl.col("pos").is_not_null() & pl.col("deal").is_not_null()).n_unique())
        .group_by("store").agg(observed_days=pl.len(), traffic=pl.col("receipts").mean())
        .filter(pl.col("observed_days") >= 14, pl.col("traffic") > 0)
        .collect(engine="streaming")
    )
    cuts = january.select(low=pl.col("traffic").quantile(1 / 3), high=pl.col("traffic").quantile(2 / 3)).row(0)
    bands = january.select("store", size=pl.when(pl.col("traffic") <= cuts[0]).then(pl.lit(0, pl.Int8))
                           .when(pl.col("traffic") <= cuts[1]).then(pl.lit(1, pl.Int8))
                           .otherwise(pl.lit(2, pl.Int8)))
    return bands, list(cuts)


def _slot():
    h = pl.col("hour")
    return (pl.when(h.is_between(6, 10)).then(pl.lit(0, pl.Int8)).when(h.is_between(11, 15)).then(pl.lit(1, pl.Int8))
            .when(h.is_between(16, 21)).then(pl.lit(2, pl.Int8)).when(h.is_between(0, 23)).then(pl.lit(3, pl.Int8))
            .otherwise(pl.lit(4, pl.Int8)))


def build_extended_panel(root, *, refresh=False):
    root = Path(root)
    path, = (root / "data/raw_convenience").glob("pos_data*.parquet")
    b3 = root / "data/raw_convenience/B3_OLN_ODR_DLVR.csv"
    cache = root / "data/processed/proxy_experiments"
    cache.mkdir(parents=True, exist_ok=True)
    stamp = {"pos": input_stamp(path), "b3": input_stamp(b3),
             "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest = cache / "pos_ext_manifest.json"
    paths = [cache / f"pos_ext_q{q}.parquet" for q in range(1, 5)]
    if not refresh and manifest.exists() and all(p.exists() for p in paths):
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["input"] == stamp:
            return paths, saved

    source = _source(path)
    bands, cuts = store_bands(source)
    reference = json.loads((root / "data/processed/causal_experiment/pos_manifest.json").read_text(encoding="utf-8"))
    assert all(abs(a - b) < 1e-9 for a, b in zip(cuts, reference["traffic_cutoffs"])), "06 store bands differ"
    online = _online_keys(b3).collect()
    bad_item = pl.col("item").is_null() | (pl.col("item") == "000000")
    bad_y = (pl.col("units").is_null() | ~pl.col("units").is_finite()
             | pl.col("revenue").is_null() | ~pl.col("revenue").is_finite()).fill_null(True)
    quarterly = []
    for q, (lo, hi) in enumerate(QUARTERS):
        rows = (source.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
                .join(bands.lazy(), on="store", how="left")
                .join(online.lazy(), on=["store", "day", "pos", "deal"], how="left")
                .with_columns(size=pl.col("size").fill_null(3), slot=_slot(), online=pl.col("online").fill_null(False),
                              valid_item=~bad_item, valid_y=~bad_y))
        good = pl.col("valid_y")
        # Collapse duplicate lines of one item inside one receipt before basket totals.
        lines = rows.group_by("receipt", "item", "day", "store", "size", "slot", "online", "valid_item").agg(
            rows=pl.len(), bad_y=(~good).sum(),
            units=pl.col("units").filter(good).sum(), revenue=pl.col("revenue").filter(good).sum())
        totals = lines.group_by("receipt").agg(receipt_revenue=pl.col("revenue").sum())
        lines = lines.join(totals, on="receipt", how="left")
        bought = pl.col("units") > 0
        grouped = lines.group_by("item", "day", "size", "slot", "online", "valid_item").agg(
            pl.col("rows", "bad_y", "units", "revenue").sum(),
            receipts=bought.sum(),
            basket_other_revenue=(pl.col("receipt_revenue") - pl.col("revenue")).filter(bought).sum(),
            stores=pl.col("store").filter(bought).drop_nulls().n_unique(),
        )
        grouped.collect(engine="streaming").write_parquet(paths[q])
        stats = pl.scan_parquet(paths[q]).select(
            rows=pl.col("rows").sum(), units=pl.col("units").sum(), revenue=pl.col("revenue").sum(),
            online_rows=pl.col("rows").filter("online").sum()).collect().row(0, named=True)
        quarterly.append({"quarter": q + 1, **stats})
        print(f"extended quarter {q + 1}: {stats['rows']:,} rows", flush=True)
    raw = reference["raw"]
    assert sum(q["rows"] for q in quarterly) == raw["rows"]
    if raw["invalid_y"] == 0:
        assert abs(sum(q["units"] for q in quarterly) - raw["units"]) <= .1
        assert abs(sum(q["revenue"] for q in quarterly) - raw["revenue"]) <= .1
    result = {"input": stamp, "quarterly": quarterly, "traffic_cutoffs": cuts,
              "b3_keys": online.height}
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(manifest)
    return paths, result
