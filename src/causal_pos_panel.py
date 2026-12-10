"""Reconcile the full POS extract and prepare daily outcomes for notebook 06."""

from pathlib import Path
import hashlib
import json

import polars as pl


def input_stamp(path):
    stat = path.stat()
    return {"file": path.name, "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def _pos_scan(path):
    return pl.scan_parquet(path).select(
        day=pl.col("영업일자"),
        item=pl.col("상품코드").str.strip_chars().str.zfill(6),
        store=pl.col("점포코드"),
        hour=pl.col("판매시간대"),
        pos=pl.col("POS번호"),
        receipt=pl.col("거래번호"),
        units=pl.col("매출수량").cast(pl.Float64),
        revenue=pl.col("매출금액").cast(pl.Float64),
    )


def build_pos_panel(root, *, refresh=False):
    root = Path(root)
    path, = (root / "data/raw_convenience").glob("pos_data*.parquet")
    cache = root / "data/processed/causal_experiment"
    cache.mkdir(parents=True, exist_ok=True)
    stamp = input_stamp(path)
    stamp["panel_code"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = cache / "pos_manifest.json"
    daily_paths = [cache / f"pos_q{q}.parquet" for q in range(1, 5)]
    if not refresh and manifest.exists() and all(p.exists() for p in daily_paths):
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["input"] == stamp:
            return daily_paths, saved

    source = _pos_scan(path)
    bad_item = pl.col("item").is_null() | (pl.col("item") == "000000")
    bad_y = (
        pl.col("units").is_null() | ~pl.col("units").is_finite()
        | pl.col("revenue").is_null() | ~pl.col("revenue").is_finite()
    ).fill_null(True)
    expected = set(
        pl.date_range(pl.date(2025, 1, 1), pl.date(2025, 12, 31), eager=True)
        .dt.strftime("%Y%m%d").cast(pl.Int32).to_list()
    )
    raw_summary = source.select(
        rows=pl.len(), stores=pl.col("store").drop_nulls().n_unique(),
        sku=pl.col("item").filter(~bad_item).n_unique(),
        missing_store=pl.col("store").is_null().sum(),
        invalid_item=bad_item.sum(), invalid_y=bad_y.sum(),
        negative_quantity=(pl.col("units") < 0).sum(),
        invalid_hour=(~pl.col("hour").is_between(0, 23)).fill_null(True).sum(),
        units=pl.col("units").filter(pl.col("units").is_finite()).sum(),
        revenue=pl.col("revenue").filter(pl.col("revenue").is_finite()).sum(),
        days=pl.col("day").unique().implode(),
    ).collect(engine="streaming").row(0, named=True)
    raw_summary["days"] = sorted(d for d in raw_summary["days"] if d is not None)
    if set(raw_summary["days"]) != expected:
        raise ValueError("POS date coverage differs from the configured 2025 calendar.")

    # Freeze store bands before the first eligible February onset. Average by observed
    # January days so stores with a partial January are not labelled by month totals.
    january = (
        source.filter(pl.col("day").is_between(20250101, 20250131), pl.col("store").is_not_null())
        .group_by("store", "day")
        .agg(receipts=pl.struct("pos", "receipt").filter(
            pl.col("pos").is_not_null() & pl.col("receipt").is_not_null()
        ).n_unique())
        .group_by("store")
        .agg(observed_days=pl.len(), traffic=pl.col("receipts").mean())
        .filter(pl.col("observed_days") >= 14, pl.col("traffic") > 0)
        .collect(engine="streaming")
    )
    cuts = january.select(pl.col("traffic").quantile(1 / 3).alias("low"),
                          pl.col("traffic").quantile(2 / 3).alias("high")).row(0)
    bands = january.select(
        "store", size=pl.when(pl.col("traffic") <= cuts[0]).then(pl.lit(0, pl.Int8))
        .when(pl.col("traffic") <= cuts[1]).then(pl.lit(1, pl.Int8)).otherwise(pl.lit(2, pl.Int8))
    )
    print(f"POS raw rows {raw_summary['rows']:,}; January store bands ready", flush=True)
    slot = (
        pl.when(pl.col("hour").is_between(6, 10)).then(pl.lit(0, pl.Int8))
        .when(pl.col("hour").is_between(11, 15)).then(pl.lit(1, pl.Int8))
        .when(pl.col("hour").is_between(16, 21)).then(pl.lit(2, pl.Int8))
        .when(pl.col("hour").is_between(0, 23)).then(pl.lit(3, pl.Int8))
        .otherwise(pl.lit(4, pl.Int8))
    )
    quarterly = []
    for q, (lo, hi) in enumerate(zip(
        [20250101, 20250401, 20250701, 20251001],
        [20250401, 20250701, 20251001, 20260101],
    )):
        raw_quarter = source.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
        marked = raw_quarter.join(bands.lazy(), on="store", how="left").with_columns(
            size=pl.col("size").fill_null(3), slot=slot,
            valid_item=~bad_item, valid_y=~bad_y,
        )
        # Count all source rows inside the grouped panel, including key/value exceptions.
        # Missing outcome groups become NaN at analysis time instead of presumed zero.
        grouped = marked.group_by("item", "day", "size", "slot", "valid_item").agg(
            rows=pl.len(), bad_y=(~pl.col("valid_y")).sum(),
            units=pl.col("units").filter(pl.col("valid_y")).sum(),
            revenue=pl.col("revenue").filter(pl.col("valid_y")).sum(),
            stores=pl.col("store").filter(pl.col("units") > 0).drop_nulls().n_unique(),
        )
        grouped.sink_parquet(daily_paths[q], engine="streaming")
        stats = pl.scan_parquet(daily_paths[q]).select(
            rows=pl.col("rows").sum(), groups=pl.len(),
            invalid_item=pl.col("rows").filter(~pl.col("valid_item")).sum(),
            invalid_y=pl.col("bad_y").sum(),
            units=pl.col("units").sum(), revenue=pl.col("revenue").sum(),
        ).collect().row(0, named=True)
        quarterly.append({"quarter": q + 1, **stats})
        print(f"POS quarter {q + 1}: {stats['rows']:,} rows reconciled", flush=True)
    assert sum(q["rows"] for q in quarterly) == raw_summary["rows"]
    for key in ("invalid_item", "invalid_y"):
        assert sum(q[key] for q in quarterly) == raw_summary[key]
    if raw_summary["invalid_y"] == 0:
        for key in ("units", "revenue"):
            assert abs(sum(q[key] for q in quarterly) - raw_summary[key]) <= 0.1
    result = {
        "input": stamp, "raw": raw_summary, "quarterly": quarterly,
        "traffic_cutoffs": list(cuts),
        "store_bands": bands.group_by("size").len().sort("size").to_dicts(),
    }
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(manifest)
    return daily_paths, result
