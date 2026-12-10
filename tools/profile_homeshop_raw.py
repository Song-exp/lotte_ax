"""Profile the final-round home shopping files at their published grains."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
DEFAULT_OUTPUT = ROOT / "data/processed/homeshop/stage0_profile.json"


def inventory(source):
    """Check every partition against the supplier's two data dictionaries."""
    with (source / "컬럼_사전.csv").open(encoding="utf-8-sig", newline="") as handle:
        columns = {}
        for row in csv.DictReader(handle):
            columns.setdefault(row["TABLE"], {})[row["COLUMN"]] = row["PARQUET_TYPE"]
    with (source / "테이블_목록.csv").open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))

    files_seen = set()
    tables = {}
    for row in manifest:
        name = row["TABLE"]
        files = {}
        for path in sorted(source.glob(row["LOCATION"])):
            parquet = pq.ParquetFile(path)
            schema = {field.name: str(field.type) for field in parquet.schema_arrow}
            if schema != columns[name] or path in files_seen:
                raise ValueError(f"Check schema or duplicate manifest entry: {path}")
            files_seen.add(path)
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            files[path.relative_to(source).as_posix()] = {
                "rows": parquet.metadata.num_rows, "bytes": path.stat().st_size, "sha256": digest,
            }
        actual = (len(files), sum(file["rows"] for file in files.values()), len(columns[name]))
        if actual != tuple(int(row[k]) for k in ("FILES", "ROWS", "COLUMNS")):
            raise ValueError(f"Manifest mismatch for {name}: {actual}")
        tables[name] = dict(files=files, rows=actual[1], columns=actual[2],
                            key=row["PRIMARY_KEY"], coverage=row["COVERAGE"])
    if files_seen != set((source / "data").rglob("*.parquet")):
        raise ValueError("The set of Parquet files differs from the manifest")
    return tables


def profile(source):
    tables = inventory(source)

    def read(name, *columns):
        return pl.read_parquet(source / "data" / f"{name}.parquet", columns=list(columns))

    orders = read("orders/*", "ORD_DT", "ORD_NO", "CUST_NO", "GOODS_CODE", "CHANNEL", "ORD_STAT_CODE")
    broadcasts = read("broadcasts", "BD_PRGM_ID", "CHANNEL", "BD_DATE", "ELIGIBLE_PROMO_CODE")
    results = read("broadcast_results", "BD_PRGM_ID", "ORDER_COUNT", "CANCELLED_COUNT",
                   "RETURNED_COUNT", "ORD_AMT", "NET_SALE_AMT", "CONTB_PRFT_AMT", "CARD_RQT_DC_AMT")
    result_rows = results.join(broadcasts, on="BD_PRGM_ID", how="left", validate="1:1")
    if result_rows["CHANNEL"].null_count():
        raise ValueError("Broadcast result without a scheduled channel")
    missing = broadcasts.join(results, on="BD_PRGM_ID", how="anti")
    payments = read("order_payments/*", "SETL_STAT_CODE", "CNCL_DT")
    products = read("products", "ENTP_CODE", "CATEGORY_NM")
    campaigns = read("promotion_benefits", "PROMO_TYPE_CODE", "PROMO_CODE")
    types = read("promotion_types", "PROMO_TYPE_CODE", "PROMO_TYPE_NM")
    # This release records one registered benefit type per campaign. Fail if that changes.
    result_offers = result_rows.join(campaigns, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE",
                                     how="left", validate="m:1")
    if result_offers.filter(pl.col("ELIGIBLE_PROMO_CODE").is_not_null()
                            & pl.col("PROMO_TYPE_CODE").is_null()).height:
        raise ValueError("Eligible broadcast campaign without a registered benefit")
    return {
        "tables": tables,
        "timezone": "Asia/Seoul",
        "currency": "KRW",
        "sample_order_period": [orders["ORD_DT"].min(), orders["ORD_DT"].max()],
        "sample_order_ids": orders["ORD_NO"].n_unique(),
        "sample_buyers": orders["CUST_NO"].n_unique(),
        "sample_products": orders["GOODS_CODE"].n_unique(),
        "sample_orders_by_channel_status": orders.group_by("CHANNEL", "ORD_STAT_CODE").len()
            .sort("CHANNEL", "ORD_STAT_CODE").to_dicts(),
        "sample_refund_times": payments.filter(pl.col("CNCL_DT").is_not_null())
            .group_by("SETL_STAT_CODE").agg(pl.len(), pl.col("CNCL_DT").min().alias("first"),
                                            pl.col("CNCL_DT").max().alias("last"))
            .sort("SETL_STAT_CODE").to_dicts(),
        "scheduled_products": read("broadcast_products", "GOODS_CODE")["GOODS_CODE"].n_unique(),
        "schedules_without_results": missing.group_by("CHANNEL").agg(
            pl.len(), pl.col("BD_DATE").min().alias("first"), pl.col("BD_DATE").max().alias("last")
        ).sort("CHANNEL").to_dicts(),
        "full_broadcast_by_channel": result_rows.group_by("CHANNEL").agg(
            pl.len().alias("programs"), pl.col("BD_DATE").min().alias("first"),
            pl.col("BD_DATE").max().alias("last"),
            pl.col("ORDER_COUNT", "CANCELLED_COUNT", "RETURNED_COUNT", "ORD_AMT",
                   "NET_SALE_AMT", "CONTB_PRFT_AMT").sum()
        ).sort("CHANNEL").to_dicts(),
        "product_categories": products.group_by("CATEGORY_NM").len().sort("CATEGORY_NM").to_dicts(),
        "product_suppliers": products["ENTP_CODE"].n_unique(),
        "observed_card_discounts_by_registered_benefit": result_offers.group_by("PROMO_TYPE_CODE")
            .agg(pl.len().alias("broadcasts"),
                 (pl.col("CARD_RQT_DC_AMT") > 0).sum().alias("broadcasts_with_card_discount"))
            .sort("PROMO_TYPE_CODE").to_dicts(),
        "eligible_campaigns_by_type": campaigns.join(types, on="PROMO_TYPE_CODE", validate="m:1")
            .group_by("PROMO_TYPE_NM").agg(pl.col("PROMO_CODE").n_unique().alias("campaigns"))
            .sort("PROMO_TYPE_NM").to_dicts(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = profile(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, default=str, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"{len(report['tables'])} tables, {report['sample_order_ids']:,} sample orders -> {args.output}")
