"""Compute strict pre-order flow for sampled orders directly attributed to TV broadcasts."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
PROGRAM = "BD_PRGM_ID"
TIME_KEY = [PROGRAM, "ORD_DT"]
DIRECT_CHANNELS = ["LIVE", "ONETV"]
c = pl.col


def build_flow(sample, panel):
    direct = sample.filter(c("CHANNEL").is_in(DIRECT_CHANNELS)).select(
        "ORD_NO", PROGRAM, "CHANNEL", "ORD_DT"
    )
    bounds = panel.select(PROGRAM, "CHANNEL", "LIVE_YN", "BD_START_DT", "BD_END_DT")
    orders = direct.join(bounds, on=[PROGRAM, "CHANNEL"], how="left", validate="m:1")
    if (orders["ORD_NO"].null_count() or orders["ORD_NO"].n_unique() != orders.height or
            orders.filter(pl.any_horizontal(pl.all().is_null()) |
                          (c("ORD_DT") < c("BD_START_DT")) | (c("ORD_DT") >= c("BD_END_DT"))).height):
        raise ValueError("Direct orders must have unique IDs and fall inside the correct channel and broadcast")

    # Compute once per observed timestamp. All simultaneous orders see identical prior history.
    buckets = orders.group_by(TIME_KEY).agg(
        pl.len().cast(pl.Int64).alias("count_at_time"), c("BD_START_DT").first()
    ).sort(TIME_KEY)
    count = c("count_at_time")
    buckets = buckets.with_columns(
        elapsed_seconds=(c("ORD_DT") - c("BD_START_DT")).dt.total_milliseconds() / 1000,
        prior_sample_orders=count.cum_sum().over(PROGRAM) - count,
        last_5=count.rolling_sum_by("ORD_DT", "5m", closed="left").over(PROGRAM).fill_null(0),
        last_10=count.rolling_sum_by("ORD_DT", "10m", closed="left").over(PROGRAM).fill_null(0),
    ).with_columns(
        sample_orders_last_5m=pl.when(c("elapsed_seconds") >= 300).then(c("last_5")),
        sample_orders_previous_5m=pl.when(c("elapsed_seconds") >= 600).then(c("last_10") - c("last_5")),
    )
    previous = c("sample_orders_previous_5m")
    change = c("sample_orders_last_5m") - previous
    histories = buckets.with_columns(
        sample_rate_change_per_minute=change / 5,
        sample_rate_change_fraction=pl.when(previous > 0).then(change / previous),
    ).drop("count_at_time", "BD_START_DT", "last_5", "last_10")
    return orders.drop("BD_START_DT", "BD_END_DT").join(
        histories, on=TIME_KEY, validate="m:1"
    ).sort(PROGRAM, "ORD_DT", "ORD_NO")


def summarize(flow):
    aggregations = [
        pl.len().alias("orders"), c(PROGRAM).n_unique().alias("broadcasts"),
        (c("prior_sample_orders") == 0).sum().alias("no_earlier_sampled_order"),
        c("sample_orders_last_5m").count().alias("complete_last_5m"),
        c("sample_orders_previous_5m").count().alias("two_complete_windows"),
        (c("sample_orders_previous_5m") == 0).sum().alias("complete_but_previous_empty"),
        ((c("sample_orders_previous_5m") == 0) & (c("sample_orders_last_5m") > 0))
        .sum().alias("zero_to_positive"),
        c("sample_rate_change_fraction").count().alias("defined_fraction"),
        (c("sample_rate_change_per_minute") > 0).sum().alias("rate_increased"),
        (c("sample_rate_change_per_minute") == 0).sum().alias("rate_unchanged"),
        (c("sample_rate_change_per_minute") < 0).sum().alias("rate_decreased"),
    ]
    tied = flow.group_by(TIME_KEY).len().filter(c("len") > 1)
    return {
        "population": "LIVE·ONETV 직접 귀속 주문 표본. 최종 상태와 무관하게 최초 접수 총주문을 센다. "
                      "현재 주문과 같은 시각의 모든 주문이 제외된다. 시각은 KST.",
        "definitions": {
            "elapsed_seconds": "방송 시작과 해당 주문 시각 t 사이의 초.",
            "prior_sample_orders": "해당 방송에서 시작 이상 t 미만에 관측된 표본 주문 수.",
            "sample_orders_last_5m": "[t−5분, t)의 표본 주문 수. 방송 시작 후 5분 미만이면 미정.",
            "sample_orders_previous_5m": "[t−10분, t−5분)의 표본 주문 수. 방송 시작 후 10분 미만이면 미정.",
            "sample_rate_change_per_minute": "(최근 5분 주문 수 − 이전 5분 주문 수) / 5. 단위는 건/분.",
            "sample_rate_change_fraction": "(최근 5분 주문 수 − 이전 5분 주문 수) / 이전 5분 주문 수. "
                                           "두 창이 완성되고 이전 창에 주문이 있을 때만 산출. 소수 비율.",
        },
        "all": flow.select(aggregations).row(0, named=True),
        "live_airings": flow.filter(c("LIVE_YN") == "Y").select(aggregations).row(0, named=True),
        "by_channel": flow.group_by("CHANNEL").agg(aggregations).sort("CHANNEL").to_dicts(),
        "tied_timestamps": tied.height,
        "orders_at_tied_timestamps": tied["len"].sum(),
        "observed_at_elapsed_5m": flow.filter(c("elapsed_seconds") == 300).height,
        "observed_at_elapsed_10m": flow.filter(c("elapsed_seconds") == 600).height,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=DATA / "stage2_order_sample.parquet")
    parser.add_argument("--panel", type=Path, default=DATA / "stage2_broadcast_panel.parquet")
    parser.add_argument("--output", type=Path, default=DATA / "stage3_order_flow.parquet")
    args = parser.parse_args()
    sample = pl.read_parquet(args.sample, columns=["ORD_NO", PROGRAM, "CHANNEL", "ORD_DT"])
    panel = pl.read_parquet(args.panel, columns=[PROGRAM, "CHANNEL", "LIVE_YN", "BD_START_DT", "BD_END_DT"])
    flow = build_flow(sample, panel)
    report = summarize(flow)
    report["excluded_online_sample_orders"] = sample.height - flow.height
    report["inputs"] = {}
    for key, path in (("sample", args.sample), ("panel", args.panel)):
        with path.open("rb") as handle:
            report["inputs"][key] = {"file": path.name, "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / args.output.name
        staged_json = staged.with_suffix(".json")
        flow.write_parquet(staged)
        staged_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
        staged.replace(args.output)
        staged_json.replace(args.output.with_suffix(".json"))
    print(f"{flow.height:,} direct sampled orders across {report['all']['broadcasts']:,} broadcasts; "
          f"{report['all']['two_complete_windows']:,} orders with two complete windows.")


if __name__ == "__main__":
    main()
