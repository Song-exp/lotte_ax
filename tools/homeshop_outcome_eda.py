"""Describe final-round broadcasting outcomes and the linked order sample (stage 3)."""

import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed/homeshop"
RAW = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터/data"
c = pl.col


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def lag_stats(events, window):
    days = events["elapsed_days"]
    if days.is_empty():
        return {"events": 0}
    return {
        "events": events.height,
        **{f"p{pct}": days.quantile(pct / 100, interpolation="higher") for pct in (50, 90, 95, 99)},
        "maximum": days.max(),
        "within_window_share": (days <= window).mean(),
    }


def refund_window(sample):
    events = sample.filter(c("ORD_STAT_CODE").is_in(["RT", "CN"])).with_columns(
        ((c("CNCL_DT") - c("ORD_DT")).dt.total_milliseconds() / 86400000).alias("elapsed_days")
    )
    if events["elapsed_days"].null_count() or events["elapsed_days"].min() < 0:
        raise ValueError("Missing or negative order-to-refund duration")
    cutoff = events["CNCL_DT"].max()
    start_validation = datetime(cutoff.year, 1, 1)
    # A long gap from the last refund date avoids calibrating on the final weeks.
    end_validation = cutoff - timedelta(days=60)
    training = events.filter(c("ORD_DT") < start_validation)
    validation = events.filter(c("ORD_DT").is_between(start_validation, end_validation))
    report = {
        "cutoff": cutoff,
        "cutoff_definition": "마지막 관측 환불 처리시각(KST). 원천 추출의 실제 종료시각은 별도 제공되지 않았다.",
        "method": "마지막 관측 연도 이전 주문의 최종 RT·CN별 환불 처리 경과시간 p95(상위 관측값)를 일 단위 올림. 그 연도 중 마지막 환불보다 최소 60일 전 주문으로 별도 검증.",
        "validation_order_start": start_validation,
        "validation_order_end": end_validation,
        "events_at_exact_cutoff": events.filter(c("CNCL_DT") == cutoff).height,
        "training": {},
        "validation": {},
        "all_recorded": {},
    }
    for status in ("RT", "CN"):
        train = training.filter(c("ORD_STAT_CODE") == status)
        days = math.ceil(train["elapsed_days"].quantile(0.95, interpolation="higher"))
        report["days" if status == "RT" else "cancel_days"] = days
        for label, frame in [("training", training), ("validation", validation), ("all_recorded", events)]:
            report[label][status] = lag_stats(frame.filter(c("ORD_STAT_CODE") == status), days)
    report["tv_sample_return_validation"] = lag_stats(
        validation.filter((c("ORD_STAT_CODE") == "RT") & c("CHANNEL").is_in(["LIVE", "ONETV"])), report["days"]
    )
    report["returns_at_exact_cutoff"] = events.filter((c("CNCL_DT") == cutoff) & (c("ORD_STAT_CODE") == "RT")).height
    return report


def return_stats(frame):
    session_rates = frame.filter(c("eligible_orders") > 0)["session_rate"]
    product_totals = frame.group_by("GOODS_CODE").agg(c("eligible_orders", "RETURNED_COUNT").sum())
    product_rates = product_totals.filter(c("eligible_orders") > 0).select(
        c("RETURNED_COUNT") / c("eligible_orders")
    ).to_series()
    gross = frame["ORDER_COUNT"].sum()
    cancels = frame["CANCELLED_COUNT"].sum()
    returned = frame["RETURNED_COUNT"].sum()
    eligible = gross - cancels
    result = {
        "broadcasts": frame.height, "orders": gross, "cancels": cancels, "returns": returned,
        "eligible_orders": eligible, "zero_denominator": frame.height - len(session_rates),
        "products": len(product_totals), "products_with_eligible_orders": len(product_rates),
        "cancel_rate": ratio(cancels, gross), "return_rate": ratio(returned, eligible),
    }
    for unit, rates in [("session", session_rates), ("product", product_rates)]:
        for p in (25, 50, 75):
            result[f"{unit}_rate_p{p}"] = rates.quantile(p / 100, interpolation="linear")
    return result


def grouped_return_stats(frame, key):
    return [{key: name, **return_stats(part)} for (name,), part in frame.sort(key).group_by(key, maintain_order=True)]


def coverage(frame, group):
    # A returned zero-order or zero-exposure session is a real source row.
    out = frame.group_by(group).agg(
        pl.len().alias("broadcasts"), c("ORDER_COUNT").sum().alias("orders"),
        c("sample_orders").sum(), (c("sample_orders") == 0).sum().alias("zero_sample_broadcasts"),
        ((c("sample_orders") == 0) & (c("ORDER_COUNT") > 0)).sum().alias("positive_orders_zero_sample"),
        (c("ORDER_COUNT") == 0).sum().alias("zero_order_broadcasts"),
        (c("VIEWER_CNT") <= 0).sum().alias("zero_exposure_broadcasts"),
        c("VIEWER_CNT").sum().alias("viewers"),
        c("ORDER_COUNT").filter(c("VIEWER_CNT") > 0).sum().alias("orders_with_exposure"),
    )
    return out.with_columns(pl.when(c("viewers") > 0).then(c("orders_with_exposure") / c("viewers"))
                            .alias("order_per_viewer")).sort(group).to_dicts()


def sample_report(sample, traffic):
    known_ages = [str(x) for x in range(10, 90, 10)]
    paths = ["AP", "WB", "AR", "CC"]
    card = c("SETL_DIV_CODE") == "CD"
    age_stats = sample.group_by("AGEB_CODE").agg(
        pl.len().alias("orders"), card.sum().alias("card_orders"),
        c("CUST_NO").n_unique().alias("buyers"),
        ((c("CARD_DC_AMT") > 0) & card).sum().alias("discounted_orders"),
    ).with_columns((c("card_orders") / c("orders")).alias("card_order_share"),
                   pl.when(c("card_orders") > 0).then(c("discounted_orders") / c("card_orders"))
                   .alias("discounted_share_of_card_orders"))
    sample_channel = sample.group_by("CHANNEL").agg(
        pl.len().alias("orders"), c("CUST_NO").n_unique().alias("buyers"),
        c("AGEB_CODE").null_count().alias("missing_age"), c("ORD_ACPT_PATH_CODE").null_count().alias("missing_path"),
        (~c("AGEB_CODE").is_in(known_ages)).sum().alias("unknown_nonnull_age"),
        (~c("ORD_ACPT_PATH_CODE").is_in(paths)).sum().alias("unknown_nonnull_path"),
        card.sum().alias("card_orders"), (c("CARD_DC_AMT") > 0).sum().alias("discounted_orders"),
    )
    online = traffic.group_by("CHANNEL").agg(pl.len().alias("day_category_rows"), c("SESSION_CNT").sum().alias("sessions"))
    online = online.join(sample_channel.select("CHANNEL", "orders"), on="CHANNEL", validate="1:1").rename(
        {"orders": "sample_orders"}
    )
    return {
        "scope": "4채널 주문 표본. 연령은 자료 종료 시점이며 카드 비중 분모는 연령대별 표본 주문(취소·반품 포함). 청구할인액은 정상 완료 결제에 기록된다.",
        "by_channel": sample_channel.sort("CHANNEL").to_dicts(),
        "by_age_card": age_stats.sort("AGEB_CODE").to_dicts(),
        "by_channel_age_payment": sample.group_by("CHANNEL", "AGEB_CODE", "SETL_DIV_CODE").len("orders")
            .sort("CHANNEL", "AGEB_CODE", "SETL_DIV_CODE").to_dicts(),
        "by_channel_path": sample.group_by("CHANNEL", "ORD_ACPT_PATH_CODE").len("orders")
            .sort("CHANNEL", "ORD_ACPT_PATH_CODE").to_dicts(),
        "online": online.sort("CHANNEL").to_dicts(),
        "online_definition": "일자×채널×상품중분류의 전체 방문 세션 합계. 주문 분자는 표본뿐이므로 온라인 전수 구매전환율은 미정. 연령별·접수경로별 노출 분모도 미제공.",
    }


def analyze(processed, raw):
    broadcast = pl.read_parquet(processed / "stage2_broadcast_panel.parquet", columns=[
        "BD_PRGM_ID", "BD_START_DT", "BD_END_DT", "CHANNEL", "GOODS_CODE", "CATEGORY_NM", "VIEWER_CNT",
        "ORDER_COUNT", "CANCELLED_COUNT", "RETURNED_COUNT", "return_observed",
    ])
    sample = pl.read_parquet(processed / "stage2_order_sample.parquet", columns=[
        "ORD_NO", "ORD_DT", "ORD_STAT_CODE", "CNCL_DT", "CHANNEL", "BD_PRGM_ID",
        "CUST_NO", "AGEB_CODE", "ORD_ACPT_PATH_CODE", "SETL_DIV_CODE", "CARD_DC_AMT",
    ])
    traffic = pl.read_parquet(raw / "online_daily_traffic.parquet", columns=["CHANNEL", "SESSION_CNT"])
    window = refund_window(sample)
    boundary = window["cutoff"] - timedelta(days=window["days"])
    tv = sample.filter(c("CHANNEL").is_in(["LIVE", "ONETV"]))
    with_sample = broadcast.join(tv.group_by("BD_PRGM_ID").len("sample_orders"), on="BD_PRGM_ID",
                                 how="left", validate="1:1").with_columns(c("sample_orders").fill_null(0))
    if with_sample["sample_orders"].sum() != tv.height or with_sample.filter(c("sample_orders") > c("ORDER_COUNT")).height:
        raise ValueError("Broadcast sample counts do not reconcile with the two broadcast channels")
    sessions = with_sample.with_columns(
        (c("ORDER_COUNT") - c("CANCELLED_COUNT")).alias("eligible_orders"),
        (c("BD_END_DT") <= boundary).alias("observed"),
        (c("BD_END_DT") - c("BD_START_DT")).dt.total_minutes().alias("duration_minutes"),
        c("BD_START_DT").dt.year().alias("year")
    ).with_columns(pl.when(c("eligible_orders") > 0).then(c("RETURNED_COUNT") / c("eligible_orders"))
                   .alias("session_rate"))
    if not sessions["observed"].equals(sessions["return_observed"]):
        raise ValueError("The stage 2 flag and the recalculated refund window disagree")
    mature = sessions.filter(c("observed"))
    recent = sessions.filter(~c("observed"))
    window.update(last_eligible_end=boundary, mature_broadcasts=mature.height, recent_broadcasts=recent.height,
                  recent_orders=recent["ORDER_COUNT"].sum(), recent_recorded_returns=recent["RETURNED_COUNT"].sum(),
                  recent_sample_orders=sample.filter(c("ORD_DT") > boundary).height)
    return {
        "refund_window": window,
        "broadcast_return": {
            "definition": "회차 귀속 전체 자료. 반품률=총반품/취소 제외 총주문. 집단 전체 비율은 주문 수로 가중하며 회차·상품 분위수는 각 단위의 비율에 동일 가중. 분모 0인 단위는 분위수에서 제외.",
            "all": return_stats(sessions), "mature": return_stats(mature), "recent": return_stats(recent),
            "by_category_mature": grouped_return_stats(mature, "CATEGORY_NM"),
            "by_channel_mature": grouped_return_stats(mature, "CHANNEL"),
            "by_year_all": grouped_return_stats(sessions, "year"),
        },
        "broadcast_coverage": coverage(sessions, ["CHANNEL"]),
        "coverage_by_duration": coverage(sessions, ["CHANNEL", "duration_minutes"]),
        "broadcast_conversion_definition": "전수 주문 건수 / 총 시청 노출. 시청 노출이 양수인 회차의 합계 기준. 개인별 구매 확률이나 순시청자 기준 비율과 구별한다.",
        "sample": sample_report(sample, traffic),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=PROCESSED / "stage3_outcomes.json")
    args = parser.parse_args()
    report = analyze(args.processed, args.raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False,
                                     default=lambda value: value.isoformat()) + "\n", encoding="utf-8")
    print(f"Outcome EDA written to {args.output}")


if __name__ == "__main__":
    main()
