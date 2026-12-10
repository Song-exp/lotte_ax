"""Build the Stage 2 broadcast population and the separate order sample."""

import argparse
import csv
import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
DEFAULT_OUTPUT = ROOT / "data/processed/homeshop"
PROGRAM = "BD_PRGM_ID"
ORDER_KEY = ["ORD_NO", "ORD_GOODS_SEQ", "ORD_GOODS_DTL_SEQ", "ORD_GOODS_DELY_SEQ"]
SERIES = ["GOODS_CODE", "CHANNEL"]
BENEFITS = {"DC": "coupon", "PT": "points", "GF": "gift"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(source, name):
    path = source / "data" / name
    return pl.read_parquet(path / "*.parquet" if path.is_dir() else path.with_suffix(".parquet"))


def rate(numerator, denominator):
    return pl.when(denominator > 0).then(numerator / denominator)


def build_orders(source):
    orders = read(source, "orders")
    customers = read(source, "customers")
    payments = read(source, "order_payments").drop("CUST_NO")
    uses = read(source, "order_promotions").sort([*ORDER_KEY, "PROMO_APLC_SEQ"]).group_by(ORDER_KEY).agg(
        pl.len().alias("used_benefit_count"),
        pl.col("PROMO_TYPE_CODE").alias("used_benefit_types"),
        pl.col("PROMO_CODE").alias("used_campaign_codes"),
    )
    gifts = read(source, "order_gifts").group_by(ORDER_KEY).agg(
        pl.col("CQTY").sum().alias("issued_gift_quantity"),
        pl.col("GIFT_CODE").alias("issued_gift_codes"),
    )
    return (
        orders.join(customers, on="CUST_NO", validate="m:1")
        .join(payments, on="ORD_NO", validate="1:1")
        .join(uses, on=ORDER_KEY, how="left", validate="1:1")
        .join(gifts, on=ORDER_KEY, how="left", validate="1:1")
        .with_columns(
            pl.col("used_benefit_count", "issued_gift_quantity").fill_null(0),
            pl.col("used_benefit_types", "used_campaign_codes", "issued_gift_codes").fill_null([]),
            first_sample_order=pl.col("ORD_NO").cum_count().over(
                "CUST_NO", order_by=["ORD_DT", "ORD_NO"]) == 1,
            refund_lag_days=(pl.col("CNCL_DT") - pl.col("ORD_DT")).dt.total_seconds() / 86400,
        )
    )


def refund_window(sample):
    # CNCL_DT dates the monetary refund; physical receipt has no timestamp.
    cutoff = sample["CNCL_DT"].max()
    returned = sample.filter(pl.col("ORD_STAT_CODE") == "RT")
    prior_years = returned.filter(pl.col("ORD_DT").dt.year() < cutoff.year)
    p95 = prior_years["refund_lag_days"].quantile(.95, interpolation="higher")
    if p95 is None:
        raise ValueError("No observed return processing times")
    earlier = returned.filter(pl.col("ORD_DT") <= cutoff - timedelta(days=30))
    return {
        "cutoff": cutoff, "sample_returns": returned.height,
        "historical_p95_days": p95, "window_days": math.ceil(p95),
        "calibration_through_year": cutoff.year - 1, "calibration_sample_returns": prior_years.height,
        "p95_with_at_least_30_days_followup": earlier["refund_lag_days"].quantile(.95, interpolation="higher"),
        "returns_with_at_least_30_days_followup": earlier.height,
        "interpretation": "마지막 연도 이전 4개 채널 표본 RT 주문에서 환불까지 경과일의 경험적 95% 분위수를 일 단위 올림. "
                          "return_observed는 이 기간만큼 추적 가능했음을 뜻한다. 물류 반품 완료 표시는 아니다.",
    }


def build_broadcasts(source, window):
    broadcasts = read(source, "broadcasts").select(
        PROGRAM, "BD_DATE", "BD_START_DT", "BD_END_DT", "CHANNEL", "LIVE_YN", "PRGM_TYPE_CODE",
        "ELIGIBLE_PROMO_CODE", "MAIN_TMSL_YN", "PSAL_GOAL_AMT", "VIEWER_CNT")
    lineup = read(source, "broadcast_products").select(
        PROGRAM, "GOODS_CODE", "SALE_EXPT_CQTY", "EXPT_CONV_RATE", "EXPT_RUN_MTIME")
    goods = read(source, "products").select("GOODS_CODE", "MGROUP", "CATEGORY_NM", "BASE_PRICE", "ENTP_CODE")
    promos = read(source, "promotion_benefits").select(
        "PROMO_CODE", "PROMO_TYPE_CODE", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "COUPON_DIV_CODE")
    results = read(source, "broadcast_results")
    schedule = (
        broadcasts.join(lineup, on=PROGRAM, validate="1:1")
        .join(goods, on="GOODS_CODE", validate="m:1")
        .join(promos, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
        .join(results, on=PROGRAM, how="left", validate="1:1")
        .sort([*SERIES, "BD_START_DT", PROGRAM])
    )
    if schedule.height != broadcasts.height or schedule.filter(
        pl.col("ELIGIBLE_PROMO_CODE").is_not_null() & pl.col("PROMO_TYPE_CODE").is_null()
    ).height:
        raise ValueError("Scheduled item or registered benefit could not be attached")
    schedule = schedule.with_columns(
        registered_benefit=pl.col("PROMO_TYPE_CODE").replace_strict(BENEFITS).fill_null("none"),
        duration_minutes=(pl.col("BD_END_DT") - pl.col("BD_START_DT")).dt.total_seconds() / 60,
        start_hour=pl.col("BD_START_DT").dt.hour(),
    )
    previous = pl.col("BD_START_DT").shift().over(SERIES)
    # Lag before restricting to broadcasts with results: historical ETV reference schedules
    # have valid timing and registration, but no order count.
    schedule = schedule.with_columns(
        observed_airing_number=pl.col(PROGRAM).cum_count().over(SERIES),
        previous_gap_days=(pl.col("BD_START_DT") - previous).dt.total_seconds() / 86400,
        previous_registered_benefit=pl.col("registered_benefit").shift().over(SERIES),
        previous_order_count=pl.col("ORDER_COUNT").shift().over(SERIES),
    )
    gross = pl.col("ORDER_COUNT")
    non_cancelled = gross - pl.col("CANCELLED_COUNT")
    panel = schedule.filter(gross.is_not_null()).with_columns(
        realized_card_discount=pl.col("CARD_RQT_DC_AMT") > 0,
        orders_net=non_cancelled - pl.col("RETURNED_COUNT"),
        cancel_rate=rate(pl.col("CANCELLED_COUNT"), gross),
        return_rate=rate(pl.col("RETURNED_COUNT"), non_cancelled),
        return_observed=pl.col("BD_END_DT") <= window["cutoff"] - timedelta(days=window["window_days"]),
    ).sort("BD_START_DT", "CHANNEL", PROGRAM)
    return panel, schedule.height - panel.height


def compare_totals(panel, stage1, check_name):
    check = next(item for item in stage1["checks"] if item["check"] == check_name)
    expected = check["observed"]
    measures = [name for name in expected if name != "rows"]
    actual = panel.select(pl.len().alias("rows"), pl.col(measures).cast(pl.Int64).sum()).row(0, named=True)
    if actual != expected or check["status"] != "통과":
        raise ValueError(f"Stage 1 totals mismatch in {check_name}: {actual} vs {expected}")
    return {"stage1": expected, "stage2": actual}


DERIVED = {
    "registered_benefit": ("등록 행사", "회차 시작 시 적격 행사 유형. 쿠폰·적립·사은품·등록 없음. 사전 카드 제공 상태는 미상."),
    "realized_card_discount": ("사후 정산", "방송 전체 실적의 CARD_RQT_DC_AMT가 양수이면 참, 0 이하이면 거짓, "
                               "금액 결측이면 미상. 카드 사전 제공 상태는 별도 자료가 필요하다."),
    "duration_minutes": ("회차 특성", "방송 종료와 시작 시각 간의 분 차이. 계획 길이가 필요한 사전 예측에는 EXPT_RUN_MTIME 사용 여부를 검토."),
    "start_hour": ("방송 시간", "KST 회차 시작 시각의 시간(0~23)."),
    "observed_airing_number": ("편성 이력", "해당 상품·채널의 관측 편성 순번(1부터, 관측 시작 전 편성 미상)."),
    "previous_gap_days": ("편성 이력", "직전 같은 상품·채널 편성과 현재 편성의 시작 시각 차이(소수 일)."),
    "previous_registered_benefit": ("편성 이력", "직전 같은 상품·채널 회차의 등록 행사. 선행 편성이 없을 때 결측."),
    "previous_order_count": ("과거 실적", "직전 같은 상품·채널 회차의 방송 귀속 총주문. 선행 실적 부재 시 결측."),
    "orders_net": ("결과", "총주문 − 취소 − 반품 건수."),
    "cancel_rate": ("결과", "취소 / 총주문. 분모 0은 결측."),
    "return_rate": ("결과", "반품 / (총주문 − 취소). 분모 0은 결측. 비교 시 return_observed로 성숙 회차 선별."),
    "return_observed": ("결과 관측 여부", "최종 환불 관측시각까지 회차 종료 후 환불 지연 관측창이 확보됐는지 표시."),
    "used_benefit_count": ("사후 사용", "주문 복합키로 집계한 실제 혜택 적용 기록 수. 사용 없으면 0."),
    "used_benefit_types": ("사후 사용", "주문에서 실제 적용한 유형 목록. 적용순번 순서."),
    "used_campaign_codes": ("사후 사용", "주문에서 실제 사용한 행사 코드 목록. 유형 목록과 동일 순서."),
    "issued_gift_quantity": ("사후 지급", "해당 표본 주문의 사은품 지급 수량. 회수 여부 미상."),
    "issued_gift_codes": ("사후 지급", "해당 주문의 사은품 지급 코드 목록."),
    "first_sample_order": ("표본 구매 이력", "표본에서 고객별 가장 이른 주문. 동일 시각은 주문번호 순. 회사 전체의 첫 구매 판정은 불가."),
    "refund_lag_days": ("결과", "환불 처리 시각 − 주문 시각(소수 일). CN은 취소 환불, RT는 반품 환불."),
}


def dictionary(source, frame, kind):
    with (source / "컬럼_사전.csv").open(encoding="utf-8-sig", newline="") as handle:
        definitions = {(r["TABLE"], r["COLUMN"]): r["DESCRIPTION_KO"] for r in csv.DictReader(handle)}
    origins = (["broadcasts", "broadcast_products", "products", "promotion_benefits", "broadcast_results"]
               if kind == "broadcast" else ["orders", "customers", "order_payments"])
    roles = {
        "broadcasts": "회차 편성", "broadcast_products": "계획값·결정 시점 확인 필요",
        "products": "상품 특성·조절", "promotion_benefits": "등록 행사",
        "broadcast_results": "사후 실적", "orders": "표본 주문 관측",
        "customers": "회원 기준정보", "order_payments": "사후 결제·환불",
    }
    overrides = {
        "BD_PRGM_ID": "직접 귀속 회차 키", "SOURCE_BD_PRGM_ID": "참조 키·매출 귀속 제외",
        "CHANNEL": "채널 층", "GOODS_CODE": "상품 키", "ELIGIBLE_PROMO_CODE": "등록 행사",
        "PSAL_GOAL_AMT": "계획값·결정 시점 확인 필요", "VIEWER_CNT": "사후 노출·전환 분모",
        "AGEB_CODE": "자료 종료 기준 연령대", "STOP_CUST_YN": "자료 종료 기준 휴면 상태",
    }
    timing = {
        "회차 편성": "편성 기록", "회차 특성": "방송 종료", "등록 행사": "회차·주문 시점의 적격 조건",
        "편성 이력": "해당 방송 시작", "과거 실적": "직전 방송 종료 후", "방송 시간": "해당 방송 시작",
        "계획값·결정 시점 확인 필요": "생성·확정 시각 미제공", "상품 특성·조절": "상품 마스터 기준",
        "표본 구매 이력": "주문 시점까지의 표본", "사후 실적": "방송 종료 및 최종 집계",
        "사후 정산": "방송 종료 후 청구할인 정산 실적 집계 시점",
        "사후 노출·전환 분모": "방송 종료", "결과": "최종 집계·환불 관측 후",
        "결과 관측 여부": "자료 종료", "표본 주문 관측": "주문 또는 최종 상태 확정 후",
        "자료 종료 기준 연령대": "자료 종료", "자료 종료 기준 휴면 상태": "자료 종료",
        "회원 기준정보": "회원 자료 기준", "사후 사용": "혜택 사용 기록", "사후 지급": "지급 기록",
        "사후 결제·환불": "실제 결제·환불 기록",
    }
    result = {}
    for name, dtype in frame.schema.items():
        if name in DERIVED:
            role, description = DERIVED[name]
            origin = "derived"
        else:
            origin = next(table for table in origins if (table, name) in definitions)
            role = overrides.get(name, roles[origin])
            description = definitions[origin, name]
        result[name] = {"type": str(dtype), "source": origin, "role": role, "description": description,
                        "available": timing.get(role, "원천 행 식별 시점")}
    return result


def summary(report):
    full = report["totals"]["broadcast"]["stage2"]
    sample = report["totals"]["sample"]["stage2"]
    window = report["refund_window"]
    rows = [
        "# 홈쇼핑 방송 패널과 주문 표본",
        "",
        f"방송 전체 패널은 대표상품 한 종을 편성한 회차 {full['rows']:,}행, 상품 {report['broadcast_products']:,}종이다. "
        f"주문 상세는 4개 채널의 약 10% 표본 {sample['rows']:,}건, 구매자 {report['sample_customers']:,}명이다. "
        "채널별 집계의 분모를 선택한 뒤 해당 파일을 사용한다. 시각은 한국표준시, 금액은 원이다.",
        "",
        "| 산출물 | 행과 연결 기준 |",
        "| --- | --- |",
        "| [방송 전체](stage2_broadcast_panel.parquet) | 방송 ID가 유일하다. "
        "같은 상품·채널의 관측 차수, 직전 편성 시작과의 간격, 직전 등록 행사와 총주문을 담는다. |",
        "| [주문 표본](stage2_order_sample.parquet) | 주문번호가 유일하다. 주문행 복합키로 "
        "실제 사용 혜택과 지급 사은품을 묶고 결제·회원 정보를 붙였다. ETV 참조 방송 주문은 온라인 매출이다. |",
        "| [열 사전과 합계 대조표](stage2_manifest.json) | 단위별 전체 열의 출처·형·의미·역할·관측 시점, "
        "1단계와 대조한 건수·금액 및 입력 버전을 기록했다. |",
        "",
        "## 회차 분류",
        "",
        "| 회차 등록 행사 | 실적 회차 | 상품 | 실제 카드 청구할인이 발생한 회차 | 원천 대조용 방송 ID |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    labels = {"coupon": "즉시할인 쿠폰", "points": "구매 적립", "gift": "구매 사은품", "none": "등록 행사 없음"}
    for item in report["registered_benefits"]:
        rows.append(f"| {labels[item['registered_benefit']]} | {item['broadcasts']:,} | {item['products']:,} "
                    f"| {item['with_card_discount']:,} | {item['example_program_id']} |")
    rows.extend([
        "",
        f"`realized_card_discount`는 방송 종료 후 정산된 청구할인액으로 판정한다. "
        f"실제 할인액이 양수인 회차는 {sum(item['with_card_discount'] for item in report['registered_benefits']):,}회, "
        f"금액을 알 수 없어 판정이 미상인 회차는 {report['unknown_card_discount_broadcasts']:,}회다.",
        "",
        f"실적 범위 이전의 참조 편성 {report['excluded_reference_schedules']:,}회는 편성 이력에 포함했다. "
        "등록 행사 없음에도 실제 카드 할인이 일어난 회차가 있어 이 항목의 카드 제공 여부는 미상이다.",
        "",
        "## 결과와 관측 기간",
        "",
        f"- 방송 귀속 총주문 {full['ORDER_COUNT']:,}건, 취소 {full['CANCELLED_COUNT']:,}건, 반품 "
        f"{full['RETURNED_COUNT']:,}건, 순주문 {full['ORDER_COUNT'] - full['CANCELLED_COUNT'] - full['RETURNED_COUNT']:,}건이다. "
        "각 회차의 반품률 분모는 취소를 제외한 총주문이다.",
        f"- 반품 추적 기준은 {window['window_days']}일이다. {window['calibration_through_year']}년까지의 4채널 "
        f"RT 주문 표본 {window['calibration_sample_returns']:,}건에서 주문부터 환불까지 95% 경과일은 "
        f"{window['historical_p95_days']:.3f}일이었다. 관측 종료는 {window['cutoff']}이며, "
        f"회차 종료 후 추적 기간이 부족한 {report['broadcasts_without_window']:,}회는 "
        "`return_observed = False`다. 반품률을 비교할 때 이 회차를 제외한다.",
        f"- 전체 회차 중 반품률 분모가 0인 {report['zero_return_denominator']:,}회의 반품률은 결측이다. "
        "취소·반품은 원 주문 회차에 귀속했다. 환불 처리 시각과 실물 반송 시각은 구분한다.",
        "- 회차 실적, 주문 표본, 월 정산은 집계 범위가 다르다. 월 정산은 원천 상품별·협력사별 표에 "
        "보존되며 1단계에서 비교한 공통 수량과 금액 5개를 사용한다.",
        "",
        "프로젝트 루트에서 `.venv/Scripts/python.exe -m src.homeshop_panel`로 재생성한다.",
    ])
    return "\n".join(rows) + "\n"


def run(source, output):
    profile_path = output / "stage0_profile.json"
    integrity_path = output / "stage1_integrity.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    for table in profile["tables"].values():
        for relative, metadata in table["files"].items():
            if digest(source / relative) != metadata["sha256"]:
                raise ValueError(f"Input changed since Stage 0: {relative}")
    sample = build_orders(source)
    window = refund_window(sample)
    panel, excluded = build_broadcasts(source, window)
    if panel[PROGRAM].n_unique() != panel.height or sample["ORD_NO"].n_unique() != sample.height:
        raise ValueError("Unexpected duplicates in Stage 2")
    order_check = sample.with_columns(returns=pl.col("ORD_STAT_CODE") == "RT",
                                      cancels=pl.col("ORD_STAT_CODE") == "CN")
    totals = {
        "broadcast": compare_totals(panel, integrity, "방송 전체 실적→방송·편성상품·상품"),
        "sample": compare_totals(order_check, integrity, "표본 주문→결제·상품·회원·주문별 혜택/사은품 요약"),
    }
    detail = panel.group_by("registered_benefit").agg(
        pl.len().alias("broadcasts"), pl.col("GOODS_CODE").n_unique().alias("products"),
        pl.col(PROGRAM).min().alias("example_program_id"),
        pl.col("realized_card_discount").sum().alias("with_card_discount"),
    ).sort("registered_benefit").to_dicts()
    profile_cells = {BENEFITS.get(r["PROMO_TYPE_CODE"], "none"):
                     (r["broadcasts"], r["broadcasts_with_card_discount"])
                     for r in profile["observed_card_discounts_by_registered_benefit"]}
    if profile_cells != {r["registered_benefit"]: (r["broadcasts"], r["with_card_discount"]) for r in detail}:
        raise ValueError("Broadcast registration and actual card discount counts differ from Stage 0")
    dictionaries = {"broadcast": dictionary(source, panel, "broadcast"),
                    "sample": dictionary(source, sample, "sample")}
    report = {
        "source_manifest_sha256": digest(profile_path), "integrity_report_sha256": digest(integrity_path),
        "script_sha256": digest(Path(__file__)), "sources": "Stage 0 SHA-256 matched for all Parquet files",
        "timezone": "Asia/Seoul", "currency": "KRW", "broadcast_products": panel["GOODS_CODE"].n_unique(),
        "sample_products": sample["GOODS_CODE"].n_unique(), "sample_customers": sample["CUST_NO"].n_unique(),
        "sample_channels": sample.group_by("CHANNEL").len().sort("CHANNEL").to_dicts(),
        "excluded_reference_schedules": excluded, "registered_benefits": detail, "refund_window": window,
        "unknown_card_discount_broadcasts": panel["realized_card_discount"].null_count(),
        "broadcasts_with_window": panel["return_observed"].sum(),
        "broadcasts_without_window": (~panel["return_observed"]).sum(),
        "zero_return_denominator": panel["return_rate"].null_count(), "totals": totals,
        "monthly_settlements": "월·협력사·상품 원천 단위를 유지하고 두 패널과 합산하지 않는다. "
                               "상품 상세와 협력사 합계의 5개 공통 지표 대조는 stage1_integrity.json 참조.",
        "dictionary": dictionaries,
    }
    with TemporaryDirectory(dir=output, prefix="stage2_build_") as temporary:
        staging = Path(temporary)
        panel.write_parquet(staging / "stage2_broadcast_panel.parquet")
        sample.write_parquet(staging / "stage2_order_sample.parquet")
        (staging / "stage2_summary.md").write_text(summary(report), encoding="utf-8")
        (staging / "stage2_manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        for name in ["stage2_broadcast_panel.parquet", "stage2_order_sample.parquet",
                     "stage2_summary.md", "stage2_manifest.json"]:
            (staging / name).replace(output / name)
    print(f"Stage 2: {panel.height:,} broadcasts, {sample.height:,} sample orders, "
          f"{window['window_days']} day return window; Stage 1 totals matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.source, args.output)
