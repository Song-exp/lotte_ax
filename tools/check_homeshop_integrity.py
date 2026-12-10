"""Check Stage 1 against the unpacked home shopping challenge data."""

import argparse
import csv
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eda_integrity import check

ORDER_KEY = ["ORD_NO", "ORD_GOODS_SEQ", "ORD_GOODS_DTL_SEQ", "ORD_GOODS_DELY_SEQ"]
PROGRAM = "BD_PRGM_ID"
c = pl.col


def totals(frame, amounts):
    return frame.select(pl.len().alias("rows"), c(amounts).cast(pl.Int64).sum()).row(0, named=True)


def run(dataset):
    with (dataset / "테이블_목록.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    tables = {r["TABLE"]: pl.read_parquet(str(dataset / r["LOCATION"])) for r in manifest}
    checks = []

    def verify(name, frame, valid, *, failure="확인 필요", note=None):
        bad = frame.filter(~valid.fill_null(False)).height
        checks.append(check(name, name, issues=bad, denominator=frame.height, expected=0,
                            observed=bad, failure=failure, note=note))

    def key(name, frame, columns):
        verify(name, frame, pl.all_horizontal(c(columns).is_not_null()) & ~pl.struct(columns).is_duplicated())

    def references(name, left, right, left_keys, right_keys=None):
        # Nulls are allowed only where callers explicitly filter optional references.
        missing = left.join(right, left_on=left_keys, right_on=right_keys or left_keys, how="anti").height
        checks.append(check(name, name, issues=missing, denominator=left.height, expected=0, observed=missing))

    def conserve(name, before, after, columns):
        expected, observed = totals(before, columns), totals(after, columns)
        checks.append(check(name, name, issues=sum(expected[k] != observed[k] for k in expected),
                            denominator=len(expected), expected=expected, observed=observed,
                            note="행 수와 각 지표의 조인 전후 합계. 예외 수는 불일치 지표 수."))

    for spec in manifest:
        name = spec["TABLE"]
        key(f"{name} 제공 기본키", tables[name], spec["PRIMARY_KEY"].split(" + "))

    orders, payments = tables["orders"], tables["order_payments"]
    benefits, gifts = tables["order_promotions"], tables["order_gifts"]
    broadcasts, lineup, results = tables["broadcasts"], tables["broadcast_products"], tables["broadcast_results"]
    products, customers = tables["products"], tables["customers"]
    key("방송별 편성상품 1행", lineup, [PROGRAM])
    key("주문번호별 단일 상품행", orders, ["ORD_NO"])
    key("주문번호별 결제 1행", payments, ["ORD_NO"])
    for name, left, right, cols in [
        ("방송 실적→방송", results, broadcasts, [PROGRAM]),
        ("편성상품→방송", lineup, broadcasts, [PROGRAM]),
        ("방송→편성상품", broadcasts, lineup, [PROGRAM]),
        ("방송→계약", broadcasts, tables["broadcast_contracts"], ["BD_CONT_NO"]),
        ("편성상품→상품", lineup, products, ["GOODS_CODE"]),
        ("주문→회원", orders, customers, ["CUST_NO"]),
        ("주문→상품", orders, products, ["GOODS_CODE"]),
        ("주문→결제", orders, payments, ["ORD_NO"]),
        ("결제→주문", payments, orders, ["ORD_NO"]),
        ("사용혜택→주문", benefits, orders, ORDER_KEY),
        ("지급사은품→주문", gifts, orders, ORDER_KEY),
        ("사용혜택→혜택정의", benefits, tables["promotion_benefits"], ["PROMO_CODE", "PROMO_TYPE_CODE"]),
    ]:
        references(name, left, right, cols)
    references("지급사은품→사은품 마스터", gifts, tables["gifts"], "GIFT_CODE", "PROL_GIFT_CODE")

    use_counts = benefits.group_by(ORDER_KEY).len("benefits")
    gift_counts = gifts.group_by(ORDER_KEY).len("gifts")
    order_join = (
        orders.join(payments, on="ORD_NO", how="left")
        .join(products.select("GOODS_CODE", "MGROUP"), on="GOODS_CODE", how="left")
        .join(customers.select("CUST_NO", "JOIN_DATE"), on="CUST_NO", how="left")
        .join(use_counts, on=ORDER_KEY, how="left").join(gift_counts, on=ORDER_KEY, how="left")
    )
    def order_flags(frame):
        return frame.with_columns((c("ORD_STAT_CODE") == "RT").alias("returns"),
                                  (c("ORD_STAT_CODE") == "CN").alias("cancels"))

    order_measures = ["ORD_AMT", "ORD_CQTY", "NET_SALE_AMT", "REFUND_AMT", "CONTB_PRFT_AMT", "returns", "cancels"]
    conserve("표본 주문→결제·상품·회원·주문별 혜택/사은품 요약", order_flags(orders),
             order_flags(order_join), order_measures)
    verify("주문·결제 최종상태와 회원 일치", order_join,
           (c("ORD_STAT_CODE") == c("SETL_STAT_CODE")) & (c("CUST_NO") == c("CUST_NO_right")))
    verify("주문 상태 코드", orders, c("ORD_STAT_CODE").is_in(["OK", "CN", "RT"]))
    refund = order_join.filter(c("ORD_STAT_CODE").is_in(["RT", "CN"]))
    verify("취소·반품의 원 주문 연결과 환불시각 순서", refund,
           (c("CNCL_YN") == "Y") & (c("CNCL_DT") >= c("ORD_DT")) & (c("REFUND_AMT") == c("SETL_AMT")))
    verify("완료 주문의 환불 없음", order_join.filter(c("ORD_STAT_CODE") == "OK"),
           (c("CNCL_YN") == "N") & c("CNCL_DT").is_null() & (c("REFUND_AMT") == 0))
    verify("주문 수량·단가·할인·환불·순주문액 대조", orders,
           (c("ORD_CQTY") > 0) & (c("ORD_AMT") == c("ORD_CQTY") * c("SALE_UNPR")) &
           (c("SETL_AMT") == c("ORD_AMT") - c("DC_AMT")) &
           (c("NET_SALE_AMT") == c("SETL_AMT") - c("REFUND_AMT")))
    verify("단일 옵션 코드", orders, c("ITMD_CODE") == "001")
    gift_orders = gifts.join(orders, on=ORDER_KEY)
    verify("지급 사은품의 상품·옵션·취소 제외", gift_orders,
           (c("GOODS_CODE") == c("GOODS_CODE_right")) & (c("ITMD_CODE") == c("ITMD_CODE_right")) &
           (c("ORD_STAT_CODE") != "CN") & (c("CQTY") > 0))
    verify("주문 혜택 사용과 적격코드 일치", benefits.join(orders, on=ORDER_KEY),
           c("PROMO_CODE") == c("ELIGIBLE_PROMO_CODE"))
    for frame, stamp in [(orders, "ORD_DT"), (broadcasts, "BD_START_DT")]:
        eligible = frame.filter(c("ELIGIBLE_PROMO_CODE").is_not_null())
        references(stamp + " 적격 캠페인 참조", eligible, tables["promotions"], "ELIGIBLE_PROMO_CODE", "PROMO_CODE")
        assigned = eligible.join(tables["promotions"], left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE")
        verify(stamp + " 적격 캠페인 채널 및 유효기간", assigned,
               (c("CHANNEL") == c("CHANNEL_right")) & (c(stamp) >= c("PROMO_START_DT")) & (c(stamp) < c("PROMO_END_DT")))

    program_info = broadcasts.join(lineup.select(PROGRAM, "GOODS_CODE"), on=PROGRAM, how="left")
    broadcast_join = results.join(program_info, on=PROGRAM, how="left").join(products, on="GOODS_CODE", how="left")
    conserve("방송 전체 실적→방송·편성상품·상품", results, broadcast_join,
             ["ORDER_COUNT", "ORD_CQTY", "ORD_AMT", "NET_SALE_AMT", "CANCELLED_COUNT", "RETURNED_COUNT", "CONTB_PRFT_AMT"])
    no_results = broadcasts.join(results, on=PROGRAM, how="anti")
    verify("실적 없는 편성은 주문기간 이전 참조 편성", no_results,
           c("BD_DATE") < orders["ORD_DT"].min().date(), note="실적 없는 회차 수는 denominator. 실적을 0으로 대체하지 않는다.")
    verify("방송 실적의 주문/취소/반품 건수와 주문 수량", results,
           (c("CANCELLED_COUNT") >= 0) & (c("RETURNED_COUNT") >= 0) &
           (c("ORDER_COUNT") >= c("CANCELLED_COUNT") + c("RETURNED_COUNT")) & (c("ORD_CQTY") >= c("ORDER_COUNT")))
    verify("방송 시작·종료", broadcasts, c("BD_START_DT") < c("BD_END_DT"))
    schedule = broadcasts.sort("CHANNEL", "BD_START_DT", PROGRAM).with_columns(
        c("BD_END_DT").cum_max().shift(1).over("CHANNEL").alias("previous_end"))
    verify("같은 채널 편성 겹침", schedule, c("previous_end").is_null() | (c("BD_START_DT") >= c("previous_end")))
    tv = orders.filter(c("CHANNEL").is_in(["LIVE", "ONETV"]))
    online = orders.filter(c("CHANNEL").is_in(["EC", "ETV"]))
    verify("주문 채널 코드", orders, c("CHANNEL").is_in(["LIVE", "ONETV", "EC", "ETV"]))
    references("방송 주문→방송", tv, broadcasts, PROGRAM)
    on_air = tv.join(program_info, on=PROGRAM)
    verify("방송 주문의 상품·채널·매체·회차 시간", on_air,
           (c("GOODS_CODE") == c("GOODS_CODE_right")) & (c("CHANNEL") == c("CHANNEL_right")) &
           (c("SALE_MEDIA_CODE") == c("CHANNEL").replace({"LIVE": "LT", "ONETV": "OT"})) &
           c("SOURCE_BD_PRGM_ID").is_null() & (c("ORD_DT") >= c("BD_START_DT")) & (c("ORD_DT") < c("BD_END_DT")))
    verify("온라인 주문 매체 귀속 및 ETV 참조키 분리", online,
           c(PROGRAM).is_null() & (c("SALE_MEDIA_CODE") == "EC") &
           (c("SOURCE_BD_PRGM_ID").is_not_null() == (c("CHANNEL") == "ETV")))
    etv = online.filter(c("CHANNEL") == "ETV")
    references("ETV 참조 방송", etv, program_info, "SOURCE_BD_PRGM_ID", PROGRAM)
    linked = etv.join(program_info, left_on="SOURCE_BD_PRGM_ID", right_on=PROGRAM)
    verify("ETV 참조 방송 상품 및 방송 시작시각", linked,
           (c("GOODS_CODE") == c("GOODS_CODE_right")) & (c("ORD_DT") >= c("BD_START_DT")))
    verify("ETV 참조 방송 종료 전 주문", linked, c("ORD_DT") >= c("BD_END_DT"), failure="정상 예외",
           note="참조키는 매출 귀속 키가 아니다. 방송 후 유입을 셀 때 방송 중 주문을 구분한다.")
    traffic_keys = online.join(products, on="GOODS_CODE").with_columns(c("ORD_DT").dt.truncate("1d").alias("DATE"))
    references("온라인 주문→방문 세션 집계", traffic_keys, tables["online_daily_traffic"], ["DATE", "CHANNEL", "MGROUP"])

    detail, settlement = tables["supplier_settlements_by_product"], tables["supplier_settlement_totals"]
    references("상품 정산→상품/협력사", detail, products, ["GOODS_CODE", "CLCO_CODE"], ["GOODS_CODE", "ENTP_CODE"])
    verify("상품 월 정산 반품수량과 배송수량", detail,
           (c("REGD_CQTY") >= 0) & (c("DELY_CQTY") >= c("REGD_CQTY")))
    # Verify the inferred purchase/source dimensions at the published total grain.
    classified = detail.join(products.select("GOODS_CODE", "SPCOT_YN", "TV_YN"), on="GOODS_CODE").with_columns(
        c("SPCOT_YN").replace_strict({"Y": "S", "N": "N"}).alias("PURC_DIV_CODE"),
        c("TV_YN").replace_strict({"Y": "TV", "N": "EC"}).alias("SRCG_MEDIA_CODE"))
    group = ["EXCT_DATE", "CLCO_CODE", "LOWR_VNDR_CODE", "PURC_DIV_CODE", "SRCG_MEDIA_CODE"]
    measures = ["DELY_CQTY", "DELY_AMT", "REGD_CQTY", "REGD_AMT", "FEE_PSAL_AMT"]
    verify("정산 세금 구분 단일값", settlement, c("TAXAT_DIV_CODE") == "T")
    expected = classified.group_by(group).agg(c(measures).cast(pl.Int64).sum())
    key("정산 합계 비교 단위", settlement, group)
    references("상품 정산 집계→협력사 합계", expected, settlement, group)
    references("협력사 합계→상품 정산 집계", settlement, expected, group)
    joined = expected.join(settlement, on=group, how="inner")
    verify("월·협력사·벤더·특약·소싱매체별 정산 수량/금액 5종 대조", joined,
           pl.all_horizontal([c(k) == c(k + "_right") for k in measures]),
           note="특약 Y/N→S/N, TV 판매 Y/N→TV/EC로 매핑한 집계와 제공된 합계를 대조했다.")

    return {
        "stage": 1, "checks": checks,
        "unavailable": [
            "주문별 출고 일시·실제 출고 수량·반품 수량은 미제공. 주문별 부분 반품과 출고 전후 시간순서는 검증할 수 없다. 배송·반품 수량은 상품 월 정산에서만 대조했다.",
            "환불시각은 결제 CNCL_DT이며 실물 반품 접수·회수 시각, 사유, 사은품 회수 여부는 미제공.",
            "EC·ETV 주문 전수 명세와 방송 종료 후 7일 주문의 전수 귀속은 미제공. 약 10% 주문 표본과 방송 전체·월 정산 합계는 서로 다른 모집단이다.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/homeshop/stage1_integrity.json")
    args = parser.parse_args()
    report = run(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(payload, encoding="utf-8")
    problems = [r for r in report["checks"] if r["status"] == "확인 필요"]
    print(f'{len(report["checks"])} checks, {len(problems)} requiring investigation. {args.output}')
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
