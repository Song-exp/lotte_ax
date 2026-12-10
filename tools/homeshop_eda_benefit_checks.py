"""Render checks on registered benefits, actual gifts, and payment costs."""

import polars as pl

from homeshop_design_eda import ARM, PAIR, count_arms


c = pl.col
PROMO_COSTS = {
    "coupon": "DRT_SPAMT_COUPON_AMT",
    "points": "DRT_SPAMT_SAVEAMT",
    "gift": "DRT_SPAMT_GIFT_AMT",
}


def payment_combinations(panel, table):
    registered_none = panel.filter(c(ARM) == "none")
    card = c("CARD_RQT_DC_AMT") > 0
    interest_free = c("NORS_FEE_AMT") > 0
    conditions = [
        ("청구할인만 발생", card & ~interest_free),
        ("무이자 수수료만 발생", ~card & interest_free),
        ("두 항목 모두 발생", card & interest_free),
        ("두 항목 모두 0원", (c("CARD_RQT_DC_AMT") == 0) & (c("NORS_FEE_AMT") == 0)),
    ]
    counts = [(label, registered_none.filter(condition).height) for label, condition in conditions]
    unclassified = registered_none.height - sum(n for _, n in counts)
    if unclassified:
        counts.append(("금액 확인 필요", unclassified))
    overlap = table(["등록 행사 없는 방송의 결제 실적", "방송 수", "등록 행사 없는 방송 중 비중"],
                    [(label, f"{n:,}", f"{n / registered_none.height:.2%}") for label, n in counts],
                    "등록 행사 없는 방송에서 청구할인과 무이자 수수료의 동시 발생")
    positive = registered_none.filter(card | interest_free).height
    return f"""<p>등록 행사 없는 {registered_none.height:,}회 중 청구할인 또는 무이자 수수료가 발생한 방송은
<strong>{positive:,}회({positive / registered_none.height:.2%})</strong>였다.</p>{overlap}
<p class="note">한 회차에서 두 항목이 모두 발생하면 서로 다른 주문에서 각각 발생한 경우도 포함된다.</p>"""


def gift_and_cost_checks(panel, sample, source):
    used_gift = c("used_benefit_types").list.contains("GF")
    issued = sample.filter(c("issued_gift_quantity") > 0)
    specified = (pl.read_parquet(source / "data" / "promotion_gifts.parquet",
                                 columns=["PROMO_CODE", "PROMO_TYPE_CODE", "GIFT_CODE"])
                 .filter(c("PROMO_TYPE_CODE") == "GF").select("PROMO_CODE", "GIFT_CODE").unique())
    issued_items = (issued.select("ORD_NO", c("ELIGIBLE_PROMO_CODE").alias("PROMO_CODE"),
                                  c("issued_gift_codes").alias("GIFT_CODE")).explode("GIFT_CODE"))
    wrong_item = issued_items.join(specified, on=["PROMO_CODE", "GIFT_CODE"], how="anti")["ORD_NO"].n_unique()
    no_use = issued.filter(~used_gift).height
    returned = issued.filter(c("ORD_STAT_CODE") == "RT")
    cancelled_use = sample.filter(used_gift & (c("ORD_STAT_CODE") == "CN"))
    foreign_cost = pl.any_horizontal(*[(c(ARM) != benefit) & (c(amount) > 0)
                                       for benefit, amount in PROMO_COSTS.items()])
    no_cost = panel.filter(pl.any_horizontal(*[(c(ARM) == benefit) & (c(amount) == 0)
                                               for benefit, amount in PROMO_COSTS.items()]))
    used_zero = no_cost.filter(c("PROMO_USED_COUNT") > 0)
    zero_sample = (sample.join(used_zero.select("BD_PRGM_ID"), on="BD_PRGM_ID", how="semi")
                   .filter(c("used_benefit_count") > 0))
    return f"""<p>방송 전수 {panel.height:,}회에서 등록 유형 밖의 쿠폰·적립·사은품 비용이 양수인 회차는
<strong>{panel.filter(foreign_cost).height:,}회</strong>였다. 4채널 표본의 사은품 지급 주문 {issued.height:,}건 중
사은품 사용 기록 누락은 {no_use:,}건, 해당 행사에 지정되지 않은 품목 지급은 {wrong_item:,}건이었다.</p>
<p>사은품 사용 후 취소된 {cancelled_use.height:,}건 중 지급 기록은
{cancelled_use.filter(c("issued_gift_quantity") > 0).height:,}건이었다. 지급 기록이 있는 반품 {returned.height:,}건 중
{returned.filter(c("DRT_SPAMT_GIFT_AMT") == 0).height:,}건은 정산 비용이 0원이었다. 자료는 완료 주문의 비용을 집계하며 실물 회수 여부는 제공하지 않는다.</p>
<p>등록한 행사 비용이 0원인 방송 {no_cost.height:,}회 중 행사 사용이 기록된 경우는 {used_zero.height:,}회였다.
이 회차들의 전수 행사 사용 {used_zero["PROMO_USED_COUNT"].sum():,}건 중 표본에 연결된 사용 주문은
{zero_sample.height:,}건이고, 그중 반품은 {zero_sample.filter(c("ORD_STAT_CODE") == "RT").height:,}건이었다.
표본 밖 주문은 개별 사유를 확인할 수 없다.</p>"""


def order_overlap(sample, table):
    card = c("CARD_DC_AMT") > 0
    interest_free = c("NORS_FEE_AMT") > 0
    rows = []
    for label, applied in [("즉시할인 쿠폰 사용", c("used_benefit_types").list.contains("DC")),
                           ("구매 적립 사용", c("used_benefit_types").list.contains("PT")),
                           ("사은품 지급", c("issued_gift_quantity") > 0)]:
        group = sample.filter((c("ORD_STAT_CODE") == "OK") & applied)
        amounts = group.select(card.sum().alias("card"), interest_free.sum().alias("installment"),
                               (card & interest_free).sum().alias("both")).row(0)
        rows.append((label, f"{group.height:,}", *[f"{value:,}" for value in amounts]))
    return table(["완료 주문의 실제 혜택", "해당 표본 주문", "청구할인 동시", "무이자 수수료 동시", "둘 다 동시"],
                 rows, "4채널 완료 주문에서 행사 사용·지급과 결제 혜택의 주문 단위 중첩")


def matched_payments(panel, table):
    keys = [*PAIR, "start_hour", "duration_minutes", "LIVE_YN"]
    cells = count_arms(panel, keys).filter((c("gift") > 0) & (c("none") > 0))
    matched = panel.join(cells.select(keys), on=keys, how="semi")
    rows = []
    for benefit, label in [("gift", "사은품 지정"), ("none", "등록 행사 없음")]:
        group = matched.filter(c(ARM) == benefit)
        rows.append((label, f"{group.height:,}",
                     f"{(group['CARD_RQT_DC_AMT'] > 0).mean():.2%}",
                     f"{(group['NORS_FEE_AMT'] > 0).mean():.2%}",
                     f"{(group['TCOM_BRDN_AMT'].sum() + group['NORS_FEE_AMT'].sum()) / group['ORDER_COUNT'].sum():,.0f}"))
    return table(["비교 후보", "방송 수", "청구할인 발생 회차", "무이자 수수료 발생 회차", "총주문당 당사 결제혜택 부담(원)"],
                 rows, "같은 편성 조건에서 사은품 지정과 등록 행사 없음의 결제 혜택 실적")


def render_benefit_checks(panel, sample, source, table):
    cost = c("TCOM_BRDN_AMT") + c("NORS_FEE_AMT") + c("DRT_SPAMT_SAVEAMT") + c("DRT_SPAMT_GIFT_AMT")
    reconciled = (cost == c("CONTB_TOT_COST_AMT")) & (c("FEE_PSAL_AMT") - cost == c("CONTB_PRFT_AMT"))
    return f"""<div id="benefit-checks"><h3>등록 행사 밖에서 실제로 발생한 혜택</h3>
{payment_combinations(panel, table)}
<details><summary>사은품 지급과 행사 비용 0원 회차 검산</summary>{gift_and_cost_checks(panel, sample, source)}</details>
<details><summary>한 주문에서 함께 사용된 행사와 결제 혜택</summary>
{order_overlap(sample, table)}<p class="note">각 행은 해당 혜택이 실현된 4채널 완료 주문 표본이다. 마지막 열은 앞 두 열에 모두 포함된다.</p></details>
<details><summary>공헌이익 검산과 사은품 비교군의 결제 혜택</summary>
<p>당사 카드 부담·무이자 수수료·적립·사은품 비용을 합쳐 공헌비용을 재계산하고 수수료매출에서 차감했다.
공헌비용 또는 공헌이익이 제공값과 불일치한 행은 방송 전수 {panel.height:,}회 중 {panel.filter(~reconciled.fill_null(False)).height:,}회,
4채널 표본 {sample.height:,}건 중 {sample.filter(~reconciled.fill_null(False)).height:,}건이었다. 즉시할인 쿠폰은 결제액에 이미 반영된다.</p>
{matched_payments(panel, table)}
<p class="note">두 등록 유형이 모두 관측된 상품·채널·시작 시각대·방송 길이·생방송 여부 조합을 비교했다.
각 비중의 분모는 해당 행의 방송 수다. 주문당 부담은 당사 카드 부담과 무이자 수수료 합계를 총주문 건수로 나눈 값이다.
사전 카드 제안 조건이 관측되지 않아 이 비교만으로 사은품의 순증 ROI를 산출할 수 없다.</p></details></div>"""
