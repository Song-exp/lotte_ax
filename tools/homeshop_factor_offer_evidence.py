"""Observed offer support and the limits of pre-decision features for long TV broadcasts."""

import polars as pl

from homeshop_benefit_depth import run as benefit_depth
from homeshop_content_tv import eligible_airings
from homeshop_dose_regression import DEVELOPMENT, MATURITY


C = pl.col


def _gift_value(train, source):
    offers = pl.read_parquet(source / "data/promotion_gifts.parquet", columns=["PROMO_CODE", "GIFT_CODE", "PUAMT"])
    gifts = pl.read_parquet(source / "data/gifts.parquet", columns=["PROL_GIFT_CODE", "OPRI"])
    designated = (train.filter(C("registered_benefit") == "gift")
                  .join(offers, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", validate="m:1")
                  .join(gifts, left_on="GIFT_CODE", right_on="PROL_GIFT_CODE", validate="m:1"))
    if designated.height != train.filter(C("registered_benefit") == "gift").height:
        raise ValueError("A registered gift has no matching item or catalog value")
    labels = ["5% 미만", "5~10% 미만", "10~20% 미만", "20% 이상"]
    bins = (100 * C("OPRI") / C("BASE_PRICE")).cut([5, 10, 20], labels=labels, left_closed=True)
    chart = designated.group_by(bins.alias("band")).agg(n=pl.len(), value=C("ORD_CQTY").median()).to_dicts()
    return dict(id="offer-gift-face", title="지정 사은품의 제안가와 본품 가격",
                hypothesis="같은 사은품 행사에서도 본품 가격 대비 제안가에 따라 혜택의 체감 크기가 달라질 수 있다.",
                stat="본품 1개 대비 사은품 제안가 구간별 총주문수량 중앙값", unit="개", total=designated.height, missing=0,
                points=[dict(label=r["band"], n=r["n"], value=r["value"]) for r in sorted(chart, key=lambda r: labels.index(r["band"]))],
                result=f"사은품 지정 방송 {designated.height:,}회, 지정 코드 {designated['GIFT_CODE'].n_unique()}종이다. "
                       f"방송 기준 사은품 제안가 중앙값은 {designated['OPRI'].median():,.0f}원, 지정 매입가 중앙값은 "
                       f"{designated['PUAMT'].median():,.0f}원이었다. 품목·가격·편성 차이도 주문수량에 함께 반영돼 있다.",
                feature="지정 사은품 1개의 OPRI ÷ 본품 BASE_PRICE × 100. 지급 시 매입가는 별도 PUAMT, 실제 지급 수량은 사후 실적이다.",
                decision="TV 수요 예측에는 등록 사은품 유형을 사용한다. 제안가의 연속 효과와 고객이 느낀 가치, 증정 표현만의 효과는 추가 검증 대상이다.")


def _previous_coupon(train, panel):
    keys = ["GOODS_CODE", "CHANNEL"]
    gross_benefit = C("BASE_PRICE") * C("DC_SAVU_RATE") // 100
    effective = 100 * pl.min_horizontal(gross_benefit, C("MAX_DC_SAVU_AMT")) / C("BASE_PRICE")
    earlier = (eligible_airings(panel).sort("BD_END_DT", "BD_PRGM_ID")
               .select(*keys, "BD_END_DT", C("registered_benefit").alias("previous_kind"), effective.alias("previous_pct")))
    cases = (train.filter(C("registered_benefit") == "coupon")
             .with_columns(asof=C("BD_START_DT").dt.truncate("1mo"), this_pct=effective).sort("asof")
             .join_asof(earlier, left_on="asof", right_on="BD_END_DT", by=keys, check_sortedness=False))
    valid = cases.filter((C("previous_kind") == "coupon") & C("previous_pct").is_not_null() & C("this_pct").is_not_null())
    # Price and one-unit won amounts are common to both terms for each SKU in this release.
    delta = C("this_pct") - C("previous_pct")
    ordered = ["하락", "동일", "상승"]
    groups = valid.group_by(pl.when(delta < 0).then(pl.lit("하락")).when(delta > 0).then(pl.lit("상승"))
                            .otherwise(pl.lit("동일")).alias("direction")).agg(n=pl.len(), value=C("ORD_CQTY").median())
    return dict(id="offer-reference-change", title="직전 동일 상품 쿠폰 대비 실효율 변화",
                hypothesis="이전 편성의 쿠폰보다 이번 혜택이 작아지면 같은 등록 쿠폰에도 반응이 달라질 수 있다.",
                stat="1개 구매 실효율 변화 방향별 당회 총주문수량 중앙값", unit="개",
                points=[dict(label=r["direction"], n=r["n"], value=r["value"])
                        for r in sorted(groups.to_dicts(), key=lambda r: ordered.index(r["direction"]))],
                total=cases.height, missing=cases.height - valid.height,
                result=f"현재 쿠폰 {cases.height:,}회 중 월 시작 당시 가장 최근 종료한 같은 SKU·채널 장편도 쿠폰인 "
                       f"{valid.height:,}회를 비교했다. 두 번 모두 실제로 노출된 고객인지는 알 수 없다.",
                feature="이번 쿠폰 실효율 − 직전 비교 방송의 쿠폰 실효율(%p). 각각 당시 본품 가격과 등록 상한으로 단품 혜택액을 계산한다.",
                decision="현재 제안과 이전 이력의 조합에서 파생할 후보. 채택 모형은 직전 등록률을 사용한다. 이 차이에 대한 단독 성능 향상이나 참조가격 효과는 미검증이다.")


def run(panel, directory, source):
    mature = eligible_airings(panel).filter(C("return_observed"))
    train = mature.filter(C("BD_END_DT") <= DEVELOPMENT - MATURITY)
    evidence = []
    for kind, title, field in [("coupon", "즉시할인", "coupon_pct"), ("points", "구매적립", "points_pct")]:
        offered = train.filter(C("registered_benefit") == kind)
        rates = offered.group_by("DC_SAVU_RATE").agg(n=pl.len(), value=C("ORD_CQTY").median()).sort("DC_SAVU_RATE")
        evidence.append(dict(
            id=f"offer-{kind}", title=f"{title} 요율과 주문수량",
            hypothesis=f"같은 유형에서도 {title} 요율이 달라지면 고객이 받는 혜택과 예상 주문수량이 달라질 수 있다.",
            stat="등록 요율별 회당 총주문수량 중앙값", unit="개",
            points=[dict(label=f"{r['DC_SAVU_RATE']}%", n=r["n"], value=r["value"]) for r in rates.to_dicts()],
            total=offered.height, missing=offered["DC_SAVU_RATE"].null_count(),
            result=f"개발 학습 방송 {offered.height:,}회에서 등록 요율 {rates.height}종을 관측했다. "
                   "그래프의 각 막대에는 서로 다른 상품·채널·시간대가 섞여 있다.",
            feature=f"기획 산식에서 {field}로 제안한다. TV 모형은 registered_benefit, offer_rate_pct(DC_SAVU_RATE), "
                    "offer_cap_krw(MAX_DC_SAVU_AMT), effective_unit_benefit_rate를 사용한다. "
                    "한 개 구매 시 실효율은 명목 요율과 (100 × 원화 상한 / 상품 기준가) 중 작은 값이다.",
            decision="제안안에 따라 바꾸는 입력 T. 관측하지 않은 중간 요율은 별도 보간 검증을 거친 시나리오 예측으로 표시한다.",
        ))

    depth_data = benefit_depth(train, source)
    depth = depth_data["summary"]
    gift = depth["gift"]
    # Evaluate the amount available under registered terms, not the amounts customers redeemed.
    cutoffs = [("40% 미만", "under_40"), ("40~50% 미만", "40_to_under_50"),
               ("50~60% 미만", "50_to_under_60"), ("60% 이상", "60_or_more")]
    evidence.append(dict(
        id="offer-total-value", title="사은품을 포함한 총혜택률과 50% 문턱",
        hypothesis="현금 할인·적립·사은품을 합친 혜택이 기준가의 절반에 닿으면 구매 반응이 달라질 수 있다.",
        stat="본품 1개 기준 등록 혜택 환산률별 방송 수", unit="회", total=train.height, missing=0,
        points=[dict(label=label, n=depth["all"][key], value=depth["all"][key]) for label, key in cutoffs],
        result=f"개발 학습 {train.height:,}회 중 등록 혜택 환산률이 50% 이상인 방송은 "
               f"{depth['all']['50_to_under_60'] + depth['all']['60_or_more']:,}회였다. "
               f"사은품 지정 {gift['episodes']:,}회의 액면가 환산률 중앙값은 {gift['median_pct']:.2f}%였다. "
               "과거 기준가는 정가의 대용값이고, 전체 고객에게 제시한 카드 조건과 실제 화면의 반값 문구는 미상이다.",
        feature="기획 산식의 gift_face_krw, total_face_equivalent_pct, face_remaining_pct, face_equivalent_half_reached. "
                "이번 그래프는 각 방송의 단일 등록 혜택만 환산했다. 실제 중복 가능성이 확인된 기획안에서는 현금 절감액·적립액·사은품 제안가를 합쳐 기준가로 나눈다. 현금 부담률은 별도로 계산한다.",
        decision="TV의 채택 수요 모형은 사은품 등록 유형을 사용한다. 지정 상품의 제안가는 기획안의 액면 혜택률 계산에 사용했다. 50%를 넘길 때의 독립적인 판매 증가는 추정 보류.",
    ))
    evidence.extend([_gift_value(train, source), _previous_coupon(train, panel)])
    support = depth_data["threshold_support"]
    nearby = sum(row[key] for row in support for key in ("below", "exact", "above"))
    evidence.append(dict(
        id="offer-round-thresholds", title="10·20·30·50% 경계 주변에 있는 등록 혜택",
        hypothesis="반올림하기 쉬운 숫자를 조금 넘거나 정확히 맞춘 혜택이 두드러질 수 있다.",
        stat="등록 혜택 환산률이 각 경계 ±1%p인 방송 수", unit="회", total=nearby, missing=0,
        points=[dict(label=f"{r['threshold']}% 주변", n=r["below"] + r["exact"] + r["above"],
                     value=r["below"] + r["exact"] + r["above"]) for r in support],
        result="각 경계의 바로 아래 / 정확히 일치 / 바로 위 방송 수는 " + ", ".join(
            f"{r['threshold']}% {r['below']:,}/{r['exact']:,}/{r['above']:,}회" for r in support
        ) + f"다. 개발 학습 {train.height:,}회 중 이 범위 밖은 {train.height - nearby:,}회다.",
        feature="상한 적용 등록 혜택액 ÷ 본품 기준가 × 100에서 각 기준점을 뺀 거리(%p). 적립·사은품은 액면 환산, 미등록은 등록액 0원으로 계산한다.",
        decision="문턱별 양측 표본과 실제 화면에 표시한 수치를 확인해야 한다. 10% 정각의 방송 집중은 등록 요율 설정 분포에도 영향을 받는다.",
    ))
    paid_cards = (pl.scan_parquet(directory / "stage2_order_sample.parquet")
                .select("BD_PRGM_ID", "CHANNEL", "SETL_DIV_CODE", "SETL_STAT_CODE", "CARD_DC_AMT", "CARD_DC_RATE",
                        "ORD_CQTY", "NORS_YN", "PAYIN_MON_CNT", "RQT_AMT")
                .join(train.lazy().select("BD_PRGM_ID", "CHANNEL"), on=["BD_PRGM_ID", "CHANNEL"], how="semi")
                .filter((C("SETL_DIV_CODE") == "CD") & (C("SETL_STAT_CODE") == "OK"))
                .collect())
    payments = paid_cards.filter(C("CARD_DC_AMT") > 0)
    rates = payments.group_by("CARD_DC_RATE").len(name="n").sort("CARD_DC_RATE")
    no_registered = train.filter(C("registered_benefit") == "none")
    card_only = no_registered.filter(C("CARD_RQT_DC_AMT") > 0).height
    fee_only = no_registered.filter((C("CARD_RQT_DC_AMT") == 0) & (C("NORS_FEE_AMT") > 0)).height
    evidence.append(dict(
        id="offer-card", title="카드 청구할인과 무이자 할부의 구분",
        hypothesis="행사 등록이 없어도 카드 청구할인을 받은 구매가 발생할 수 있다. 카드 할인율은 고객 실부담을 바꾼다.",
        stat="청구할인이 실제 발생한 카드 결제 표본의 적용 요율별 건수", unit="건",
        points=[dict(label=f"{r['CARD_DC_RATE']}%", n=r["n"], value=r["n"]) for r in rates.to_dicts()],
        total=payments.height, missing=payments["CARD_DC_RATE"].null_count(),
        result=f"개발 학습 중 등록 행사가 없는 {no_registered.height:,}회 가운데 전수 청구할인이 발생한 방송은 {card_only:,}회다. "
               f"전수 청구할인이 0원이고 무이자 수수료가 발생한 방송은 {fee_only:,}회다. 그래프는 그와 단위가 다른 결제 표본의 실현 요율이다.",
        feature="card_pct(기획안의 제시 요율), CARD_DC_RATE(결제 표본의 실현 요율), CARD_RQT_DC_AMT(방송 전수 실현액), NORS_FEE_AMT(무이자 수수료).",
        decision="TV 운영상 프로모션 O/X에서 미등록·청구할인 양수는 혜택군, 미등록·청구할인 0원은 대조군이다. 무이자 수수료만 발생하면 대조군에 남긴다. 실제 카드 사용을 방송 전 수요 입력으로 넣지 않는다.",
    ))
    interest_free = paid_cards.filter((C("NORS_YN") == "Y") & (C("PAYIN_MON_CNT") >= 2))
    singles = interest_free.filter((C("ORD_CQTY") == 1) & (C("RQT_AMT") > 0))
    labels = ["3만원 미만", "3만~5만원 미만", "5만~10만원 미만", "10만원 이상"]
    monthly = (C("RQT_AMT") / C("PAYIN_MON_CNT")).cut([30000, 50000, 100000], labels=labels, left_closed=True)
    burden = dict(singles.group_by(monthly.alias("monthly_band")).len().rows())
    evidence.append(dict(
        id="offer-monthly-burden", title="무이자 결제 1개 주문의 월 원금 부담",
        hypothesis="같은 판매가에서도 월 납입액이 3만·5만·10만원 경계를 넘는지에 따라 결제 부담이 달라질 수 있다.",
        stat="청구금액 ÷ 선택 개월 기준 한 개 구매 무이자 결제 표본 수", unit="건", total=singles.height, missing=0,
        points=[dict(label=k, n=burden.get(k, 0), value=burden.get(k, 0)) for k in labels],
        result=f"개발 방송의 완료 카드결제 중 무이자·2개월 이상 표본 {interest_free.height:,}건에서 수량 1개, "
               f"청구금액 양수인 {singles.height:,}건을 집계했다. 균등 원금 분담 가정이며 실제 월별 명세서는 미상이다.",
        feature="사후 대리지표 RQT_AMT / PAYIN_MON_CNT. 기획 시에는 고객에게 고지할 대상 가격, 무이자 개월, 월납 표시를 따로 기록한다.",
        decision="선택한 할부개월과 방송 전 제공조건을 구분한다. 해당 월부담 분포는 결제 이후 기술통계이며 무이자 수수료를 프로모션 O에 더하지 않는다.",
    ))
    file = directory / "동시간대_경쟁편성/전체실험_경쟁상품_근거.parquet"
    if file.exists():
        external = (pl.scan_parquet(file).join(mature.lazy().select("BD_PRGM_ID"), on="BD_PRGM_ID", how="semi")
                    .group_by("BD_PRGM_ID").agg((C("same_group").fill_null(False) & (C("overlap_min") > 0))
                                                .any().alias("overlaps")).collect())
        observed = external.filter(C("overlaps")).height
        counts = [("동일 중분류 겹침", observed), ("다른 품목·시간 불명 등", external.height - observed),
                  ("경쟁 상품명 미연결", mature.height - external.height)]
        evidence.append(dict(
            id="competitor-schedule", title="경쟁사의 동시간대 동일 품목 편성",
            hypothesis="같은 상품군을 파는 경쟁 방송이 겹치면 해당 회차의 시청과 수요가 달라질 수 있다.",
            stat="전체 성숙 방송에서 사후 수집된 경쟁 편성 근거의 범위", unit="회", total=mature.height, missing=None,
            points=[dict(label=k, n=v, value=v) for k, v in counts],
            result=f"전체 성숙 방송 {mature.height:,}회 중 같은 중분류의 양의 겹침은 {observed:,}회에서 확인됐다. "
                   "경쟁 편성이 기획 전에 공개됐다는 시각을 검증한 회차는 0회다. 시작 시각만 있는 자료로는 겹침 분수를 구할 수 없다.",
            feature="동일 중분류의 겹친 시간 구간 합집합(분), 참여 경쟁사 수, 자료의 공개 시각·관측 범위.",
            decision="사후 설명에 사용. 결정 전 공개된 편성표가 확보될 때 예측 입력으로 검증한다.",
        ))
    return evidence
