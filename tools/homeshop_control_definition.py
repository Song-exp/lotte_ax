"""Define the observed promotion groups and explain the inputs used to select peers."""

import polars as pl


c = pl.col


def classify_controls(panel):
    valid = (
        c("registered_benefit").is_in(["none", "coupon", "points", "gift"])
        & (c("ELIGIBLE_PROMO_CODE").is_null() == (c("registered_benefit") == "none"))
        & (c("CARD_RQT_DC_AMT") >= 0)
    )
    if not panel.select(valid.fill_null(False).all()).item():
        raise ValueError("Unknown registration or card amount. Resolve before assigning controls.")
    return panel.with_columns(
        is_control=(c("registered_benefit") == "none") & (c("CARD_RQT_DC_AMT") == 0)
    )


def render_definition(panel, directory, table, backtest_finding):
    mature = panel.filter(c("return_observed"))
    controls = mature.filter(c("is_control"))
    treated = mature.height - controls.height
    unregistered = mature.filter(c("registered_benefit") == "none")
    unregistered_card = unregistered.filter(c("CARD_RQT_DC_AMT") > 0).height
    free_only = controls.filter(c("NORS_FEE_AMT") > 0).height

    # Aggregate the linked 10% sample first. Every broadcast retains one row,
    # including broadcasts without a sampled card payment.
    keys = ["CHANNEL", "BD_PRGM_ID"]
    card_records = (
        pl.scan_parquet(directory / "stage2_order_sample.parquet")
        .filter(c("SETL_DIV_CODE") == "CD")
        .group_by(keys).agg(pl.len().alias("card_orders"), (c("CARD_DC_AMT") > 0).sum().alias("discounted"))
        .collect()
    )
    linked = unregistered.join(card_records, on=keys, how="left", validate="1:1")
    ordinary_card = linked.filter(c("is_control") & (c("card_orders") > 0)).height
    sampled_discount = linked.filter(~c("is_control") & (c("discounted") > 0)).height

    definitions = table(
        ["판정 인자", "방송 한 회에서 읽는 값", "판정 근거"],
        [("등록 프로모션", "편성의 적격 행사 코드 → 쿠폰·적립·사은품·등록 없음",
          "편성에 등록되면 유형을 부여합니다. 주문자가 실제 사용했는지와 관계없이 해당 방송을 행사군에 넣습니다."),
         ("실현 카드 청구할인", "방송 전수 청구할인액 0원 / 양수",
          f"행사 미등록 {unregistered.height:,}회 중 {unregistered_card:,}회에 청구할인이 발생했습니다. 등록 쿠폰과 카드가 함께 있으면 두 유형을 모두 보존합니다."),
         ("무이자 수수료", "군을 나누는 조건에서 제외",
          f"무이자 수수료만 발생한 {free_only:,}회도 대조군에 포함합니다. 수수료는 원천 공헌이익에 비용으로 반영됩니다."),
         ("일반 카드결제", "결제수단은 참고값",
          f"대조군의 {ordinary_card:,}회에서 표본 카드결제가 확인됐습니다. 청구할인이 발생한 미등록 방송 중 결제 표본에서도 할인이 잡힌 방송은 {sampled_discount:,}회입니다.")],
        "대조군을 정의하는 값과 방송 전수·결제 표본 근거",
    )
    matching = table(
        ["비교용 인자", "적용 방법", "선정 근거"],
        [("상품·채널·방송 기회", "동일 상품 코드, 채널, 시작 시, 예정 길이(40·60분), 생방송 여부를 일치",
          "상품과 판매 시간을 고정합니다. 이 장편 자료에서는 LIVE가 생방송, ONETV가 비생방송이라 두 특성이 함께 움직입니다."),
         ("시즌과 날짜", "연도·분기를 일치시키고 이전 7·14·28일 내 대조 방송 수를 별도로 확인",
          "같은 분기에도 방송일이 크게 다를 수 있습니다. 사후 비교와 신규 방송 예측에서 이용할 수 있는 회차 수가 달라집니다."),
         ("사전 수요·재편성", "이전 주문 수준·변화(건), 최근 방송 수, 직전 행사, 경과일(일), 이력 결측 여부",
          "편성 경력이 비슷해도 최근 수요나 직전 행사의 영향이 다를 수 있습니다. 수요와 간격은 수치로 보존하고 두 군의 균형을 점검합니다."),
         ("이력이 희소한 방송", "기준 실적 예측에 품목·가격대·편성 평균을 대체 후보로 사용",
          "신규·희소 상품에는 같은 상품 실적이 부족합니다. 가격은 원 단위를 유지하고, 대체 평균에만 5만·10만·20만 원 경계의 네 구간을 사용합니다.")],
        "서로 비교할 방송을 정하는 피처와 선정 근거",
    )
    crosses = mature.group_by("registered_benefit").agg(
        (c("CARD_RQT_DC_AMT") == 0).sum().alias("zero"),
        (c("CARD_RQT_DC_AMT") > 0).sum().alias("positive"),
    )
    by_offer = {arm: (zero, yes) for arm, zero, yes in crosses.iter_rows()}
    counts = table(
        ["등록 조건", "청구할인 0원", "청구할인 양수", "전체 회차"],
        [(name, f"{a:,}", f"{b:,}", f"{a+b:,}") for key, name in
         [("none", "등록 없음"), ("coupon", "쿠폰"), ("points", "구매 적립"), ("gift", "구매 사은품")]
         for a, b in [by_offer.get(key, (0, 0))]],
        "환불 추적이 가능한 40·60분 방송의 등록 행사와 실현 청구할인 교차표",
    )
    summaries = []
    for label, group in [("대조군 전체", controls), *[(key, controls.filter(c("CHANNEL") == key))
                                               for key in ("LIVE", "ONETV")]]:
        summaries.append((label, f"{group.height:,}", *[
            f"{group[col].mean():,.{places}f}" for col, places in [
                ("ORDER_COUNT", 1), ("CANCELLED_COUNT", 1), ("RETURNED_COUNT", 1),
                ("orders_net", 1), ("CONTB_PRFT_AMT", 0)]
        ]))
    baseline = table(["대조 범위", "방송 수", "총주문(건)", "취소(건)", "반품(건)", "순주문(건)", "공헌이익(원)"],
                     summaries, "비교 방송을 고르기 전 대조군의 회차당 산술평균")
    return f"""<section id="control-definition"><h2>40·60분 방송 운영 대조군의 정의와 선정 근거</h2>
<p><strong>대조군은 등록된 쿠폰·적립·사은품이 없고 방송 전수의 카드 청구할인액이 0원인 방송입니다.</strong>
등록 행사가 있거나 청구할인액이 양수이면 행사군에 포함합니다. 일반 카드결제와 무이자 할부는 양쪽에 모두 허용합니다.</p>
<p>40·60분 방송 {panel.height:,}회 중 종료 후 21일 이상 환불을 추적할 수 있는 <strong>{mature.height:,}회</strong>에서
대조군 <strong>{controls.height:,}회</strong>와 행사군 <strong>{treated:,}회</strong>를 확인했습니다.
21일은 취소·반품·공헌이익을 비교할 기회를 맞추기 위한 관측 기준입니다. 전수 방송에는 최종 정산 실적이 남습니다.</p>
<div class="factor-table">{definitions}</div>
<h3>어떤 대조 방송을 고르나?</h3><div class="factor-table">{matching}</div>
<p class="callout"><strong>새 편성의 평소 실적을 추정할 때</strong>는 결정 시점에 이용 가능한 과거 대조 방송만 씁니다.
{backtest_finding} <a href="#control-backtest">시간순 검증과 이력 대체 결과</a></p>
<details><summary>원천 필드와 군별 방송 수 검산</summary>
<p><code>ELIGIBLE_PROMO_CODE</code>로 연결한 행사 유형이 <code>none</code>이고 <code>CARD_RQT_DC_AMT == 0</code>이면 대조군입니다.
<code>NORS_FEE_AMT</code>는 비용 열입니다. 등록 유형과 청구할인액을 확인할 수 있는 방송만 분류합니다.</p>{counts}
<p>결제 표본은 방송 채널·직접 귀속 방송 ID로 집계했습니다. 표본에 할인 사용자가 없어도 전수 정산에 할인액이 있으면 행사군에 들어갑니다.</p></details>
<details><summary>대조군에서 관측된 채널별 평소 주문과 손익</summary>{baseline}
<p>표는 매칭 전 회차당 평균입니다. 순주문은 총주문에서 취소와 반품을 빼고, 실현 공헌이익은 수수료매출에서 원천 당사 공헌비용을 차감한 값입니다.</p></details>
<p class="note">과거 카드할인은 방송 종료 후 실현된 금액으로 분류합니다. 0원인 방송에 할인 제공 후 미사용·환불된 사례가 포함될 수 있습니다.
새 방송의 카드 조건은 고지 전 약정으로 기록해야 제공 효과를 검증할 수 있습니다.</p></section>"""
