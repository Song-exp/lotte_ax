"""Describe simulator inputs, observable broadcast labels and scenario outputs."""

import polars as pl

from homeshop_control_overlap import SLOT_QUARTER


def render_rate_support(mature, table):
    c = pl.col
    offers = mature.with_columns(quarter=c("BD_START_DT").dt.truncate("1q"))
    rows = []
    for kind, label, same_coupon, rates in [
        ("coupon", "쿠폰", False, (7, 10)), ("coupon", "같은 구분의 쿠폰", True, (7, 10)),
        ("points", "적립", False, (3, 5)), ("points", "적립", False, (5, 7)),
        ("coupon", "쿠폰", False, (5, 7, 10)), ("coupon", "쿠폰", False, (7, 10, 12)),
        ("coupon", "쿠폰", False, (10, 12, 15)), ("points", "적립", False, (3, 5, 7)),
    ]:
        keys = [*SLOT_QUARTER, "COUPON_DIV_CODE"] if same_coupon else SLOT_QUARTER
        subset = offers.filter((c("registered_benefit") == kind) & c("DC_SAVU_RATE").is_in(rates))
        common = subset.group_by(keys).agg(
            c("DC_SAVU_RATE").n_unique().alias("levels"),
            *[(c("DC_SAVU_RATE") == r).sum().alias(str(r)) for r in rates],
        ).filter(c("levels") == len(rates))
        rows.append([label, " · ".join(f"{r}%" for r in rates), common.height,
                     " / ".join(str(common[str(r)].sum()) for r in rates)])
    return table(["혜택", "함께 찾은 등록 요율", "공통 편성 조합 수", "요율 순서별 방송 수"],
                 rows, "동일 상품·편성·분기의 요율 간 보간 근거")


def render_model_xy(panel, table):
    c = pl.col
    mature = panel.filter(c("return_observed"))
    gross = c("ORDER_COUNT")
    after_cancel = gross - c("CANCELLED_COUNT")
    net = after_cancel - c("RETURNED_COUNT")
    cost = pl.sum_horizontal("TCOM_BRDN_AMT", "NORS_FEE_AMT", "DRT_SPAMT_SAVEAMT", "DRT_SPAMT_GIFT_AMT")
    valid = ((net == c("orders_net")) & (net >= 0) & (cost == c("CONTB_TOT_COST_AMT"))
             & (c("FEE_PSAL_AMT") - cost == c("CONTB_PRFT_AMT")))
    if not mature.select(valid.fill_null(False).all()).item():
        raise ValueError("The broadcast targets do not reconcile with the ledger")
    controls = int(mature["is_control"].sum())

    fixed = table(
        ["방송 전 공통 X", "열·단위", "현재 자료에서의 사용 기준"],
        [
            ("상품·편성", "GOODS_CODE, MGROUP, CHANNEL, BD_START_DT, EXPT_RUN_MTIME, LIVE_YN, BASE_PRICE",
             "SKU·편성은 매칭에, 품목·시작 시·요일·시즌·예정 길이(분)·기준가(원)는 예측에 사용. 새 방송은 확정 판매가와 구성을 기록."),
            ("MD 기본안 기획값", "SALE_EXPT_CQTY(상품 개수), PSAL_GOAL_AMT(원), EXPT_CONV_RATE(%)",
             "원천에 있음. 혜택 결정 직전 확정본·반영 혜택이 확인될 때 후보로 사용. 목표액은 달성률 분모. 독립적인 예상 시청 노출(회)은 별도 입력 또는 과거 동시간대 추정."),
            ("상품·협력사 조건", "SPCOT_YN, LIMIT_SALE_YN, FRAME_YN, ENTP_CODE",
             "일반/특약은 기사용. 특약수수료유형·전용상품 여부와 협력사 이력은 수수료·이익 추가 후보. 동일 SKU 안의 고정값은 일치함."),
            ("원래 수요와 이월", "이전 확정 방송 수, 주문 평균·최근 변화, 직전 등록 행사, 재편성 간격(일), 이력 결측",
             "해당 월초 이전의 같은 SKU·채널 이력만 집계. 같은 상품 이력이 없으면 품목·가격대·편성으로 넓히고 대체 출처 표시."),
            ("과거 실적의 구성", "이전 주문당 수량·순주문당 순주문액·취소율·취소 제외 반품률·환불금액률·실현 수수료율",
             "분자·분모를 같은 기간으로 합산하고 유효 건수를 함께 입력. 환불·비용을 쓰는 이력은 월초에 최소 21일 추적 가능했던 회차로 제한."),
            ("결제·비용 가정", "이전 완료 카드 결제액 구성, 약정 수수료율, 당사 분담률, 지급·이용률",
             "카드사·할부 구성은 직접 귀속 주문 표본의 과거 집계. 표본 없음과 이용 0을 구분. 미래 약정·적용률이 미상이면 가정값·출처를 표시."),
        ], "공통 입력 X와 가용 시점")

    offers = table(
        ["바꾸는 입력 T", "안별 입력", "관측 가능한 학습 근거"],
        [
            ("즉시할인", "등록 여부, 쿠폰 구분(MD·PL·MK), 요율, 주문당 상한",
             "등록 요율 5·7·10·12·15%. 1개 기준 실효율 = min(판매가×요율, 상한)/판매가. 미사용 주문도 등록 방송의 Y에 포함."),
            ("구매적립", "등록 여부, 적립률, 한도, 예상 지급 비중",
             "등록 요율 3·5·7%. 고객 반응은 제시 요율·실효 적립액, 현금성 비용은 지급 대상과 당사 부담액을 사용."),
            ("구매 사은품", "지정 품목·수량, 제안가/본품가, 매입가, 지급·부담 조건",
             "GIFT_CODE·OPRI는 고객 제안, PUAMT는 지급 원가. 금액 강도는 연속값이며 품목의 차이도 보존."),
            ("카드 청구할인", "카드사별 제공 요율·한도·중복 조건, 적용될 결제액 비중·분담률",
             "업무 전제에 따라 CARD_DC_RATE가 양수이면 해당 주문이 선택한 카드 혜택의 기획 요율로 기록. 같은 방송에서 여러 카드사·요율을 유지. 표본에 없는 옵션은 미확인."),
        ], "유형별 처치 T와 현재 관측 범위")

    targets = table(
        ["학습·검산할 Y", "현재 방송에서 관측하는 정답", "예측할 때의 산출 방식"],
        [
            ("총주문(건)", "ORDER_COUNT", "공통 X와 등록안 T로 건수 예측. 같은 편성에서 대조 가능한 안은 매칭 차이로 반응을 점검. 판매예상수량(개)과 단위 구분."),
            ("취소·반품(건)", "CANCELLED_COUNT / ORDER_COUNT, RETURNED_COUNT / (ORDER_COUNT − CANCELLED_COUNT)",
             "각 비율을 해당 분모 건수로 가중해 학습. 예측 총주문에 취소율을 적용하고, 남은 주문에 반품률을 적용."),
            ("순주문(건)", "ORDER_COUNT − CANCELLED_COUNT − RETURNED_COUNT",
             "예상 총주문×(1−취소율)×(1−취소 제외 반품률). 순주문 직접 매칭 차이는 별도 교차 검증값."),
            ("순주문액(원)", "NET_SALE_AMT. 주문 표본에서는 ORD_AMT − DC_AMT − REFUND_AMT",
             "안별 예상 순주문×완료 1건당 예상 순주문액. 안별 단가·수량·쿠폰 사용을 반영. 이미 할인·환불이 반영된 금액에 쿠폰·환불을 다시 차감하지 않음."),
            ("수수료매출(원)", "FEE_PSAL_AMT", "약정이 있으면 약정식, 없으면 과거 확정 실적의 수수료매출 합/순주문액 합을 같은 범위의 예상 순주문액에 적용."),
            ("당사 부담 비용(원)", "TCOM_BRDN_AMT + NORS_FEE_AMT + DRT_SPAMT_SAVEAMT + DRT_SPAMT_GIFT_AMT = CONTB_TOT_COST_AMT",
             "카드·무이자·적립·사은품을 각각 계산. 카드사별 할인 후 적격 완료 원금, 사용 비중, 건당 상한, 당사 분담률을 반영. 무이자만 발생해도 대조군 유지."),
            ("실현 공헌이익(원)", "CONTB_PRFT_AMT = FEE_PSAL_AMT − CONTB_TOT_COST_AMT",
             "안별 예상 수수료매출에서 안별 당사 비용을 차감. 실제 집행안 이익을 직접 예측한 트리를 비교 기준으로 사용. 추가 광고·운영비는 가정으로 별도 표시."),
        ], "모델 단계별 Y와 최종 출력의 계산 경로")

    example = mature.filter((c("registered_benefit") == "coupon") & (gross > 0)).sort("BD_PRGM_ID").row(0, named=True)
    return f"""<section id="model-xy"><h2>방송별 모델의 입력 X, 프로모션 T, 학습 정답 Y</h2>
<p><strong>예측 시점은 편성 확정 후, 고객에게 프로모션을 고지하기 전입니다.</strong>
학습 행은 LIVE·ONETV 상품 한 종 × 방송 한 회(<code>BD_PRGM_ID</code>)입니다. 같은 방송의 고정 조건 X를 두고
현재 기본안 T₀과 제안안 T₁을 각각 평가합니다. 최종 판단값은 <strong>제안안 예상 공헌이익 − 기본안 예상 공헌이익(원/회)</strong>,
함께 볼 값은 <strong>예상 순주문 차이(건/회)</strong>입니다.</p>
<h3>① 두 안에 공통으로 유지할 X</h3><div class="factor-table">{fixed}</div>
<p>당회 실제 노출·카드 이용·주문·취소·환불·최종 정산은 당회 사전 X에서 제외합니다. 기획 예상전환율은
판매예상수량/당회 실제 노출과 연결되어 작성 시점이 확인될 때까지 참고값으로 둡니다. 결정 전에 확정된 목표·예상 수량은 두 안에 같은 버전을 적용합니다.</p>
<h3>② 바꿀 수 있는 프로모션 조건 T</h3><div class="factor-table">{offers}</div>
<p>유형은 범주형, 요율은 수치형으로 구분합니다. 7.5% 입력은 계산 시 0.075입니다. 관측 요율의 비교, 인접 요율 보간, 약정·수요 가정에 따른 시나리오를 표시합니다.
지원안을 바꿀 때는 기존 약정을 유지하고 변경한 항목만 교체합니다. 단독 반응을 합산해 미관측 조합의 주문 증가를 확정하지 않습니다.</p>
<h3 id="rate-interpolation">실적에 없는 요율을 입력하면 어떻게 계산하나요?</h3>
<p><strong>금액에는 입력 요율을 그대로 적용합니다.</strong> 카드 8%라면 즉시할인 후 적격 완료 결제 건마다
원금의 8%에 약정 상한과 원 미만 절사를 적용하고 당사 분담분을 합산합니다.
예를 들어 적용 대상 결제 1건이 100,000원이고 상한이 없으며 당사 분담이 50%라면 고객 할인은 8,000원, 당사 비용은 4,000원입니다.
같은 조건에서 7%였던 기본안보다 당사 비용이 500원 늘어납니다. 방송 전체의 예상 비용에는 기존·추가 주문과 카드 선택 비중이 함께 들어갑니다.</p>
<p><strong>단순 보간을 비교 기준으로 둡니다.</strong> 방송 조건을 반영한 여러 예측모델로 양쪽 안을 계산하고
어느 방법의 오차가 작았는지는 <a href="#dose-validation">미관측 요율 예측 검증</a>에서 비교합니다.
예를 들어 동일 방송 조건 X에 대해 같은 유형·자격·한도 아래 7%와 10%를 제공했을 때의 예상 순주문을 각각 N₇, N₁₀이라 하면,
8% 예상 순주문은 N₇ + (N₁₀ − N₇) × (8 − 7)/(10 − 7)입니다. 기본안이 7%라면 예상 순증은 (N₁₀ − N₇)/3입니다.
두 끝의 조정된 예측은 같은 상품·편성 분포를 기준으로 구하고, 둘 사이에서 반응이 직선이라는 가정을 표시합니다.
상한이 고객 할인액을 제한하면 실효 혜택도 함께 반영합니다. 사은품은 같은 종류에서 제안가/본품가를 비교하고 지급 원가는 별도로 계산합니다.</p>
<p><strong>카드 요율은 카드사와 함께 다룹니다.</strong> 선택된 주문의 실적용률은 그 카드 혜택의 기획 요율로 간주합니다.
한 방송에서 7%와 10%가 함께 선택될 수 있으므로 두 값을 평균해 8%를 제공했던 방송으로 만들지 않습니다.
같은 카드사에서 다른 혜택과 결제 자격을 유지한 채 요율이 다른 방송들을 비교할 수 있으면 같은 보간식을 적용할 수 있습니다.
그 근거가 없는 8%는 기본안의 수요를 유지한 비용 및 손익분기를 제시하고, 별도의 주문 증가 가정을 넣으면 그에 따른 이익을 표시합니다.</p>
<p><strong>현재 데모.</strong> ONETV 패션 대시보드는 쿠폰·적립의 양옆 관측 요율에서 순주문 배수와 비용 관련 비율을 직선으로 연결합니다.
카드 화면은 7%·10%만 선택할 수 있고, 같은 카드사에서 요율을 바꾸면 주문 배수는 고정되고 당사 비용만 비례해 변합니다.
별도의 직접 주문 예측 트리는 등록 요율을 수치형으로 받으며, 트리의 예측값은 잎 단위로 바뀝니다.</p>
<details><summary>미관측 요율의 주문 반응을 검증할 수 있는 범위</summary>
<p>아래는 21일 이상 추적한 40·60분 방송에서 SKU·채널·시작 시·길이·생방송 여부·연도분기가 모두 같은 조합입니다.
양쪽 요율이 있는 조합은 두 끝의 비교에 쓰고, 세 요율이 모두 있는 조합은 가운데 요율을 가린 검증에 쓸 수 있습니다.</p>
{render_rate_support(mature, table)}
<p>표의 세 요율 조합에는 같은 조건에서 중간 요율을 가리고 실측에 대조할 표본이 없습니다.
여러 상품의 방송을 함께 쓰는 예측 검증에서는 유형별 가운데 요율을 학습에서 빼고 이후 월의 해당 요율 실적을 예측합니다.
다음 절에서 회차당 순주문과 공헌이익의 오차를 확인할 수 있습니다.
한쪽 끝만 있거나 관측 범위를 벗어나면 주문 반응은 사용자가 지정한 시나리오로 둡니다.
혜택 미제공(0%)과 최저 제공률 사이에는 혜택 신설 효과가 섞이므로 별도 근거가 필요합니다.</p></details>
<h3>③ 과거 실적으로 학습할 Y와 계산할 출력</h3><div class="factor-table">{targets}</div>
<p><strong>학습 순서.</strong> 주문 건수는 과거 유사 회차 평균과 포아송 손실의 직접 주문 모형을 비교합니다. 취소·반품은
각각 취소 건수/총주문, 반품 건수/취소 제외 주문의 집계 이항 모형을 품목별 평활 평균과 비교할 계획입니다.
금액·이익은 예상 주문에서 재구성한 값과 실제 집행안의 직접 이익 예측값을 같은 회차에서 대조합니다. 정산 분해 결과에는 음수 이익도 허용합니다.</p>
<p>원천 손익 검산은 21일 이상 추적 가능한 장편 {mature.height:,}회에서 일치했습니다. 비율의 분모가 0인 회차는 해당 비율 학습에서 제외하고
건수·금액의 검산에 유지합니다. 순주문당 금액은 순주문이 양수인 회차에서 순주문 건수로 가중합니다. 협력사 부담액은 당사 비용에서 제외합니다.</p>
<details><summary>사용률과 지급 비용의 분모</summary><p>등록 유형의 과거 사용률은 PROMO_USED_COUNT 합/PROMO_ELIGIBLE_COUNT 합으로 구합니다.
적립·사은품은 지급 조건을 충족한 예상 주문에 예상 지급액 또는 매입가·지급수량·당사 부담률을 적용합니다. 카드 비용은 즉시할인 차감 후
카드사별 예상 완료 결제액 중 실제 적용될 금액에 청구할인율과 당사 분담률을 적용합니다. 주문당 상한이 있으면 예상 주문금액 분포에서 상한을 먼저 적용해 합산합니다.
이미 적용 대상으로 좁힌 원금에는 이용률을 다시 곱하지 않습니다. 고객에게 고지한 조건이 같고 회사 간 분담만 바뀌면 수요는 그대로 두고 비용만 다시 계산합니다.</p></details>
<details><summary>학습 행 한 건의 X·T·Y 예시</summary>
<p>방송 {example['BD_PRGM_ID']}의 편성표에는 판매예상수량 {example['SALE_EXPT_CQTY']:,}개와 목표액 {example['PSAL_GOAL_AMT']:,}원이 있습니다.
등록한 즉시할인 조건은 {example['DC_SAVU_RATE']}%, 상한 {example['MAX_DC_SAVU_AMT']:,}원입니다.
실제 Y는 총주문 {example['ORDER_COUNT']}건, 취소 {example['CANCELLED_COUNT']}건, 반품 {example['RETURNED_COUNT']}건, 순주문 {example['orders_net']}건입니다.
순주문액 {example['NET_SALE_AMT']:,}원, 수수료매출 {example['FEE_PSAL_AMT']:,}원에서 당사 비용 {example['CONTB_TOT_COST_AMT']:,}원을 빼면
공헌이익 {example['CONTB_PRFT_AMT']:,}원입니다. 이 회차가 다른 안을 썼을 때의 Y는 관측되지 않습니다.</p></details>
<h3>④ 비교 기준과 검증</h3>
<p>과거 예측의 대조군은 등록 행사 없음·실현 청구할인 0원입니다. 실현 카드할인에는 결제 이후의 선택이 반영됩니다.
5% 쿠폰 등록 효과를 비교할 때에는 양쪽의 실제 카드 사용을 제한하지 않고 미등록 대 5% 등록의 공통 편성 안에서 차이를 계산합니다.
그 비교 차이는 같은 카드 조건 범위를 공유하는 기본안에만 적용합니다. 기본안이 이미 5% 쿠폰이라면 10% 지원은 5%→10% 비교가 필요합니다.</p>
<p>성숙 행사 {mature.height - controls:,}회와 대조 {controls:,}회는 실제 집행안의 결과를 보유합니다. 학습 행에는 그 회차에서 관측된 Y 한 세트만 둡니다.
예측과정에서 기본안·제안안 행을 각각 생성하며 미집행안의 라벨을 채우지 않습니다. 예측은 과거 월로 학습해 이후 월을 평가하고,
주문은 건수 MAE·WAPE, 취소·반품은 분모 가중 비율 오차, 순주문액·비용·공헌이익은 원 단위 MAE와 평균 편향을 봅니다.
혜택 차이는 동일 SKU·편성·분기의 공통 회차를 다시 골라 상품 단위 재표본 구간을 냅니다. 현장에서는 사전 약정을 기록하고 회차별 배정으로 순증분을 검증합니다.</p>
<p><strong>방송별 출력</strong>은 기본안·제안안 각각의 주문→순주문→순주문액→수수료매출→비용→공헌이익과 그 차이입니다.
목표액이 양수이면 예상 목표달성률=예상 순주문액/목표액, 추가 당사 투자액이 양수이고 비용 범위가 정해졌으면 ROI=증분 공헌이익/추가 당사 투자액을 함께 표시합니다.
카드 신규 요율처럼 수요 반응 근거가 약한 안은 기본 수요 유지와 이용률별 비용을 계산하고, 추가 비용을 회수하는 최소 순주문 수를 제시합니다.
비용이 주문과 함께 변하므로 손익분기는 안별 비용까지 다시 계산해 증분이익이 0 이상이 되는 최초 주문 수로 정합니다.</p></section>"""
