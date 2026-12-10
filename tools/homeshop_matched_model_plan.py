"""Sample sizes and estimands for modeling comparable broadcast decisions."""

import polars as pl

from homeshop_control_overlap import SLOT_QUARTER
from homeshop_feature_eda_offers import OUTCOMES, paired_outcomes


def render_model_plan(panel, table):
    c = pl.col
    frame = panel.filter(c("return_observed")).with_columns(quarter=c("BD_START_DT").dt.truncate("1q"))
    none = c("registered_benefit") == "none"
    coupon = c("registered_benefit") == "coupon"
    coupon5 = coupon & (c("DC_SAVU_RATE") == 5)
    card = c("CARD_RQT_DC_AMT") > 0
    control = c("is_control")
    designs = [
        ("실현 기준", "대조군 → 전체 프로모션 관측", control, ~control),
        ("실현 기준", "대조군 → 미등록·카드할인 실현", control, none & card),
        ("실현 기준", "대조군 → 쿠폰 5%만 관측", control, coupon5 & ~card),
        ("실현 기준", "미등록·카드할인 실현 → 쿠폰 5%·카드할인 실현", none & card, coupon5 & card),
        ("방송 등록 기준", "미등록 → 등록 행사 전체", none, ~none),
        ("방송 등록 기준", "미등록 → 쿠폰 전체 요율", none, coupon),
        ("방송 등록 기준", "미등록 → 쿠폰 5%", none, coupon5),
        ("방송 등록 기준", "미등록 → 마케팅(MK) 쿠폰 5%", none, coupon5 & (c("COUPON_DIV_CODE") == "MK")),
        ("방송 등록 기준", "쿠폰 5% → 쿠폰 10%", coupon5, coupon & (c("DC_SAVU_RATE") == 10)),
        ("방송 등록 기준", "미등록 → 적립 전체 요율", none, c("registered_benefit") == "points"),
        ("방송 등록 기준", "미등록 → 사은품 지정", none, c("registered_benefit") == "gift"),
    ]
    rows = []
    for timing, label, base, trial in designs:
        groups = frame.group_by(SLOT_QUARTER).agg(base.sum().alias("b"), trial.sum().alias("t"))
        common = groups.filter((c("b") > 0) & (c("t") > 0))
        nbase, ntrial, goods, pairs = common.select(
            c("b").sum(), c("t").sum(), c("GOODS_CODE").n_unique(),
            ((c("b") == 1) & (c("t") == 1)).sum().alias("pairs"),
        ).row(0)
        rows.append([timing, label, nbase, ntrial, nbase + ntrial, goods, common.height, pairs])
    support = table(["분류 시점", "기준 → 대안", "기준 회차", "대안 회차", "합계", "SKU", "공통 편성 조합", "정확히 1:1인 조합"],
                    rows, "각 의사결정에 대한 고유 회차·상품·매칭 조합 수")

    example_rows = []
    for label, base, trial in [("전체 프로모션 실현", control, ~control), ("쿠폰 5% 등록", none, coupon5)]:
        arms = pl.when(base).then(pl.lit("base")).when(trial).then(pl.lit("trial"))
        estimate = paired_outcomes(frame.with_columns(offer=arms), "base", "trial")
        for field, precision in [("CONTB_PRFT_AMT", 0), ("orders_net", 2)]:
            i = list(OUTCOMES).index(field)
            delta = estimate["trial"][i] - estimate["base"][i]
            example_rows.append([label, OUTCOMES[field], f"{delta:+,.{precision}f}",
                                 f'{estimate["lo"][i]:+,.{precision}f} ~ {estimate["hi"][i]:+,.{precision}f}'])
    estimates = table(["대비", "회차당 지표", "행사 − 기준", "상품 단위 95% 구간"], example_rows,
                      "정확 매칭 후 행사 편성 분포로 표준화한 관측 차이")
    return f"""<section id="model-plan"><h2>어느 표본에 어떤 인과추론 모형을 적용할까?</h2>
<p><strong>주 분석 후보는 5% 쿠폰 등록 대 미등록의 동일 편성 내 평균 차이입니다.</strong>
기획자가 바꿀 수 있는 조건을 쿠폰 등록으로 정하고, 방송 후 고객의 카드 사용 여부와 관계없이 양쪽 방송을 포함합니다.
전체 프로모션의 실현 기준 비교는 운영 실적을 설명하는 별도의 분석입니다.
실제 선택된 카드의 요율을 기획 요율로 인정해도, 구매·환불 후에 결정된 할인 실현 여부로 방송을 나누면 카드 제공 자체의 순효과를 식별할 수 없습니다.</p>
{support}
<p>조건은 상품·채널·시작 시·예정 길이·생방송 여부·연도 분기 일치와 환불 추적 21일입니다.
각 행에서 양쪽 방송이 모두 있는 편성 조합을 새로 찾았습니다. 같은 방송을 여러 질문에 사용할 수 있어 행끼리 더할 수 없습니다.
등록 기준의 미등록 방송에는 실현 카드할인이 있는 방송도 들어갑니다. 모든 요율이나 상품에 효과가 같다는 가정은 두지 않습니다.</p>
<h3>주 지표와 추정 방법</h3>
<p>주 지표는 방송 귀속 주문의 취소·반품과 당사 비용을 반영한 회차당 공헌이익(원)이고, 보조 지표는 순주문(건)입니다.
각 공통 편성 조합에서 행사 평균에서 기준 평균을 빼고, 행사 회차 수를 가중치로 평균합니다.
같은 SKU의 모든 방송을 한 묶음으로 3,000회 복원 추출하여 95% 구간을 구했습니다.
추정 대상은 대조 회차가 있는 실제 행사 편성의 분포입니다.</p>{estimates}
<p>5% 쿠폰을 붙인 이유, 방송 전 카드 계약과 물량 등에서 결과에 영향을 줄 차이가 남으면 관측 차이에 그 영향도 들어갑니다.
같은 상품·편성에서 배정 전 수요와 영업 조건이 비교 가능하고, 직전 행사의 영향과 동시 지원 조건을 처리할 수 있어야 쿠폰 등록의 평균 효과로 해석할 수 있습니다.
95% 구간은 표본 변동을 나타냅니다. MK만 직접 집행할 수 있는 업무에는 MK 비교 행을 사용합니다.</p>
<h3>모델링 순서와 검증</h3>
<p><strong>방송 기획값.</strong> 예정 방송 길이(분)는 현재 모델에 사용합니다. 편성표의 판매예상수량(개)·예상전환율(%)·매출목표금액(원)은
패널에 보관합니다. 혜택 결정 직전의 확정 시각과 그때 가정한 기본 혜택을 확인한 버전을 기준수요 입력 후보로 둡니다.
판매예상수량은 한 주문에서 여러 개를 살 수 있어 주문 건수와 단위가 다릅니다. 예상 시청 노출(회)을 MD가 따로 입력하면 추정 출처와 시각을 기록합니다.
과거 자료의 예상노출분은 방송 길이이고 VIEWER_CNT는 실제 노출입니다. 기획값을 추가한 경우와 기존 조건만 쓴 경우를 같은 미래 월에서 검증합니다.</p>
<p><strong>혜택 강도의 단위.</strong> 유형은 범주로 유지하고 제시 요율은 수치형으로 입력합니다.
화면에서 7%와 7.5%를 입력하면 계산용 비율은 각각 0.07과 0.075입니다. 기본 판매가에 한도를 적용한 실효율도 별도로 구합니다.
현행 보간용 트리는 등록 요율을 수치로 사용합니다. 별도 후보 모형에서 상한 반영 실효율·단위 혜택액도 검증했습니다. 실험 표는 실제 등록 요율별로 비교하며,
관측하지 않은 요율의 반응에는 인접 요율 간 보간 가정과 비교 표본을 표시합니다.
카드 제공 요율은 기획안에서 직접 입력하며 과거에는 선택된 카드의 실적용률을 해당 옵션의 기획 요율로 간주합니다.
<a href="#rate-interpolation">요율별 계산 예와 중간 요율 검증 범위</a>에서 현재 자료의 한계를 확인할 수 있습니다.
사은품은 종류와 제안가/본품가를 주문 반응에, 매입가를 비용에 사용합니다.</p>
<ol><li><strong>주 분석은 정확 매칭 후 평균 차이로 고정합니다.</strong> 공헌이익과 순주문의 원 단위 차이를 보고합니다.
혜택별로 다른 SKU를 사용하므로 이 값으로 한 상품의 혜택 순위를 만들 수 없습니다.</li>
<li><strong>사전 수요 보정은 민감도 분석으로 둡니다.</strong> 이전 기간에만 학습한 기준 실적 예측을 양쪽 방송에 붙이고,
실제 실적에서 그 예측을 뺀 잔차의 동일 편성 내 차이를 원 추정치와 대조합니다. 회차 수·이력 결측, 직전 등록 행사·경과일의 균형과 이전 주문에 대한 위약 비교를 확인합니다.
당회 실제 카드 사용·시청 노출·취소·반품은 사전 보정에서 제외합니다.</li>
<li><strong>이월과 소수 상품 의존성을 점검합니다.</strong> 선행 행사 후 7·28일 기준을 바꿔 공통 편성을 다시 만들고, SKU 및 분기를 하나씩 제외할 때 차이와 분모가 얼마나 바뀌는지 보고합니다.
셀 대부분이 1:1이므로 SKU별 인과 포리스트, 다중 처치 R-learner, 할인율별 반응곡선을 주 모형으로 선정할 근거가 부족합니다.
기존 부스팅은 실제 집행안의 결과 예측에 사용할 수 있습니다.</li>
<li><strong>현장 검증은 유사 편성 내 무작위 배정으로 설계합니다.</strong> 방송 전 가격·구성·카드 약정·비용 분담을 고정하고,
고지 전 5% 쿠폰 지원과 기본안 유지를 배정합니다. 실제 쿠폰 사용과 관계없이 처음 배정한 방송 전체의 공헌이익을 비교합니다.
착수에 필요한 회차 수는 최소 의미 있는 이익 차이와 쌍별 이익 차이의 변동으로 별도 산정합니다.</li></ol>
<p class="note">설계 근거 · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC2943670/">Stuart, 관측자료의 매칭 설계</a> ·
<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC5124536/">Hernán 외, 배정 시점과 추적 시작의 정렬</a></p></section>"""
