"""Model contract, effective offer depth, and actual broadcast populations for Phase 1."""

import json
from html import escape
from pathlib import Path

import polars as pl

from homeshop_benefit_depth import run as measure_depth
from homeshop_control_overlap import SLOT_QUARTER
from homeshop_model_inventory import model1_counts
from homeshop_observed_increment import run as observed_coupon
from homeshop_psychology_audit import render_psychology_audit
from homeshop_rate_depth_validation import run as validate_depth


SCHEMA = Path(__file__).resolve().parents[1] / "config/homeshop_model_schema.json"
ARM = {"none": "등록 행사 없음", "coupon": "즉시할인 쿠폰", "points": "구매적립", "gift": "구매 사은품"}


def render_model1(inventory, table):
    periods = inventory["periods"]
    mature, train = periods["mature"], periods["final_train"]
    stored = inventory["storage"]["source_panel_parquet"]
    uses = {
        "none": ("해당 없음", "미등록 이력에 활용. 엄격한 대조안 예측은 카드할인 실현 0원으로 한정"),
        "coupon": ("5·7·10·12·15%", "양수 요율 곡선과 중간 요율 검증"),
        "points": ("3·5·7%", "양수 요율 곡선과 중간 요율 검증"),
        "gift": ("품목·제안가", "구성 가치·비용·매칭 EDA. 사은품 강도별 수요 모형 미검증"),
    }
    population = [[ARM[row["arm"]], f'{row["n"]:,}', f'{row["skus"]:,}', *uses[row["arm"]]]
                  for row in inventory["cohorts"] if row["period"] == "mature"]
    samples = table(["대상", "21일 추적 회차", "고유 SKU", "등록 요율", "예측에서의 사용"],
                    population, "모델 1 성숙 방송의 등록 유형별 규모")
    fitted = []
    for row in inventory["pooled"]:
        if row["period"] != "final" or (row["scope"] == "card_zero" and row["arm"] != "none"):
            continue
        name, a, b = row["arm"], row["all_rate_train"], row["held_rate_test"]
        label = "무프로모션 · 카드 0원" if name == "none" else ARM[name]
        method = {"none": "요율 없는 히스토그램 부스팅", "coupon": "순주문·이익 모두 부스팅 후 인접 요율 보간",
                  "points": "순주문은 요율 없는 릿지, 이익은 부스팅 후 보간"}[name]
        fitted.append([label, f'{a["n"]:,} / {a["skus"]:,}', f'{b["n"]:,} / {b["skus"]:,}', method])
    final_fit = table(["최종 예측 대상", "전 요율 최종 적합 · 방송 / SKU", "미래 평가 · 방송 / SKU", "선택한 모델"],
                      fitted, "모델 1의 실제 최종 적합과 평가")
    folds = table(["기간", "대상", "검증 요율", "해당 요율 제외 학습 방송", "실제 평가 방송"],
                  [[("개발" if r["period"] == "development" else "최종"), ARM[r["arm"]], f'{r["rate"]}%',
                    f'{r["train"]["n"]:,}', f'{r["test"]["n"]:,}']
                   for r in inventory["folds"] if r["scope"] == "all_cards"],
                  "중간 요율을 제외하는 회차별 검증 규모")
    return f"""<h3>1. 요율에 따른 예상 순주문·공헌이익</h3>
<p>방송 패널 파일은 {stored['n']:,}행 × {stored['columns']}열({stored['file_bytes']:,}바이트)입니다.
LIVE·ONETV 40·60분 {periods['all_long']['n']:,}회 중 반품 추적 21일을 충족한 <strong>{mature['n']:,}회·{mature['skus']:,}종</strong>이 분석 모수입니다.
아래 등록 유형은 방송당 하나입니다. 카드할인은 어느 행에나 함께 있을 수 있으며 한 SKU는 여러 유형에 나올 수 있습니다.</p>{samples}
<p>최종 학습 기준일은 2026년 8월 1일입니다. 당시 21일 이상 지난 장편 {train['n']:,}회에서 각 대상에 해당하는 회차로 적합했습니다.
쿠폰·적립은 카드 사용 여부를 제한하지 않았습니다. 엄격 대조안과 비교할 때는 행사 쪽도 카드할인 실현 0원 집단에서 재적합합니다.</p>{final_fit}
<p>쿠폰은 검증 때 7·10·12%, 적립은 5%를 각각 과거 학습에서 통째로 뺀 뒤 8~10월의 해당 요율 실적을 평가했습니다.
표의 학습 열은 요율을 다시 모두 넣어 기획안을 점수화하는 최종 모델 기준입니다. 평가 방송 수는 각 유형의 중간 요율 검증을 합친 수입니다.
대조안은 실제 무프로모션 방송 실적으로 평가했습니다. 상세 카드사별 수요곡선과 사은품별 수요곡선은 후속 검증 대상입니다.</p>
<details><summary>각 요율을 실제로 숨겼을 때의 학습·검증 분모</summary>{folds}</details>"""


def render_model2(panel, table):
    c = pl.col
    mature = panel.filter(c("return_observed")).with_columns(quarter=c("BD_START_DT").dt.truncate("1q"))
    controls = mature["is_control"].sum()
    cells = mature.group_by(SLOT_QUARTER).agg(c("is_control").sum().alias("base"),
                                             (~c("is_control")).sum().alias("offer"))
    overlap = cells.filter((c("base") > 0) & (c("offer") > 0))
    observed = observed_coupon(panel)
    full, scored = observed["all_observed"], observed["scored_observed"]
    rows = [
        ["운영 O/X 전체", "미등록·청구할인 0원", "등록 행사 또는 청구할인 양수",
         f"{controls:,} / {mature.height-controls:,}", "실현 기준 분류"],
        ["운영 O/X 동일 편성", "같은 운영 대조군", "같은 운영 행사군",
         f'{overlap["base"].sum()} / {overlap["offer"].sum()}',
         f'공통 편성 {len(overlap)}개 · {overlap["GOODS_CODE"].n_unique()} SKU'],
        ["주 분석 · 등록 5% 쿠폰", "등록 행사 없음 · 카드 사용 허용", "등록 쿠폰 5% · 카드 사용 허용",
         f'{full["base_episodes"]} / {full["trial_episodes"]}', f'{full["cells"]}쌍 · {full["skus"]} SKU'],
        ["동일 비교 · 과거 수요 보정", "미등록 중 사전 이력 보유", "5% 등록 중 사전 이력 보유",
         f'{scored["base_episodes"]} / {scored["trial_episodes"]}', f'{scored["cells"]}쌍 · {scored["skus"]} SKU'],
    ]
    cohorts = table(["질문", "대조 방송", "행사 방송", "대조 / 행사 회차", "추정 범위"], rows,
                    "모델 2의 비교별 대조군과 행사군")
    return f"""<h3>2. 프로모션 O/X에 따른 실측 증분</h3>{cohorts}
<p>추정량은 동일 SKU·채널·시작 시·예정 길이·생방 여부·연도분기 안에서의 행사−대조 평균 차이입니다.
각 편성 조합을 행사 회차 수로 가중하고 SKU 단위로 3,000회 재표본해 95% 구간을 냅니다.
보정 비교는 월초 이전에 21일 추적된 미등록 방송의 예상 기본 수요를 양 군의 실측에서 각각 뺍니다.
무이자 수수료만 발생한 방송은 운영 대조군에 남습니다. 운영 O/X는 사후 카드 사용을 포함한 비교이고, 5% 등록 비교는 쿠폰 등록이라는 한 가지 지원안을 묻습니다.
관측하지 않은 8% 방송의 예측값은 2번 모델의 실측 표본에 추가하지 않습니다.
<a href="#control-overlap">카드만·쿠폰·적립·사은품별 엄격 대조군 수</a> · <a href="#model-plan">대비별 매칭 표본과 이익 차이</a> · <a href="#domain-design">수요 보정 전후의 추정값</a></p>"""


def render_schema_report(panel, directory, source, table):
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    dictionary = "".join("<details><summary>" + escape(group["role"]) + "</summary>" +
                         table(["필드", "자료형·단위", "반영 상태", "정의와 사용 범위"], group["fields"], group["role"]) +
                         "</details>" for group in schema["groups"])
    inventory = model1_counts(panel, directory / "stage2_broadcast_panel.parquet")
    depth = measure_depth(panel, source)
    coverage = depth["summary"]["all"]
    thresholds = table(["총혜택률 기준", "직전 1%p 이내 · 기준 미만", "기준과 일치", "직후 1%p 이내 · 기준 초과"],
                       [[f'{r["threshold"]}%', f'{r["below"]:,}', f'{r["exact"]:,}', f'{r["above"]:,}']
                        for r in depth["threshold_support"]], "등록 조건으로 산출한 총혜택률 문턱 주변 방송 수")
    example = depth["examples"]["same_cash_with_gift_22k"]
    experiment = validate_depth(panel)
    methods = {"locked": "현행 선택", "nominal": "명목 요율 부스팅", "effective_pct": "부스팅 + 실효율",
               "offer_krw": "부스팅 + 단위 혜택액", "both": "부스팅 + 실효율·혜택액"}
    accuracy = table(["평가 기간", "혜택", "모델", "방송 수", "순주문 MAE(건)", "이익 MAE(원)"],
                     [[("최종" if row["period"] == "final" else "개발"), ARM[row["arm"]], methods[row["method"]],
                       row["n_test"], f'{row["net_mae"]:.3f}', f'{row["profit_mae"]:,.0f}']
                      for row in experiment["pooled"]], "등록된 단일 혜택의 상한 반영 실효율·원화 혜택액 검증")
    return f"""<section id="final-schema"><h2>판매 콘텐츠 공통 스키마와 40·60분 방송 모델</h2>
<p>{escape(schema['grain'])} {escape(schema['units'])}</p>
<p><strong>모델 1은 기획안별 예상 실적, 모델 2는 같은 판매 콘텐츠 조건에서 실제로 집행한 두 안의 차이를 산출합니다.</strong>
필드 사전에는 콘텐츠 종류·기본 구성, 결정 전 X, 안별로 바뀌는 혜택 T, 결과 Y가 들어 있습니다.
아래 반값 빈도와 기존 요율 모델의 평가 표본은 40·60분 TV 방송에 해당합니다. <a href="#content-design">TV·온라인의 표본과 모델</a>
‘기획안 산식’과 ‘표시 로그 필요’ 필드는 사전에 값을 제공받을 때 계산하거나 저장할 항목입니다. <a href="../../../config/homeshop_model_schema.json">필드·자료형·단위·사용 상태 전체 사전(JSON)</a></p>
{dictionary}
<h3>총혜택의 크기와 ‘반값’ 표시</h3>
<p>한 고객이 실제 함께 받을 수 있는 본품 1개 조건에서, 기준 정가를 P라 둡니다.
총명목혜택 B = (P − 쿠폰 전 판매가) + 즉시할인 + 카드 청구할인 + 적립 액면 + 사은품 제안가입니다.
<strong>총혜택률은 100×B/P, 혜택 차감 후 잔존율은 100×(P−B)/P</strong>입니다. 카드·적립의 기준 원금과 상한은 약정에 맞춰 각 단계에서 적용합니다.
카드별 선택지가 여러 개면 조합별로 계산합니다. 정가가 확인되지 않은 과거 자료에서는 상품 기준가 대용임을 표시합니다.</p>
<p>총혜택률과 잔존율의 합은 100%여서 모델 1의 한 회귀식에는 둘 중 하나를 씁니다. 모델 2에서는 총혜택률로 어떤 행사를 비교할지 정의할 수 있습니다.
혜택을 바꿨을 때 함께 변하는 이 값을 양 군의 사전 수요 보정 X에 넣으면 추정하려는 효과의 일부가 사라집니다.</p>
<p>기준가와 판매가가 모두 10만 원이고 쿠폰 20% 후 카드 10%가 적용되면 현금 부담은
{example['cash_after_statement_credit_krw']:,}원입니다. 제안가 22,000원 사은품까지 주면 현금 절감률은 {example['cash_saving_pct']:g}%,
액면 총혜택률은 {example['total_face_equivalent_pct']:g}%가 됩니다. 고객이 실제 지불할 금액, 나중에 쓸 포인트, 사은품 제안가와 당사 원가는 구분합니다.</p>
<p>반올림 전 문턱 도달 여부와 50%까지의 거리(%p), 화면에 실제 제시한 숫자·‘반값’ 문구를 각각 저장합니다.
49.75%를 화면에 50%로 보여주는 경우, 계산 문턱과 표시 문턱은 다른 값입니다. 명목 가치가 같을 때 50% 표시만 바꾼 비교가 표현 효과를 검증합니다.</p>
<p>21일 성숙 {coverage['episodes']:,}회에서 본품 1개·등록 조건 기준 총혜택률이 40% 미만인 방송은 {coverage['under_40']:,}회,
40% 이상 50% 미만은 {coverage['40_to_under_50']}회, 50% 이상은 {coverage['50_to_under_60']+coverage['60_or_more']}회입니다.
40%대 한 건은 사은품 제안가 기준입니다. 사전 카드 제공 메뉴와 실제 화면 표시가 없어 네 가지 혜택을 모두 합친 역사적 반값 방송 수는 미상입니다.</p>
<details><summary>10·20·30·50% 전후에 실제 방송이 몇 회 있는가</summary>{thresholds}
<p>등록 혜택을 기준가 대비 액면으로 환산한 값입니다. 정확히 10%인 회차가 많아도, 등록 정책의 요율 집중과 고객의 숫자 선호를 이 빈도만으로 구분할 수 없습니다.</p></details>
<details><summary>상한 적용 후 실효율·단위 혜택액을 넣었을 때의 예측오차</summary>
<p>쿠폰 또는 적립 하나에 대해 상품 1개당 기획 혜택을 재계산했습니다. 중간 등록 요율을 학습에서 빼고 양쪽 관측 요율에서 예측한 뒤 보간합니다.
카드·사은품을 합친 문턱 효과는 이 실험에서 다루지 않았습니다. 개발 이후 앞서 사용한 최종 기간을 재검토한 결과입니다.</p>{accuracy}</details>
{render_psychology_audit(table)}
<p>가격 앞자리 경계(예: 99,900원과 100,000원)와 50% 할인율 경계 역시 별도 가설입니다.
경제가치와 화면 표현을 구분해 수집해야 어느 요인이 반응을 바꿨는지 비교할 수 있습니다.
<a href="https://doi.org/10.1086/429600">가격 앞자리 효과에 관한 원 연구</a></p>
{render_model1(inventory, table)}{render_model2(panel, table)}</section>"""
