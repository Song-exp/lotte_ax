"""Report tested Phase 1 forecast families and proposed comparisons without fitting models."""

import json
from pathlib import Path


REPORT = Path(__file__).resolve().parents[1] / "data/processed/homeshop/stage1_forecast_improvement.json"
CURRENT = {
    ("TV", "decomposition", "units"): "이력 보정 수량과 직접 예측 수량의 평균",
    ("TV", "decomposition", "profit"): "예상 수량 × 상품 기준가 × 수량가중 예상 이익률 + 판매수량 0인 방송의 예상 이익 기여분",
    ("EC", "base", "units"): "기획 전 유입 이력 릿지",
    ("EC", "base", "profit"): "유입·판매·행사 이력 릿지",
    ("ETV", "scaled_boost", "units"): "채널·중분류 규모 보정 부스팅",
    ("ETV", "base", "profit"): "유입·판매·행사 이력 릿지",
}


def render(table, result=None):
    """Render a report fragment from the saved chronological comparison or an in-memory result."""
    if result is None:
        result = json.loads(REPORT.read_text(encoding="utf-8"))
    formulas = {(r["channel"], r["method"]) for r in result["periods"] if r["period"] == "final"}
    tv_count = sum(channel == "TV" for channel, _ in formulas)
    online_count = sum(channel == "EC" for channel, _ in formulas)
    inventory = table(["검증 범위", "실행한 추정 방식", "같은 방식에서 비교한 설계"], [
        ("정보량 기준선", "항상 0, 학습 전체평균, 채널평균",
         "모든 행에 같은 값을 주거나 채널만 아는 경우와 최종 기획 모형을 동일 표본에서 비교"),
        ("TV 장편 방송", "과거 평균·편성 이력 기준식, 히스토그램 그래디언트 부스팅",
         "SKU·채널·길이 평균과 계층적 편성 이력. 부스팅은 기존형, 이력 추가, 기준수량에 대한 배율, 수량·이익 분해를 비교. 수량은 포아송 손실, 부호 있는 이익·이익률은 제곱손실"),
        ("EC·ETV 판매일", "동일 요일 평균, 릿지 회귀, 포아송 회귀, 히스토그램 그래디언트 부스팅",
         "릿지에 유입·성숙 수요·행사 이력, 채널별 분리, 규모 보정, 달력 추세를 각각 적용. 사전 세션 × 세션당 판매량·이익, 요일 이력과 학습 규모를 이용한 부스팅도 비교"),
        ("피처 비교", "동일 예측식을 유지하고 입력 묶음을 교체",
         "TV에서 이전 SKU 편성·상대가격·계절·명절·과거 유사 매출을, 온라인에서 계절·명절 등을 비교. 당회 매출목표를 더한 실험은 기획 전 확정 여부를 확인하는 민감도 분석"),
        ("이전 방송 전환율 분석", "시청 노출 가중 릿지와 제곱·절대오차 손실 부스팅",
         "예상 노출과 주문 전환율의 오차를 검토한 실험. 현재 방송 총주문수량·공헌이익 기준과 평가 단위가 다름"),
        ("등록 쿠폰·적립 요율 분석", "요율 미입력·요율별·연속 실효율 릿지와 요율 미입력·구간보간 부스팅",
         "실제로 관측한 중간 요율을 훈련에서 숨기고 미래 순주문 건수와 이익을 평가. 기획안별 기대실적의 검증이며, O/X 집단의 인과 증분은 2단계 실측 비교에서 추정"),
    ], "1단계 예측식과 별도 전환율·요율 실험")
    live = []
    for r in result["decisions"]:
        channel, target = r["channel"], r["target"]
        selected = r["method"] if r["adopt"] else "base"
        target_label = "공헌이익" if target == "profit" else "총주문수량" if channel == "TV" else "표본 순판매수량"
        if channel != "TV" and target == "profit":
            target_label = "표본 공헌이익"
        live.append((channel, target_label, CURRENT.get((channel, selected, target), selected),
                     f"{(r['nmae'] if r['adopt'] else r['base_nmae']):.2f}%",
                     f"{(r['bias_pct'] if r['adopt'] else r['base_bias_pct']):+.2f}%"))
    selection = table(["콘텐츠", "산출값", "피처 발굴 단계의 채택식", "정규화 MAE", "기간 총량 편향"], live,
                      "트리 계열 비교에 앞서 선택한 채널·목표별 기준 모형")
    candidates = table(["다음 검증 후보", "기획 시점의 산출식", "개선 가능성과 확인할 한계"], [
        ("EC·ETV · 채널·중분류 계층 음이항 회귀",
         "예상 표본 순수량 = 기획 전 예상 세션 × exp(요일·등록 유형·요율·상한 효과 + 채널·중분류별 절편). 자료가 적은 집단의 절편과 혜택 계수를 전체 추정치 쪽으로 수축한다.",
         "같은 조건에서도 일별 수량 분산이 평균을 넘는지 점검하고 포아송과 음이항을 같은 평균식으로 비교한다. 분산만 더 잘 맞으면 평균오차는 그대로일 수 있다. 표본 수량 0인 날의 비율과 예측구간 포함률도 확인한다."),
        ("TV · 시간 순서를 고정한 CatBoost",
         "현재 채택안과 같은 입력·수량 및 단위이익 분해를 유지하고 부스팅 구현만 바꾼다. 다음 비교에서 SKU·협력사의 이전 실적을 별도 추가한다. 수량은 포아송 손실, 단위이익률은 수량가중 제곱손실로 조건부 평균을 학습한다.",
         "다수 SKU·협력사의 편성·혜택 조합을 학습할 여지가 있다. 학습 순서를 방송일시로 고정하고, 목표값 기반 범주 통계는 각 행의 기준일까지 추적 완료된 과거 방송으로 직접 계산한다. 동시 방송의 실적을 서로 참조하지 않는다. 신규·반복 SKU 성능을 나눠 본다."),
        ("TV · 혜택별 실효율 스플라인 회귀",
         "기대 총주문수량 = 과거 기준수량 × exp(편성·상품 조건 + 혜택 유형별 실효율 곡선). 지원 요율과 상한으로 한 개 구매 시 실효율을 구하고, 완만한 곡선의 복잡도를 제한한다. 이익은 검증된 단위이익 분해를 유지해 수량 모형 교체 효과를 비교한다.",
         "쿠폰·적립 요율의 중간 구간에서 예측이 부드러워지는지 검증한다. 관측 요율이 적은 적립은 직선과 먼저 비교한다. 등록 요율 하나를 통째로 숨긴 미래 기간의 오차를 확인하고, 같은 SKU에 비교자료가 적은 구간을 표시한다."),
    ], "다음 1단계 검증 후보와 기대수량·이익의 산출 방식")
    zeros = {}
    for channel in ("EC", "ETV"):
        counts = [r for r in result["sparsity"] if r["channel"] == channel]
        zeros[channel] = (sum(r["zero_units"] for r in counts), sum(r["test_n"] for r in counts))
    return f"""<h3 id="model-trial-inventory">피처 발굴 단계에서 실행한 예측식</h3>
<p>같은 기본 피처로 트리 계열을 비교한 뒤 EDA 피처를 추가한 실험은 <a href="홈쇼핑_1단계_트리모델_비교.html">1단계 트리 모델 비교 보고서</a>에서 확인할 수 있다.</p>
<p>앞선 방송·온라인 기대수량과 공헌이익 비교에서는 TV 예측식 {tv_count}종, 온라인 예측식은 채널당 {online_count}종을 평가했다.
TV는 편성·SKU 이력으로 보정한 수량·이익 분해식을 두 목표에 채택했다. EC는 두 목표 모두 기존 릿지를 유지했다.
ETV는 수량에 규모 보정 부스팅을 채택하고 이익은 기존 릿지를 유지했다.</p>
{inventory}{selection}
<details><summary>본 비교에 포함된 예측식의 구성</summary>
<p>TV 6종은 과거 평균, 편성·행사별 과거 기준식, 히스토그램 부스팅 계열 4종(기존 모형, 편성 이력 추가, 기준 대비 배율·이익 보정, 수량·단위이익 분해)이다.
온라인 11종은 동일 요일 단순식 1종, 릿지 기반 7종(기존 모형, 규모 보정, 시간 추세, 채널별 독립 학습, 사전 유입당 반응,
학습한 유입 × 반응, 동일 요일 이력), 포아송 회귀 기반 유입·이익 분해 1종, 히스토그램 부스팅 2종(규모 보정, 동일 요일 이력·규모 보정)이다.
항상 0·전체평균·채널평균은 이 목록 외의 정보량 기준선이다.
<a href="stage1_forecast_improvement.json">모형별 실제 평가 기록</a> · <a href="../../../tools/homeshop_forecast_improvement.py">비교 실행 코드</a> ·
<a href="../../../tools/homeshop_dose_regression.py">별도 요율 검증 코드</a></p></details>
<p>후속 기간 중 표본 순판매수량이 0인 판매일·중분류 행은 EC {zeros['EC'][1]:,}행 중 {zeros['EC'][0]:,}행,
ETV {zeros['ETV'][1]:,}행 중 {zeros['ETV'][0]:,}행이었다. 낮은 수량에서 하루 1~2개의 차이도 정규화 오차에 크게 반영된다.
온라인 첫 후보는 집단별 실적을 부분적으로 공유하고 판매수량의 분산까지 추정한다. 별도 구조적 0의 존재는 이 빈도만으로 판별할 수 없다.
TV에서는 기존과 같은 입력에서 예측 알고리즘을 먼저 바꾸고, 연속 요율의 응답 곡선도 별개로 비교할 수 있다.</p>
<h3>피처 발굴 당시 제안한 후속 실험</h3>{candidates}
<p>계층 음이항과 스플라인 후보는 현재 설치된 SciPy의 우도 최적화 및 scikit-learn의 스플라인·포아송 회귀를 활용할 수 있다.
후속 트리 비교는 LightGBM·CatBoost를 공통 입력으로 평가한다. 위 표의 수량·단위이익 분해형 CatBoost는 직접 수량과 이익을 추정하는 트리 비교와 다른 실험 설계다.
21일 실적 추적 조건은 입력 생성 단계에서 별도로 적용한다.
음이항 모형은 훈련에서 추정한 분산계수 α를 사용해 조건부 분산을 μ + αμ²로 둔다. 온라인의 방문량은 행사 시작 전 이력으로
예측하고 미등록일은 판매일 시작 전에 고정한다. 방송은 각 기준일보다 21일 앞서 종료된 방송의 확정 실적을 쓴다.
<a href="https://www.statsmodels.org/stable/generated/statsmodels.genmod.families.family.NegativeBinomial.html">음이항 모형 사양</a> ·
<a href="https://catboost.ai/docs/en/references/training-parameters/common#has_time">CatBoost 시간 순서 옵션</a> ·
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html">스플라인 기저 함수</a></p>
<p>세 개발기간을 시간순으로 사용해 후보와 수축 강도를 고정한 뒤, 기존 교차기간과 후속기간의 동일 행에서 현재 적용식과 비교한다.
7개 중분류 동등가중 정규화 MAE, 개수·원 단위 MAE, 총량 편향, 온라인 완결 행사 합계를 확인한다. 변화의 95% 구간은
TV에서 SKU, 온라인에서 판매 주 단위로 계산한다. 이미 확인한 기간에서의 개선은 재현성 점검으로 해석하고, 이후 새로 확보한 기간을 독립 검증에 사용한다.</p>"""
