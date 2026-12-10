"""Assemble the model selection and evaluation chapters from the archived experiments."""

from html import escape
import json
from statistics import mean


DOMAINS = ("TV", "EC", "ETV")
TARGETS = {"units": "수량", "profit": "공헌이익"}
FAMILIES = {
    "cart": "단일 결정트리", "forest": "랜덤 포레스트", "extra": "엑스트라 트리",
    "gbr": "그래디언트 부스팅", "hist": "히스토그램 부스팅",
    "lightgbm": "LightGBM", "catboost": "CatBoost",
}
VARIANTS = {"current": "기존", "planned_units": "예상수량", "expected_viewers": "예상 노출", "both": "둘 다"}
DEV = ("chuseok25", "seollal26", "development")


def _table(columns, rows):
    head = "".join(f'<th scope="col">{escape(str(col))}</th>' for col in columns)
    lines = []
    for first, *cells in rows:
        body = "".join(f"<td>{escape(str(value))}</td>" for value in cells)
        lines.append(f'<tr><th scope="row">{escape(str(first))}</th>{body}</tr>')
    return f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(lines)}</tbody></table></div>'


def _tree_tables(study):
    decisions = {(d["channel"], d["target"]): d for d in study["decisions"]}
    metrics = {(r["period"], r["channel"], r["target"], r["method"], r["features"]): r["macro"]
               for r in study["periods"]}
    ranking, shortlisted = [], []
    for channel in DOMAINS:
        for target, label in TARGETS.items():
            scope = f"{channel} · {label}"
            d = decisions[channel, target]
            means = {model: mean(metrics[p, channel, target, model, "basic"] for p in DEV)
                     for model in FAMILIES}
            winner = min(means, key=lambda k: (means[k], k))
            if d["family"] != winner:
                raise ValueError(f"기본 피처 우승 후보 불일치: {scope}")
            ranking.append([scope, *[f"{v:.2f}" for v in means.values()]])
            lo, hi = d["interval"]
            shortlisted.append([scope, FAMILIES[winner], f'{d["dev_basic"]:.2f} / {d["dev_enriched"]:.2f}',
                                "이력 추가" if d["features"] == "enriched" else "기본",
                                f'{d["final_candidate"]:.2f} / {d["final_incumbent"]:.2f}',
                                f"{lo:+.2f} ~ {hi:+.2f}", "후보 채택" if d["adopt"] else "기존식 유지"])
    return (
        _table(["콘텐츠·목표", *FAMILIES.values()], ranking),
        _table(["콘텐츠·목표", "우승 후보", "개발 오차 기본 / 이력 추가 (%)", "선택 피처",
                "후속 오차 후보 / 기존식 (%)", "후보−기존식 95% 구간 (%p)", "판정"], shortlisted),
    )


def render_models(directory):
    def load(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    adopted = load("stage1_adopted_model.json")
    trees = load("stage1_tree_comparison.json")
    tv_plan = load("stage1_tv_plan_ablation.json")
    online_plan = load("stage1_online_plan_ablation.json")
    tv_folds = {r["period"]: r for r in tv_plan["folds"]}
    online_folds = {r["period"]: r for r in online_plan["folds"]}
    folds = []
    for period, role in (("audit25", "별도 교차 확인"), ("chuseok25", "개발 1"), ("seollal26", "개발 2"),
                         ("development", "개발 3"), ("final", "최종 후속 평가")):
        tv, web = tv_folds[period], online_folds[period]
        folds.append([role, f'{web["test_start"]} ~ {web["test_end"]}',
                      f'{tv["train_n"]:,} / {tv["test_n"]:,}', f'{web["train_n"]:,} / {web["test_n"]:,}'])
    fold_table = _table(["용도", "평가 기간", "TV 학습 / 평가 (방송)", "EC·ETV 합산 학습 / 평가 (행)"], folds)
    ranking, shortlist = _tree_tables(trees)
    scores = {(r["channel"], r["target"]): r for r in adopted["scores"]}
    experiments = {(r["channel"], r["target"], r["variant"]): r["nmae"]
                   for doc in (tv_plan, online_plan) for r in doc["scores"] if r["period"] == "final"}
    evidence = {(r["channel"], r["target"]): r
                for doc in (tv_plan, online_plan) for r in doc["decisions"]}
    adopted_inputs = {(r["channel"], r["target"]): r["extra_numeric"] for r in adopted["decisions"]}
    feature_rows = []
    for ch in DOMAINS:
        for target, label in TARGETS.items():
            d = evidence[ch, target]
            numbers = [f"{experiments[ch, target, variant]:.2f}" for variant in VARIANTS]
            choice = "판매예상수량 추가" if "SALE_EXPT_CQTY" in adopted_inputs[ch, target] else "기존 입력"
            lo, hi = d["ci_vs_current_pp"]
            feature_rows.append([f"{ch} · {label}", *numbers, VARIANTS[d["variant"]], f"{lo:+.2f} ~ {hi:+.2f}", choice])
    features = _table(["콘텐츠·목표", "기존", "+ 예상수량", "+ 예상 노출", "+ 둘 다", "개발 선택",
                       "선택−기존 95% 구간 (%p)", "최종 적용"], feature_rows)
    perf = []
    for ch in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        for target, label in TARGETS.items():
            d = scores[ch, target]
            natural = f'{d["mae"]:.2f}개' if target == "units" else f'{d["mae"]:,.0f}원'
            perf.append([f'{ch} · {label}', f'{d["n"]:,}', f'{d["pooled_nmae"]:.2f}%',
                         f'{d["previous_nmae"]:.2f}%', f'{d["nmae"]:.2f}%',
                         f'{d["relative_reduction_pct"]:.2f}%', natural])
    performance = _table(["콘텐츠·목표", "평가 행", "학습 평균 기준선", "기획피처 실험 전 채택식",
                          "최종 채택식", "기준선 대비 상대 오차 감소", "최종 원단위 MAE"], perf)

    return f"""<section id="training"><h2>학습 기간과 모델 선택</h2>
<p>TV는 방송 한 회, 온라인은 채널×중분류×판매일 한 행에서 수량과 공헌이익을 예측한다.
LIVE와 ONETV는 같은 TV 학습 자료를 쓴다. EC와 ETV는 온라인 자료를 함께 학습하고 목표별로 사용할 식을 선택한다.</p>
<h3>시간 순서로 검증한 다섯 구간</h3>
{fold_table}
<p>각 구간은 별도로 모델을 적합한다. TV의 학습 이력은 해당 방송 월 초, 평가 이력은 평가 시작일 기준으로 고정한다.
판매·이익 이력에는 그 시점에서 21일의 취소·반품 추적이 끝난 방송만 넣는다. 온라인은 행사 시작일, 미등록은 판매일을 기획 기준일로 둔다.
가장 이른 평가 기획일보다 21일 넘게 앞선 판매일까지 학습에 허용하고 같은 행사가 학습·평가 양쪽에 걸치는지 검사한다.</p>
<h3>기존식과 일곱 트리 후보</h3>
<p>먼저 과거 평균·지도학습식·수량 및 이익 분해 후보를 비교해 TV의 수량·마진 분해식과 ETV의 규모 보정 수량식을 선택했다.
EC 수량과 EC·ETV 이익에는 기존 릿지가 남았다. 이 식들을 교체할 후보를 찾기 위해 일곱 트리를 같은 기본 피처로 학습했다.
범주값은 학습자료로 원핫 인코딩하고, 수치 결측은 학습 중앙값과 결측 표시로 처리했다.</p>
<details><summary>일곱 트리의 기본 피처 비교 · 개발 3기간 평균 NMAE (%)</summary>{ranking}</details>
<p>채널·목표별 개발 NMAE가 가장 낮은 트리 하나를 남긴 뒤, 같은 트리에 이력을 추가한 버전을 비교했다.
TV 추가 후보에는 SKU 직전 실적·방송 간격·편성 수량과 마진·상한 적용 혜택률이, 온라인에는 과거 세션·정산 수량/이익·행사 빈도가 들어갔다.</p>
{shortlist}
<p>교체 조건은 개발 평균과 별도 교차 구간에서 모두 기존식보다 낮은 오차, 그리고 후속 구간에서 ‘후보−기존식’ 오차 차이의
95% 구간 상한이 0 미만인 것이다. 중분류 안에서 TV는 SKU, 온라인은 판매 주를 단위로 1,500회 재표집했다.
후보 트리 여섯 개 모두 교체 기준에 미달해 기존식을 다음 피처 검증의 출발점으로 삼았다.</p>
<p>ETV 수량의 트리 후보 1위였던 CatBoost는 동일 피처로 자체 범주 처리도 재시험했다.
원핫 입력에서 자체 처리로 바꾸면 개발 평균 NMAE는 58.08%에서 58.42%로 커지고, 후속 오차는 55.22%에서 55.12%로 줄었다.
규모 보정 부스팅의 후속 오차는 55.10%였다. <a href="홈쇼핑_1단계_모델선택과_피처개선.html#encoding">범주 인코딩 비교 기록</a></p>
<h3>최종식의 입력과 산출 방식</h3>
<ul><li><strong>TV LIVE·ONETV.</strong> X는 상품 중분류·기준가·채널·길이·시각·생방송 여부·시즌·사전 편성 및 SKU 이력·판매예상수량이다.
T는 등록 혜택 유형, 쿠폰 구분, 요율, 상한이며 사은품은 등록 여부를 반영한다.
총주문상품수량은 ‘부스팅 직접 예측’과 ‘과거 기준수량 × 부스팅 보정 배수’의 평균이다. 기준수량 이력이 없으면 학습 평균을 쓴다.
공헌이익은 예상 수량 × 기준가 × 예측 마진율에 수량 0건의 이익 보정항을 더한다. 두 수량 구성요소는 포아송 손실, 마진은 판매수량 가중 제곱오차로 학습한다.</li>
<li><strong>온라인 EC·ETV.</strong> X는 채널·중분류·요일·달력과 사전 이력, T는 등록 혜택 유형·요율·상한·쿠폰 구분·사은품 표시가다.
EC 표본 순수량은 유입 이력을 포함한 릿지, ETV 표본 순수량은 채널×중분류의 과거 규모로 목표를 나눈 뒤 포아송 부스팅으로 학습해 원래 규모를 복원한다.
두 채널의 표본 공헌이익은 유입·정산 수요/이익·행사 이력을 결합한 릿지다. 릿지는 추가 수치 이력을 학습 중앙값으로 보완·표준화하며, ETV 부스팅은 범주 열을 범주형으로 지정한다.</li></ul>
<p>미등록안은 같은 시점의 X를 고정하고 T와 그에 의존하는 피처를 미등록 기준으로 다시 계산해 예측한다.
기획안에서 관측하지 않은 조건의 예측은 시나리오 값으로 보관한다. 매칭의 실적 근거에는 실제로 집행한 회차와 판매일만 쓴다.</p>
<p class="sources"><a href="stage1_forecast_improvement.json">기존식 선정 실험</a> · <a href="stage1_tree_comparison.json">트리 후보 전 점수</a> ·
<a href="../../../tools/homeshop_forecast_improvement.py">최종식 실행 코드</a> · <a href="../../../tools/homeshop_tv_demand_candidates.py">TV 분해식</a></p></section>
<section id="features"><h2>최종식에서 검증한 기획 피처</h2>
<p>알고리즘과 평가 행을 고정하고 입력만 바꿨다. TV의 예상수량은 편성 원천 <code>SALE_EXPT_CQTY</code>다.
예상 노출은 기획일 전에 끝난 같은 채널·시각대·길이 방송의 과거 평균이며, 동일 편성 이력이 없으면 과거 전체 평균을 썼다.
온라인은 같은 채널·중분류·요일에서 이전 최대 8회의 정산 순수량과 세션을 대리변수로 만들었다.
동일 요일 관측이 3회 미만이면 각각 최근 정산 28일 수요와 7일 세션 평균으로 보완했다.</p>
<p>아래 네 입력 조합의 수치는 같은 후속 평가 구간의 NMAE(%)다. 개발기간 평균이 가장 좋은 조합을 고른 뒤 앞의 교차·재표집 기준으로 확인했다.</p>
{features}
<p class="callout"><strong>채택 결정.</strong> TV 수량·이익에 판매예상수량을 넣었다.
혜택 결정 전에 해당 값이 정해진다는 업무 정의를 따랐다. 원천에는 변경 시각과 과거 편성 버전이 없다.
온라인은 기존 입력으로 확정했다. ETV 이익의 예상 세션도 실험 기준을 통과했지만, 최종 범위를 정할 때 ‘TV만 추가’를 선택했다.</p>
<p class="sources"><a href="stage1_tv_plan_ablation.json">TV 네 조합 실험</a> · <a href="stage1_online_plan_ablation.json">온라인 네 조합 실험</a></p></section>
<section id="performance"><h2>최종 수량·공헌이익 예측 성능</h2>
<p>{adopted["test_start"]} ~ {adopted["test_end"]}의 실집행안 예측을 정산 실적과 대조했다. 기준선은 TV 또는 온라인 각각의 학습 전체에서
구한 목표별 평균 한 값이다. 원단위 MAE는 절대오차의 평균이며, NMAE는 행마다 절대오차를 <em>학습기간</em>의 실적 절댓값 평균으로 나눈다.
TV는 동일 SKU 학습 실적 3건 이상이고 평균 규모가 양수일 때 SKU 기준, 그 외에는 상품 중분류 기준이다. 온라인은 채널×중분류 규모를 쓴다.
중분류 안에서 정규화 오차를 평균한 뒤 일곱 중분류를 동등하게 평균해 백분율로 표시한다.</p>
{performance}
<p>TV 합계는 아래 LIVE·ONETV를 포함한다. 상대 오차 감소율은 100 × (1 − 최종 NMAE ÷ 기준선 NMAE)다.
이 후속 구간은 모델 교체 판단과 기획 피처 검토에도 쓰였다. 완전히 새로운 기간에서의 성능은 후속 편성 정산 후 확인할 수 있다.</p>
<p class="sources"><a href="stage1_adopted_model.json">최종 채택식과 지표</a> · <a href="stage1_adopted_forecasts.parquet">평가 행별 예측·실적·분모</a> ·
<a href="../../../tools/homeshop_scaled_error.py">평가 분모 산식</a></p></section>"""
