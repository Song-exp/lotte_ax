"""Render the Phase 1 forecast comparison, selection and limits of daily online demand."""

from html import escape

from homeshop_candidate_report import CATEGORY_NAMES, num
from homeshop_online_demand_candidates import LABELS as ONLINE_MODELS


NAMES = {
    **ONLINE_MODELS, "base": "기존 모형", "history": "SKU·편성 이력 부스팅",
    "tv_slot_prior": "편성·행사별 이력과 SKU 실적 보정",
    "residual": "이력 기준수량에 대한 배율 보정", "decomposition": "수량·판매단위 이익 분해",
    "online_history_ridge": "동일 요일 수요·유입 이력 릿지", "online_poisson": "유입 × 단위수요 × 단위이익",
    "online_scaled_boost": "동일 요일 이력·규모 보정 부스팅",
}
PERIODS = {"chuseok25": "2025년 8~10월", "seollal26": "2026년 1~3월",
           "development": "2026년 5~7월¹", "final": "후속 8~10월", "audit25": "교차 확인 2025년 2~4월"}


def method(channel, name):
    if name in {"naive", "online_weekday_history"}:
        return "동일 SKU·채널·길이 과거 평균" if channel == "TV" else "동일 요일 과거 평균"
    return NAMES.get(name, name)


def target_name(channel, target):
    if target == "profit":
        return "공헌이익"
    return "총주문수량" if channel == "TV" else "표본 순판매수량"


def native(value, target):
    return f"{num(value, 2)}개" if target == "units" else f"{num(value)}원"


def render_low_information(baselines, table):
    if not baselines or not baselines.get("scores"):
        return ""
    grouped = {}
    for r in baselines["scores"]:
        grouped.setdefault((r["channel"], r["target"]), {})[r["method"]] = r
    stages = {
        "zero": "항상 0", "pooled_mean": "학습 전체평균", "channel_mean": "학습 채널평균",
        "naive": "기존 단순식", "incumbent": "기존 예측모형", "retained": "최종 채택안",
    }
    summary_rows, detail_rows = [], []
    for channel in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        is_tv = channel in {"TV", "LIVE", "ONETV"}
        label = "TV 통합" if channel == "TV" else channel
        for target in ("units", "profit"):
            rows = grouped.get((channel, target))
            if not rows:
                continue
            outcome = target_name("TV" if is_tv else channel, target)
            zero, pooled = rows["zero"], rows["pooled_mean"]
            summary_rows.append((label, outcome, num(zero["n"]),
                                 *[num(rows[k]["nmae"], 2) for k in ("zero", "pooled_mean", "incumbent", "retained")],
                                 num(zero["relative_reduction_pct"], 2), num(pooled["relative_reduction_pct"], 2)))
            scope = "TV 방송" if is_tv else "온라인 판매일"
            information = {
                "zero": "학습·편성 정보 없이 모든 행에 0",
                "pooled_mean": f"학습 {scope} 전체의 목표 평균",
                "channel_mean": "학습 중 해당 판매채널의 목표 평균",
                "naive": method("TV" if is_tv else channel, "naive"),
                "incumbent": "기존 방송 수량·이익 부스팅" if is_tv else "기존 온라인 이력 릿지",
                "retained": "아래의 콘텐츠·목표별 채택 결과",
            }
            for key, title in stages.items():
                row = rows[key]
                constant = 0 if key == "zero" else row.get("constant")
                if constant is not None:
                    constant_text = native(constant, target)
                elif key == "channel_mean" and channel == "TV":
                    constant_text = "LIVE·ONETV별 상수"
                else:
                    constant_text = "행별 예측"
                detail_rows.append((label, outcome, title, num(row["train_n"]), constant_text, native(row["mae"], target),
                                    num(row["nmae"], 2), information[key]))
    summary = table(["채널", "목표", "평가 행", "항상 0 오차(%)", "전체평균 오차(%)", "기존 모형 오차(%)",
                     "채택안 오차(%)", "0 대비 상대 감소율(%)", "전체평균 대비 상대 감소율(%)"], summary_rows,
                    "평가 채널·목표별 상수 예측, 기존 모형, 최종 채택안의 정규화 절대오차")
    detail = table(["채널", "목표", "예측 방식", "학습 행¹", "예측 상수", "평균 절대오차", "정규화 오차(%)",
                    "사용한 정보"], detail_rows, "정보량별 예측 상수와 수량·금액 단위 오차의 근거")
    category_details = []
    for channel in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        label = "TV 통합" if channel == "TV" else channel
        breakdown = [r for r in baselines.get("categories", []) if r["channel"] == channel]
        if breakdown:
            category_rows = [(CATEGORY_NAMES.get(r["category"], r["category"]),
                              target_name("TV" if channel in {"LIVE", "ONETV"} else channel, r["target"]),
                              num(r["n"]), num(r["zero_nmae"], 2), num(r["pooled_mean_nmae"], 2),
                              num(r["retained_nmae"], 2), num(r["zero_reduction_pct"], 2), num(r["mean_reduction_pct"], 2))
                             for r in sorted(breakdown, key=lambda r: (r["category"], r["target"] != "units"))]
            category_table = table(["중분류", "목표", "평가 행", "항상 0 오차(%)", "전체평균 오차(%)", "채택안 오차(%)",
                                    "0 대비 상대 감소율(%)", "전체평균 대비 상대 감소율(%)"],
                                   category_rows, f"{label} 중분류별 상수 예측과 채택안의 정규화 오차")
            category_details.append(f"<details><summary>{label} 중분류별 상수 기준과 채택안 비교</summary>{category_table}</details>")
    onetv = grouped.get(("ONETV", "units"))
    reference_note = ""
    if onetv and onetv["zero"]["nmae"] < onetv["pooled_mean"]["nmae"]:
        reference_note = (f'ONETV 수량에서는 항상 0의 오차가 {num(onetv["zero"]["nmae"], 2)}%, TV 전체평균의 오차가 '
                          f'{num(onetv["pooled_mean"]["nmae"], 2)}%였다. 채널별 판매 규모가 다르면 전체평균 예측이 '
                          '0 예측보다 더 크게 빗나갈 수 있다.')
    return f"""<h4 id="no-information-baseline">정보를 얼마나 사용하면 예측 오차가 줄어드는가</h4>
<p>2026년 8~10월 같은 평가 행에서 네 가지 예측을 비교했다. ‘항상 0’은 수요와 이익을 모두 0으로 놓는 기준점이다.
‘전체평균’은 이전에 판매 실적이 확정된 학습 행의 평균 한 값만 알고, 이번 상품·채널·행사에 관한 정보가 없을 때의 예측이다.
TV는 LIVE와 ONETV의 방송당 실적을 모아 그 평균을 구했다. EC·ETV는 두 채널의 중분류·일별 표본 실적을 모아 별도의 평균을 구했다.</p>
{summary}
<p>오차는 7개 중분류에 같은 비중을 준 정규화 MAE다. 값이 작을수록 실제 실적에 가깝다. 감소율은
(비교 기준의 오차 − 채택안 오차) ÷ 비교 기준의 오차 × 100이다. 전체평균 대비 감소율은 기획 정보와 과거 이력을 반영하는
1단계 예측의 총 개선을 보여준다. 바로 아래 ‘채널별 기존 예측모형 대비 개선폭’은 이미 운영 후보였던 예측식을 교체해 얻은 추가 개선을 보여준다.
TV 통합은 LIVE·ONETV 두 채널의 방송을 함께 평가한 값이다. {reference_note}</p>
<details><summary>학습 행과 예측 상수, 채널평균·기존 단순식을 포함한 개수·원 단위 오차</summary>
{detail}<p>¹ 학습 행은 기준값을 계산하거나 모형을 적합할 때의 학습 표본 크기다. 온라인 기존 단순식은 판매일별로 행사 기획 시점에 확인된 같은 요일 이력을 조회하며, 이력이 부족한 경우 학습 평균을 사용한다. 상수를 사용하는 예측은 같은 값을 해당 평가 행에 적용했다.
평균 절대오차는 각 방송·판매일의 오차를 실제 개수나 원 단위로 평균한 값이다. 온라인 수량과 이익은 주문 표본 기준이다.</p></details>
{''.join(category_details)}"""


def render(result, table):
    """Return a self-contained report fragment using the existing accessible table renderer."""
    decisions = result["decisions"]
    categories = result["categories"]
    periods = result["periods"]
    sparsity = result["sparsity"]
    campaigns = result["campaigns"]
    selected = {(r["channel"], r["target"]): r for r in decisions}
    totals = {}
    for r in categories:
        key = (r["channel"], r["target"])
        totals[key] = totals.get(key, 0) + int(r["nmae"] is not None)
    retained = table(["채널", "평가 행", "목표", "기존 정규화 오차(%)", "채택안 정규화 오차(%)",
                      "감소폭(%p)", "상대 감소율(%)"],
                     [[r["CHANNEL"], num(r["n"]), target_name("TV" if r["CHANNEL"] in {"LIVE", "ONETV"} else r["CHANNEL"], r["target"]),
                       num(r["baseline"], 2), num(r["retained_forecast"], 2), num(r["reduction_pp"], 2),
                       num(r["relative_reduction_pct"], 2)] for r in result["by_format"]],
                     "채널별 베이스라인 대비 최종 채택안의 오차 감소폭")
    main, original = [], []
    for r in decisions:
        channel, target = r["channel"], r["target"]
        lower, upper = r["interval"] or (None, None)
        main.append((channel, target_name(channel, target), method(channel, r["method"]), num(r["base_nmae"], 2),
                     num(r["nmae"], 2), num(r["delta_pp"], 2, True),
                     f"{num(lower, 2, True)} ~ {num(upper, 2, True)}",
                     f"{r['better_categories']} / {totals.get((channel, target), 0)}",
                     "후보 채택" if r["adopt"] else "기존 유지"))
        original.append((channel, target_name(channel, target), native(r["base_mae"], target),
                         native(r["mae"], target), num(r["naive_nmae"], 2), num(r["base_dev_nmae"], 2),
                         num(r["dev_nmae"], 2), num(r["base_bias_pct"], 2, True), num(r["bias_pct"], 2, True)))
    summary = table(["콘텐츠", "목표", "사전 선택 후보", "기존 오차(%)", "후보 오차(%)", "변화(%p)",
                     "변화의 95% 구간(%p)", "오차 감소 중분류", "적용 판단"], main, "후속 기간 목표별 후보 검증")
    raw = table(["콘텐츠", "목표", "후속 기존 MAE", "후속 후보 MAE", "후속 단순식 오차(%)",
                 "이전 3구간 기존 오차(%)", "이전 3구간 후보 오차(%)", "후속 기존 편향(%)", "후속 후보 편향(%)"],
                original, "단순식 대비 및 실제 수량·금액 단위 오차")

    groups = []
    for channel in dict.fromkeys(r["channel"] for r in decisions):
        rows = []
        for r in categories:
            if r["channel"] != channel:
                continue
            target = r["target"]
            rows.append((CATEGORY_NAMES.get(r["category"], r["category"]), target_name(channel, target),
                         num(r["test_n"]), num(r["base_nmae"], 2), num(r["nmae"], 2), native(r["mae"], target)))
        grid = table(["중분류", "목표", "평가 건", "기존 오차(%)", "후보 오차(%)", "후보 MAE"], rows,
                     f"{channel} 중분류별 후속 기간 오차")
        groups.append(f"<details><summary>{escape(channel)} 중분류별 오차</summary>{grid}</details>")

    sparse_rows = [(r["channel"], CATEGORY_NAMES.get(r["category"], r["category"]), num(r["test_n"]),
                    num(r["mean_units"], 2), num(r["median_units"], 1), num(r["zero_units"]))
                   for r in sparsity]
    sparse_table = table(["콘텐츠", "중분류", "평가 행", "평균 판매수량(개)", "중앙값(개)", "판매수량 0인 행"],
                         sparse_rows, "후속 판매일의 실제 판매수량 분포")
    high_errors = []
    for channel in ("EC", "ETV"):
        rows = [r for r in categories if r["channel"] == channel and r["target"] == "units" and r["nmae"] is not None]
        if rows:
            worst = max(rows, key=lambda r: r["nmae"])
            high_errors.append(f"{channel} {escape(CATEGORY_NAMES.get(worst['category'], worst['category']))} "
                               f"{num(worst['nmae'], 1)}%")
    worst_text = ("채널별로 수량 후보의 오차가 가장 컸던 품목은 " + ", ".join(high_errors) + "였다. ") if high_errors else ""

    history = {}
    for r in periods:
        key = (r["channel"], r["target"], r["method"])
        history.setdefault(key, {})[r["period"]] = r
    period_names = [p for p in PERIODS if any(p in series for series in history.values())]
    historic_rows = [
        (channel, target_name(channel, target), method(channel, choice),
         *[num(series.get(p, {}).get("macro"), 2) for p in period_names])
        for (channel, target, choice), series in history.items()
    ]
    grid = table(["콘텐츠", "목표", "예측식", *[PERIODS[p] for p in period_names]],
                 historic_rows, "시간 구간별 모든 후보의 중분류 동등가중 정규화 오차")

    audit_section = ""
    if "audit25" in period_names:
        audit_rows, not_repeated = [], []
        for r in decisions:
            channel, target, candidate = r["channel"], r["target"], r["method"]
            baseline = history[channel, target, "base"]["audit25"]
            check = history[channel, target, candidate]["audit25"]
            past_delta = check["macro"] - baseline["macro"]
            if candidate != "base" and r["interval"][1] < 0 and past_delta >= 0:
                not_repeated.append(f"{channel} {target_name(channel, target)}")
            audit_rows.append((channel, target_name(channel, target), method(channel, candidate), num(check["n"]),
                               num(baseline["macro"], 2), num(check["macro"], 2), num(past_delta, 2, True),
                               num(r["delta_pp"], 2, True), "후보 채택" if r["adopt"] else "기존 유지"))
        audit_grid = table(["콘텐츠", "목표", "사전 선택 후보", "교차 평가 행", "교차 기존(%)", "교차 후보(%)",
                            "교차 변화(%p)", "후속 변화(%p)", "최종 판단"],
                           audit_rows, "동일 예측식의 2025년 2~4월과 2026년 8~10월 오차 변화")
        if not_repeated:
            audit_reading = (f"{', '.join(not_repeated)}은 8~10월의 오차 차이 구간이 전부 음수였지만 2025년 2~4월에는 "
                             "오차가 줄지 않았다. 두 기간의 개선을 모두 요구하는 기준에 따라 기존 모형을 유지했다.")
        elif any(r["adopt"] for r in decisions):
            audit_reading = "채택한 모든 목표에서 두 검증 기간의 오차가 모두 감소했다."
        else:
            audit_reading = "두 기간의 채택 기준을 모두 충족한 후보는 없었다."
        audit_section = f"""<h4>후보 선택에 쓰지 않은 2025년 2~4월 교차 확인</h4>
<p>앞에서 선택한 예측식을 고정하고 당시 기획 전에 확보된 실적으로 다시 학습했다. 2025년 2월 1일~4월 30일의
동일 평가 행에서 기존 모형과 후보의 중분류 동등가중 오차를 비교했다. 이 구간은 후보 선정 후 개선 방향을 확인하는 데 사용했다.</p>
{audit_grid}<p>{audit_reading}</p>"""

    campaign_rows = []
    for r in campaigns:
        channel, target = r["channel"], r["target"]
        campaign_rows.append((channel, target_name(channel, target),
                              method(channel, selected[channel, target]["method"]), num(r["n_campaigns"]),
                              num(r["n_cells"]), num(r["base_nmae"], 2), num(r["nmae"], 2),
                              native(r["base_mae"], target), native(r["mae"], target)))
    campaign_grid = table(["채널", "목표", "사전 선택 후보", "완결 행사 수", "포함된 판매일 행", "기존 오차(%)",
                           "후보 오차(%)", "행사당 기존 MAE", "행사당 후보 MAE"],
                          campaign_rows, "완결된 등록 행사별 수량 및 이익 합계 검증")
    accepted = sum(r["adopt"] for r in decisions)
    return f"""<h3 id="forecast-improvement">트리 계열 비교 전의 수량·공헌이익 예측 성능</h3>
<p>아래 표는 피처 발굴 단계의 채택식과 기준선이다. 같은 방송·판매일에서 알고리즘을 비교하고 피처를 추가한 후속 결과는 <a href="홈쇼핑_1단계_트리모델_비교.html">1단계 트리 모델 비교 보고서</a>에 정리했다.</p>
{render_low_information(result.get("low_information"), table)}
<h4>채널별 기존 예측모형 대비 개선폭</h4>{retained}
<p>채널마다 7개 중분류의 오차에 같은 비중을 줬다. 상대 감소율은 (기존 오차 − 채택안 오차) ÷ 기존 오차 × 100이다.
기존 모델을 유지한 목표의 채택안 개선폭은 0이다. 아래 표에는 검증한 후보의 성적도 함께 표시한다.</p>
<p><strong>{len(decisions)}개 콘텐츠·목표 조합 중 {accepted}개에서 새 예측식을 채택했다.</strong>
TV는 40·60분 방송 1건의 총주문수량과 공헌이익을 예측한다. EC·ETV는 채널·중분류·판매일 1행의 주문 표본에서
취소·반품을 반영한 순판매수량과 공헌이익을 예측한다. 두 경우 모두 기획 시점의 콘텐츠 조건과 제안 혜택을 입력한다.</p>
{summary}
<p>중분류별로 예측과 실측 간 절대오차를 평소 규모로 나눈 뒤, 중분류에 같은 가중치를 주어 평균했다.
평소 규모는 학습 기간 평균 절대 실적이다. TV는 같은 SKU 이력 3건 이상이면 상품 규모를, 이력이 부족하면 같은 중분류 규모를 사용한다.
EC·ETV는 해당 채널·중분류의 규모를 사용한다. 수량 정규화 오차 50%는 예측이 평소 수량의 절반만큼 평균적으로 빗나갔다는 뜻이다.
이 값이 50%를 넘을 수도 있으며, 적중률을 구하려면 허용할 오차 범위를 별도로 정의해야 한다.</p>
<p>이전 세 기간의 중분류 동등가중 오차를 평균해 콘텐츠·목표별 예측식을 정한 후 후속 기간의 같은 행에서 기존 모형과 비교했다.
음의 변화량은 후보의 오차 감소를 뜻한다. 후속 기간의 중분류 동등가중 변화의 95% 구간 상한이 0 미만이고,
추가 과거 구간인 2025년 2~4월의 같은 예측식도 기존보다 오차가 작을 때 채택했다.
구간은 TV에서 같은 SKU의 방송을 함께, 온라인에서 같은 주의 판매일을 함께 재표집해 구했다.
표에서 ‘기존 유지’인 경우 기획에 적용할 값은 기존 모형 열에 있다.
후속 8~10월은 이전 EDA에서도 사용한 기간이므로 실제 다음 편성·행사에서도 개선이 이어지는지는 추적이 필요하다.</p>
<details><summary>실제 개수·원 단위 오차, 단순식, 평균 편향</summary>
<p>평균 편향은 전체 예측합과 실제합의 차이를 실제 절대실적 합으로 나눈 백분율이다. 양수이면 기간 합계에서 과대예측,
음수이면 과소예측했다. 개별 행의 오차가 서로 상쇄되면 편향은 작아질 수 있다.</p>{raw}</details>
{audit_section}
<details><summary>예측식별·기간별 정규화 오차(%)</summary>
<p>TV 단순식은 같은 SKU·채널·길이의 학습 방송이 3건 이상일 때 평균을 쓰고, 부족하면 같은 중분류·채널·길이로 범위를 넓혔다.
편성·등록 유형별 이력과 SKU 상대 실적을 반영한 기준수량도 별도로 평가했다.
이 두 기준식과 함께 부스팅 직접 예측·기준수량 배율 보정·수량과 단위이익 분해를 비교했다.
온라인은 행사 시작일(미등록일은 해당일)까지 알 수 있는 과거 유입과 성숙 판매 실적을 사용했다. 같은 요일의 이력,
채널·중분류 규모 보정, 유입 예측과 유입당 판매·이익을 결합하는 방식도 비교했다.
이전 세 구간에서 온라인 과소예측이 반복되어 유입·행사·품목 정보에 채널·중분류별 달력 시간 추세를 더한 릿지도 평가했다.
단순 평균식과 TV 편성·행사별 이력 기준은 비교용이다. ¹ 7월은 후속 평가 전 21일 추적기간을 확보한 판매일까지다.</p>
{grid}</details>
<h4>품목별로 남은 예측 오차</h4>
<p>{worst_text}같은 절대오차라도 하루 몇 개 팔리는 중분류에서는 정규화 오차가 크다.
온라인은 표본 주문으로 측정한 판매량이어서 전수 판매·이익 기준 성능을 검증하려면 채널·중분류·일별 전수 주문과 취소·반품 집계가 필요하다.</p>
{''.join(groups)}
<details><summary>중분류별 판매수량과 0건 판매일</summary>{sparse_table}</details>
<h4>온라인 등록 행사 전체로 합산한 보조 검증</h4>
<p>후속 기간 안에 모든 판매일이 관측된 행사의 일별 예측을 더해 실제 행사 총수량·총이익과 비교했다.
행사 합계의 절대오차를 그 행사 판매일들의 학습 기준 규모 합으로 나눴다. 중분류 안에서 행사마다 같은 가중치를 준 뒤,
완결 행사가 관측된 중분류를 같은 가중치로 평균했다.
기간 중 일별 과대·과소예측이 일부 상쇄될 수 있다. 표의 행사 단위 성능과 위의 채널·중분류·일 성능은 각각의 기획 단위에 맞춰 읽는다.</p>
{campaign_grid}
<p>위 수치는 1단계의 조건부 기대 판매수량·기대 공헌이익 예측을 평가한다. 프로모션으로 추가된 수량과 이익은
2단계에서 실제 대조·처치가 함께 관측된 조합에 한해 추정한다.</p>
<p class="sources"><a href="stage1_forecast_improvement.json">기간·후보·품목별 평가 수치(JSON)</a> ·
<a href="stage1_selected_forecasts.parquet">평가 행별 예측과 실적(Parquet)</a></p>"""
