"""Render the planning-feature EDA, chronological comparisons and observed 5% coupon contrasts."""

from html import escape
from statistics import fmean

from homeshop_retail_calendar import ALMANACS


GROUPS = {
    "base": "기존 모형", "price": "상대가격", "season": "품목별 계절", "holiday": "품목별 명절",
    "calendar": "계절 + 명절", "price_calendar": "상대가격 + 계절 + 명절",
    "history_sales": "유사 편성 과거 평균 순매출", "raw_goal": "원천 목표금액¹", "goal": "목표 난이도¹",
}
MATCHES = {"baseline": "기본", "price": "상대가격", "calendar": "명절 구간", "price_calendar": "상대가격 + 명절 구간"}
PERIODS = {"chuseok25": "2025 추석 포함", "seollal26": "2026 설 포함", "development": "개발 평가", "final": "최종 평가"}
SCOPES = ("TV", "EC", "ETV")
CATEGORY_NAMES = {"BE": "뷰티", "EL": "가전", "FA": "패션", "FO": "식품", "HE": "건강식품", "HO": "생활", "KI": "주방"}


def num(value, digits=0, signed=False):
    if value is None:
        return "—"
    return format(value, f"{'+' if signed else ''},.{digits}f")


def feature_eda(eda, table):
    price = eda["price_development"]["overall"]
    final_price = eda["price_final"]["overall"]
    goal = eda["goal"]
    audit = goal["planning_proxy"]
    quantiles = goal["ratio_quantiles"]
    category_table = table(
        ["중분류", "가격 산출 방송 / 전체", "참조 SKU 중앙값", "상대가격 P10", "P50", "P90"],
        [(CATEGORY_NAMES[r["MGROUP"]], f'{r["covered"]:,} / {r["rows"]:,}', num(r["peer_skus_median"]),
          *[num(r[f"ratio_p{p}"], 2) for p in (10, 50, 90)]) for r in eda["price_development"]["by_category"]],
        "개발 학습 구간의 품목별 상대가격 분포")
    sources = " · ".join(f'<a href="{escape(url, quote=True)}">{year}년 월력요항</a>' for year, url in ALMANACS.items())
    coverage = []
    for scope in SCOPES:
        calendar = eda["calendar_train_tv" if scope == "TV" else "calendar_train_online"]
        records = [r for r in calendar["windows"] if scope == "TV" or r["CHANNEL"] == scope]
        before, after = [sum(r["rows"] for r in records if r["festival_window"] == window)
                         for window in ("before", "after")]
        quarters = [r for r in calendar["quarters"] if scope == "TV" or r["CHANNEL"] == scope]
        coverage.append([scope, num(sum(r["rows"] for r in records)), num(before), num(after),
                         max(r["festivals"] for r in records), num(min(r["rows"] for r in quarters)),
                         f'{min(r["years"] for r in quarters)}~{max(r["years"] for r in quarters)}년'])
    calendar_table = table(["콘텐츠", "개발 학습 행", "명절 전 14일 행", "당일~7일 후 행", "독립 명절 횟수",
                            "채널·중분류·분기 최소 행", "해당 분기의 연도 수"], coverage, "개발 학습 달력 노출")
    return f"""<h4>판매 전에 계산할 수 있는 변수</h4>
<p><strong>TV 상대가격.</strong> 이번 방송의 기준가(BASE_PRICE)를 최근 90일간 같은 중분류에서 편성한 다른 상품의 기준가 중앙값으로 나눴다.
TV 두 채널을 합쳐 상품별 마지막 가격을 한 번씩만 세고, 당회 SKU는 제외했다. 1.20이면 비교 상품 중앙값보다 기준가가 20% 높다.
월초와 예측 기준일 중 이른 시각까지 종료한 방송을 썼고, 90일 이력이 차지 않으면 결측을 유지했다.
개발 학습 {num(price['rows'])}건 중 {num(price['covered'])}건에서 산출됐다. 10·50·90백분위는
{num(price['ratio_p10'], 2)}·{num(price['ratio_p50'], 2)}·{num(price['ratio_p90'], 2)}배였다.
최종 평가에서는 {num(final_price['rows'])}건 중 {num(final_price['covered'])}건에 값이 있다.
EC·ETV의 중분류·일 패널에는 기획 시점의 SKU 구성과 기준가가 없다.</p>
<details><summary>개발 학습 구간의 중분류별 상대가격</summary>{category_table}</details>
<p><strong>TV·EC·ETV 품목별 계절과 명절.</strong> 월 경계를 지나며 서서히 바뀌는 수요를 표현하기 위해
연중 일자를 사인·코사인 두 값으로 변환하고 7개 중분류별로 구분했다(14개 변수).
편성 자료에서 품목별 시즌 개시일을 특정할 수 없어 달력만으로 재현할 수 있는 연간 주기를 썼다.
명절은 프로젝트 도메인 자료의 선물 수요 준비 기간에 맞춰 설·추석 당일 전 14일을 한 구간으로 정했다.
당일과 이어지는 7일은 별도 구간으로 묶고 나머지 날을 기준으로 뒀다(중분류별 2개, 총 14개).
당일 기준은 연도별 공식 월력요항을 따랐다. 계절·명절 변수는 판매액이나 해당 행사의 할인 여부를 사용하지 않는다.</p>
<p class="sources">{sources}</p>
{calendar_table}
<p><strong>TV 목표 난이도.</strong> 방송 매출목표금액을 유사 방송의 과거 평균 순매출로 나눴다.
종료 후 {goal['maturity_days']}일이 지난 방송 중 같은 SKU·채널·길이·시작 시각, 같은 SKU·채널·길이,
같은 중분류·채널·길이·시작 시각 순으로 {goal['min_history']}건 이상인 첫 양의 평균을 썼다.
TV 장편 성숙 방송 {goal['n']:,}건 중 양의 목표 {goal['positive_goal_n']:,}건, 분모까지 확보한 방송 {goal['covered_n']:,}건이었다.
이 비율의 10·50·90백분위는 {num(quantiles['p10'], 2)}·{num(quantiles['p50'], 2)}·{num(quantiles['p90'], 2)}배였다.
최소 이력 1·3·5·10건일 때 산출 가능한 방송은 각각
{'·'.join(num(goal['candidate_support_n'][str(k)]) for k in (1, 3, 5, 10))}건이었다.</p>
<p>¹ 편성·상품·행사 원천에는 목표 승인·수정 시각과 지원 결정 시각이 없다.
예상 전환율은 유효 {audit['n']:,}건 중 {audit['rounded_conversion_matches']:,}건에서 ‘100 × 예상 판매수량 ÷ 실제 시청자 수’를 반올림한 값과 일치했다.
과거 순매출만 추가한 모형, 원천 목표금액만 추가한 모형과 목표 난이도를 각각 비교했다.
원천 목표금액과 목표 난이도는 기획값을 허용했을 때 성능이 얼마나 달라지는지 보는 민감도 실험에만 사용했다.
예상 판매수량과 예상 전환율에서 역산한 노출은 운영 입력에서 제외했다.</p>
<p><strong>경쟁 편성.</strong> TV 장편 성숙 방송 47,738건 중 2,550건은 사후 수집한 경쟁사 편성과 같은 중분류의 방송시간이 겹쳤다.
기획 전에 해당 경쟁 편성이 공개됐음을 시각으로 확인한 건수는 0건이다. 이번 예측과 대조군 매칭에서 경쟁 편성 변수는 보류했다.</p>"""


def performance_table(result, period, table):
    metrics = {(r["channel"], r["group"], r["target"]): r for r in result["metrics"] if r["period"] == period}
    rows = []
    for scope in SCOPES:
        for group, label in GROUPS.items():
            if (scope, group, "units") not in metrics:
                continue
            units, profit = [metrics[scope, group, target] for target in ("units", "profit")]
            rows.append([scope, label, num(units["mae"], 3), num(units["delta_mae"], 3, True),
                         num(profit["mae"], 0), num(profit["delta_mae"], 0, True)])
    return table(["콘텐츠", "기존 모형에 추가한 변수", "수량 MAE(개)", "기존 대비 Δ(개)", "공헌이익 MAE(원)", "기존 대비 Δ(원)"],
                 rows, PERIODS[period] + "의 변수별 예측 오차")


def evaluation_windows(result, table):
    base = {(r["period"], r["channel"]): r for r in result["metrics"] if r["target"] == "units" and r["group"] == "base"}
    rows = []
    for period, label in PERIODS.items():
        support = result["support"][period]
        for scope in SCOPES:
            b = base[period, scope]
            windows = support["tv"] if scope == "TV" else [r for r in support["online"] if r["CHANNEL"] == scope]
            before = [r for r in windows if r["festival_window"] == "before"]
            after = [r for r in windows if r["festival_window"] == "after"]
            # Both TV channels span the same calendar; independent festival counts must not be added.
            events = max((r["festivals"] for r in windows), default=0)
            end = support["last_tv"] if scope == "TV" else support["last_online"]
            origin = support["first"] if scope == "TV" else support["online_fit"]
            rows.append([label, scope, f"{support['first']} ~ {end}", origin, num(b["train_n"]), num(b["test_n"]),
                         num(events), f"{sum(r['rows'] for r in before):,} / {sum(r['rows'] for r in after):,}"])
    return table(["구간", "콘텐츠", "평가 기간", "학습 기준일", "학습 행", "평가 행", "독립 명절 횟수", "명절 전 / 당일~7일 후 행"],
                 rows, "시간 구간별 경계와 평가 표본")


def intervals(result, table):
    rows = []
    for scope in SCOPES:
        final = {(r["group"], r["target"]): r for r in result["metrics"] if r["period"] == "final" and r["channel"] == scope}
        for group, label in GROUPS.items():
            if group == "base" or (group, "units") not in final:
                continue
            cells = []
            for target, digits in (("units", 3), ("profit", 0)):
                lo, hi = final[group, target]["interval"]
                cells.append(f"{num(lo, digits, True)} ~ {num(hi, digits, True)}")
            rows.append([scope, label, final[group, "units"]["clusters"], *cells])
    return table(["콘텐츠", "추가 변수", "고유 묶음", "수량 Δ의 95% 구간(개)", "공헌이익 Δ의 95% 구간(원)"],
                 rows, "최종 기간 기존 모형 대비 MAE 변화의 쌍체 부트스트랩 구간")


def category_means(records, period, table):
    rows = []
    for scope in SCOPES:
        for group, label in GROUPS.items():
            subset = [r for r in records if r["period"] == period and r["channel"] == scope and r["group"] == group]
            if not subset:
                continue
            cells = []
            for target in ("units", "profit"):
                items = [r for r in subset if r["target"] == target]
                if len({r["category"] for r in items}) != len(CATEGORY_NAMES) or len(items) != len(CATEGORY_NAMES):
                    raise ValueError("Each macro score needs one record for each of the seven categories")
                complete = all(r["nmae_pct"] is not None and r["delta_pp"] is not None for r in items)
                score = fmean(r["nmae_pct"] for r in items) if complete else None
                delta = fmean(r["delta_pp"] for r in items) if complete else None
                better = sum(r["delta_pp"] < 0 for r in items) if complete else None
                cells.extend([num(score, 2), num(delta, 2, True), f"{better}/7" if complete and group != "base" else "—"])
            rows.append([scope, label, *cells])
    return table(["콘텐츠", "추가 변수", "수량 오차(%)", "기존 대비(%p)", "개선 중분류",
                  "이익 오차(%)", "기존 대비(%p)", "개선 중분류"], rows, PERIODS[period] + "의 중분류 동등가중 오차")


def normalized_report(records, interval_records, table):
    final = {(r["channel"], r["category"], r["group"], r["target"]): r for r in records if r["period"] == "final"}
    detail_tables, scale_rows, online_scale_rows = [], [], []
    for scope in SCOPES:
        rows = []
        categories = sorted({category for channel, category, _, _ in final if channel == scope},
                            key=lambda k: CATEGORY_NAMES.get(k, k))
        for category in categories:
            name = CATEGORY_NAMES.get(category, category)
            for group, label in GROUPS.items():
                if (scope, category, group, "units") not in final:
                    continue
                units, profit = (final[scope, category, group, target] for target in ("units", "profit"))
                rows.append([name, label, num(units["test_n"]), num(units["mae"], 3), num(units["nmae_pct"], 2),
                             num(units["delta_pp"], 2, True), num(profit["mae"]), num(profit["nmae_pct"], 2),
                             num(profit["delta_pp"], 2, True)])
                if group == "base":
                    for outcome, r in (("판매수량", units), ("공헌이익", profit)):
                        if scope == "TV":
                            scale_rows.append([name, outcome, num(r["test_n"]), num(r["sku_n"]),
                                               num(r["sku_scale_n"]), num(r["fallback_n"]), num(r["unscaled_n"]),
                                               num(r["nmae_pct"], 2), num(r["sku_macro_pct"], 2)])
                        else:
                            online_scale_rows.append([scope, name, outcome, num(r["test_n"]),
                                                      num(r["test_n"] - r["unscaled_n"]), num(r["unscaled_n"])])
        detail = table(["중분류", "추가 변수", "평가 행", "수량 MAE(개)", "수량 오차(%)", "수량 Δ(%p)",
                        "이익 MAE(원)", "이익 오차(%)", "이익 Δ(%p)"], rows, scope + " 최종 중분류별 절대오차와 정규화 오차")
        detail_tables.append(f"<details><summary>{scope} · 최종 평가의 중분류별·변수별 오차</summary>{detail}</details>")
    scales = table(["중분류", "목표", "평가 방송", "정규화 가능한 SKU", "SKU 분모 사용 방송", "중분류 분모 사용 방송",
                    "분모 미확보 방송", "방송 동등가중(%)", "SKU 동등가중(%)"], scale_rows, "TV 기준 모형의 상품 이력과 가중 방식")
    online_scales = table(["채널", "중분류", "목표", "평가 행", "채널·중분류 분모 확보 행", "분모 미확보 행"],
                          online_scale_rows, "EC와 ETV의 중분류별 평가 분모 확보 건수")
    ranges = []
    for r in interval_records:
        lo, hi = r["interval"]
        ranges.append([r["channel"], GROUPS[r["group"]], "판매수량" if r["target"] == "units" else "공헌이익",
                       num(r["delta_pp"], 2, True), num(lo, 2, True), num(hi, 2, True)])
    interval_table = table(["콘텐츠", "추가 변수", "목표", "기존 대비(%p)", "95% 하한(%p)", "95% 상한(%p)"],
                           ranges, "최종 중분류 동등가중 정규화 오차 변화의 95% 구간")
    past = "".join(f"<h4>{label}</h4>{category_means(records, period, table)}" for period, label in PERIODS.items()
                   if period != "final")
    comparisons = {}
    for scope, group in (("TV", "history_sales"), ("TV", "price"), ("EC", "calendar")):
        for target in ("units", "profit"):
            same = [r for r in records if (r["channel"], r["group"], r["target"]) == (scope, group, target)]
            current = [r["delta_pp"] for r in same if r["period"] == "final"]
            earlier = [fmean(r["delta_pp"] for r in same if r["period"] == p) for p in PERIODS if p != "final"]
            comparisons[scope, group, target] = (fmean(current), sum(d < 0 for d in current), sum(d < 0 for d in earlier))
    sales_u, sales_p = (comparisons["TV", "history_sales", t] for t in ("units", "profit"))
    price_u, price_p = (comparisons["TV", "price", t] for t in ("units", "profit"))
    ec_u, ec_p = (comparisons["EC", "calendar", t] for t in ("units", "profit"))
    sales_ci = next(r["interval"] for r in interval_records if
                    (r["channel"], r["group"], r["target"]) == ("TV", "history_sales", "profit"))
    return f"""<h3 id="normalized-errors">품목·중분류별 정규화 예측오차 · 파생변수 추가 실험</h3>
<p>이 절은 기존 모델에 변수를 하나씩 추가한 실험이다. 예측 방식까지 바꾼 후속 실험의 성능과 최종 선택은 <a href="#forecast-improvement">1단계 모델 개선 결과</a>에 정리했다.</p>
<p>예측이 한 방송에서 10개 빗나가면 평소 20개 팔리는 상품에서는 50%, 평소 200개 팔리는 상품에서는 5%에 해당한다.
평소 판매 규모는 각 평가 구간의 학습 자료에서 계산하고, 모든 후보에 같은 분모를 적용했다.</p>
<p><strong>행별 오차(%) = 100 × |예측값 − 실제값| ÷ 해당 품목의 학습 기간 평균 |실제값|.</strong>
TV는 두 채널을 합쳐 같은 SKU의 과거 실적이 3건 이상이고 그 평균이 양수일 때 해당 값을 썼다. 이력이 부족하거나 평균이 0이면 같은 중분류의 학습 평균을 썼다.
EC·ETV는 판매 주체가 채널·중분류이므로 해당 채널·중분류의 학습 평균을 썼다.
공헌이익은 절댓값을 평균해 이익과 손실이 분모에서 서로 상쇄되는 일을 막았다.
평가일 실적이 0인 행도 공통 분모가 있으면 포함한다. 사용할 양의 분모를 구할 수 없는 행은 정규화 점수에서 제외한다.
이 방식은 당일 실적으로 나누는 평균절대백분율오차(MAPE)에서 발생하는 0 나누기를 피한다.</p>
<p><strong>최종 평가.</strong> 먼저 중분류 안에서 행별 오차율을 평균하고, 다음으로 7개 중분류에 각각 1/7의 가중치를 줬다.
기존 대비 변화량은 후보에서 기존 모형의 오차율을 뺀 퍼센트포인트(%p)다.
개선 중분류 수는 반올림 전 변화량이 음수인 중분류의 수다(계산 정밀도 수준의 차이는 0으로 처리). 평가 행이 적은 품목은 몇 건의 예측으로도 수치가 달라질 수 있다.</p>
{category_means(records, 'final', table)}
<p><strong>TV에서는 과거 유사 편성 순매출이 공헌이익 예측에 기여했다.</strong>
최종 수량 오차는 기존 대비 {num(sales_u[0], 2, True)}%p(개선 {sales_u[1]}/7개),
공헌이익 오차는 {num(sales_p[0], 2, True)}%p(개선 {sales_p[1]}/7개)였다.
이전 세 구간에서 동등가중 오차가 줄어든 횟수는 수량 {sales_u[2]}/3회, 이익 {sales_p[2]}/3회다.
최종 이익 차이의 95% 구간은 {num(sales_ci[0], 2, True)}~{num(sales_ci[1], 2, True)}%p였다.
상대가격은 최종에 수량 {price_u[1]}/7개, 이익 {price_p[1]}/7개에서만 오차가 줄었고
이전 세 구간의 개선도 수량 {price_u[2]}/3회, 이익 {price_p[2]}/3회에 그쳤다.
이번 결과를 바탕으로 TV 공헌이익 분석에는 과거 유사 편성 순매출을 추가하는 안을 선정했다. 수량은 최종 구간의 개선 폭이 작고 95% 구간에 0이 포함돼 기존 설정을 유지했다.
기존 8~10월 평가 자료를 재사용했으므로 이후 방송에서의 성능은 별도 확인이 필요하다. 원천 목표금액과 목표 난이도는 지원 결정 전 확정본을 확인할 때까지 진단용으로 둔다.</p>
<p><strong>EC의 계절·명절 추가 효과는 기간에 따라 달랐다.</strong>
최종 평가에서는 수량 {ec_u[1]}/7개, 이익 {ec_p[1]}/7개 중분류에서 오차가 줄었고,
중분류 평균 변화는 각각 {num(ec_u[0], 2, True)}%p와 {num(ec_p[0], 2, True)}%p였다.
이전 세 구간은 수량 {ec_u[2]}/3회, 이익 {ec_p[2]}/3회 개선에 그쳤다. ETV에서도 최종 계절·명절 추가에 따른 수량·이익 오차 변화의 95% 구간에 모두 0이 포함됐다. 두 채널은 기존 변수를 유지한다.</p>
<details><summary>최종 평가의 중분류 동등가중 오차 변화와 95% 구간</summary>
<p>TV는 같은 중분류 안에서 SKU를, EC·ETV는 모든 중분류에 공통으로 적용한 달력 주를 1,500회 재표집했다.
후보와 기존 모형에 매번 같은 표본을 적용해 7개 중분류의 평균 오차율 차이를 계산했다.
구간 전체가 0 미만이면 그 기간에는 오차 감소 방향이 일관됐다. 각 구간은 후보별 추정치다.</p>
{interval_table}</details>
{''.join(detail_tables)}
<details><summary>TV 기존 모형의 SKU 이력과 SKU 동등가중 오차</summary>
<p>방송 동등가중 열에서는 편성이 잦은 상품이 더 큰 비중을 차지한다. SKU 동등가중 열에서는 상품별 방송 오차율을 먼저 평균하고 각 상품에 같은 비중을 줬다.</p>
{scales}</details>
<details><summary>EC·ETV의 중분류별 분모 확보 건수</summary>{online_scales}</details>
<details><summary>최종 평가 이전 세 구간의 중분류 동등가중 오차</summary>{past}</details>
<p class="sources"><a href="stage1_candidate_study.json">전체 구간·중분류별 수치(JSON)</a> ·
<a href="stage1_tv_sku_errors.parquet">최종 TV SKU별 수량·공헌이익 오차(Parquet)</a></p>"""


def contrast_table(records, table, comparison):
    rows = []
    for r in records:
        rows.append([r["scope"], MATCHES[r["variant"]], f'{r["blocks"]:,} / {r["retained_baseline_blocks"]:,}',
                     num(r["n_control"]), num(r["n_treated"]),
                     num(r["delta_net_units"], 3, True), num(r["delta_profit"], 0, True),
                     num(r["retained_baseline_net_units"], 3, True), num(r["retained_baseline_profit"], 0, True)])
    return table(["콘텐츠", "기본 매칭에 추가", "공통 셀(현 조건 / 동일 행 기본 조건)", "대조 행", "혜택 행", "순수량 차이(개)", "공헌이익 차이(원)",
                  "같은 행 기본 매칭 순수량 차이(개)", "같은 행 기본 매칭 이익 차이(원)"],
                 rows, comparison + "의 매칭 조건별 차이")


def render(result, table):
    history = "".join(f"<h4>{label}</h4>{performance_table(result, period, table)}"
                      for period, label in PERIODS.items() if period != "final")
    tv_coupon = {r["variant"]: r for r in result["contrasts"] if r["scope"] == "TV"}
    first_match, refined = tv_coupon["baseline"], tv_coupon["price_calendar"]
    return f"""<h3 id="candidate-study">기획 단계 파생변수 검증</h3>
{feature_eda(result['eda'], table)}
<h4>1단계 · 기획안별 판매수량과 공헌이익 예측</h4>
<p>TV 40·60분 방송은 이전 편성 이력을 사용한 히스토그램 그래디언트 부스팅을 기준으로 뒀다.
TV 수량은 취소·반품 전 총주문수량, 이익은 확정 공헌이익이다. EC·ETV는 채널·중분류·하루 단위로
수집된 표본의 순판매수량과 공헌이익을 릿지 회귀로 예측했다. 온라인 수량의 기존 모형은 과거 방문 이력,
이익의 기존 모형은 과거 방문·수요·혜택 이력을 사용한다. 행사 진행 중 사용할 이력은 행사 개시일에 고정했다.</p>
<p>각 기간에서 동일한 학습·평가 행과 모형 설정으로 후보만 바꿨다.
최종 평가 기간의 평균절대오차(MAE)와 기존 모형 대비 오차 변화(Δ)를 함께 표시했다. 음의 Δ는 개선이다.</p>
{performance_table(result, 'final', table)}
<details><summary>네 검증 구간의 날짜, 표본과 명절 노출</summary>
<p>학습 기준일에서 21일의 취소·반품 관측 기간을 확보했다. 온라인은 평가 행사 중 가장 이른 기획 기준일을 적용했다.
같은 명절의 날짜가 여러 방송과 중분류에 반복되므로 명절 횟수와 평가 행 수를 구분했다.</p>
{evaluation_windows(result, table)}</details>
<details><summary>최종 평가 이전 세 구간의 모형별 오차</summary>{history}</details>
<details><summary>최종 평가의 오차 변화와 95% 구간</summary>
<p>같은 평가 행에서 두 예측의 절대오차를 뺀 후 TV는 SKU, 온라인은 달력 주 단위로 묶어 1,500회 복원추출했다.
0을 포함하는 구간은 해당 기간에 개선과 악화 양쪽이 가능한 결과다. 근접한 주간 간 상관, 평가 기간에 포함된 명절 수,
여러 후보를 동시에 비교한 영향은 이 구간에 별도로 보정하지 않았다.</p>{intervals(result, table)}</details>
{normalized_report(result['normalized'], result['normalized_intervals'], table)}
<h4>2단계 · 프로모션 유무와 5% 즉시할인의 비교 조건 민감도</h4>
<p>TV는 같은 SKU·채널·시작 시각·예정 길이·생방 여부·연도분기에서,
EC·ETV는 같은 채널·중분류·요일·연도분기에서 대조와 행사가 함께 있는 셀만 남겼다.
상대가격을 맞출 때는 중앙값 미만과 이상, 명절을 맞출 때는 직전·당일 이후·일반 구간을 구분했다.
각 셀에서 행사 평균에서 대조 평균을 뺀 후 실제 행사 행 수로 가중했다.</p>
<p><strong>프로모션 유무.</strong> TV는 등록된 혜택이 있거나 카드 청구할인이 실제 발생하면 혜택군이다.
등록 혜택과 실제 카드 청구할인이 모두 없는 방송은 대조군이며, 무이자 수수료만 발생한 방송을 포함한다.
카드 청구할인은 고객의 실제 구매·결제에 따라 기록되므로 이 분류는 사전 무작위 배정과 차이가 있다.
EC·ETV는 채널·중분류·날짜에 등록한 행사의 유무로 나눴다. 온라인은 기획 시점 카드 제공 약정의 전수 기록이 없어 별도 카드 혜택군을 특정하기 어렵다.</p>
{contrast_table(result['promo_contrasts'], table, '프로모션 유무')}
<p><strong>등록 5% 즉시할인.</strong> 등록 쿠폰 5%와 등록 행사가 없는 실제 콘텐츠를 비교했다. 양쪽 모두 실제 카드할인이 있을 수 있다.</p>
{contrast_table(result['contrasts'], table, '실제 등록 5% 쿠폰과 무등록 콘텐츠')}
<p><strong>TV 5% 쿠폰 비교에서 상대가격과 명절까지 맞추면 어떤 방송이 남는지가 달라졌다.</strong>
한 셀 안에 행사·대조가 한 방송씩 있는 {num(first_match['blocks'])}쌍 중 {num(refined['blocks'])}쌍이 남았다.
순수량 차이는 회당 {num(first_match['delta_net_units'], 2, True)}개에서 {num(refined['delta_net_units'], 2, True)}개로,
공헌이익 차이는 {num(first_match['delta_profit'], 0, True)}원에서 {num(refined['delta_profit'], 0, True)}원으로 바뀌었다.
남은 {num(refined['blocks'])}쌍을 기본 조건으로 다시 계산해도 {num(refined['retained_baseline_net_units'], 2, True)}개와
{num(refined['retained_baseline_profit'], 0, True)}원이다. 이 비교에서 추정치가 바뀐 이유는 비교 가능한 표본이 줄었기 때문이다.</p>
<p>각 표의 마지막 두 열은 강화된 매칭에서 살아남은 동일한 행을 기본 조건으로 다시 묶은 결과다.
이 열과 바로 앞 두 열의 차이는 같은 표본에서 비교 조건 변경의 영향을 보여준다.
TV 수량은 취소·반품 후 순수량, 온라인은 주문 표본의 순수량이다. 이 차이는 관측된 지원 조건과 편성에서 산출한 값이며 미관측 기획 판단이 남을 수 있다.
중간 요율의 1단계 예측값은 이 비교의 관측 대조·행사 수에 포함하지 않았다.</p>"""
