"""Render the four-channel content design, forecast backtests and observed comparisons."""

import polars as pl

from homeshop_candidate_report import render as render_candidates
from homeshop_candidate_study import run as candidate_study, save_json
from homeshop_forecast_improvement import run as forecast_improvement
from homeshop_forecast_improvement_report import render as render_improvement
from homeshop_factor_evidence_report import REPORT_NAME as FACTOR_REPORT, write_report as write_factor_report
from homeshop_content_models import LABELS, group_differences, online_forecast
from homeshop_content_online import audit_grain, build_panel, summarize
from homeshop_content_online_features import run as online_feature_study, run_at_campaign_start
from homeshop_content_tv import run as tv_inventory
from homeshop_content_tv_forecast import run as tv_forecast
from homeshop_etv_airing_features import FIELDS as ETV_TV_FIELDS, add_airing_history


def tv_format(row):
    live = "생방송" if row["LIVE_YN"] == "Y" else "비생방송"
    return f'{row["CHANNEL"]} {row["EXPT_RUN_MTIME"]}분 {live}'


def model_setup_table(table):
    tv_x = ("채널·상품 중분류·생재방·시작 시·예정 길이·요일·월 계절성·상품 기준가. "
            "같은 SKU×채널×길이의 과거 21일 추적 완료 방송 횟수와 평균 수량·공헌이익. "
            "직전 편성과 유사 편성의 과거 평균 순매출, 채널·길이·시각·혜택별 기준수량, SKU의 과거 상대수요, 과거 이익률. 예상 수량과 단위이익을 조합한다.")
    online_x = ("채널×상품 중분류·요일·연간 계절성. 방문·확정 실적·행사 이력은 개시일에 동결한다. ")
    tv_y = "회차 전수 총주문상품수량(개)·실현 공헌이익(원)."
    online_y = "중분류·일당 완료 표본 주문의 순상품수량(개)·전체 표본 주문의 실현 공헌이익 합(원)."
    tv_control = ("같은 SKU·채널·시작 시·예정 길이·생재방·연도분기 안에서, "
                  "등록 행사 없는 방송과 해당 유형·요율의 등록 방송을 비교. 양쪽 모두 카드 사용 허용.")
    return table(["콘텐츠 유형 · 실측 단위", "① 피처 발굴 단계 모델의 사전 X", "② 모델 1의 예측 목표 Y", "③ 모델 2의 대조군"],
                 [
                     ["LIVE 40·60분 생방송 / ONETV 40·60분 비생방송 · 방송 1회", tv_x, tv_y, tv_control],
                     ["EC 온라인 전용 상품 · 중분류 1일", online_x + "수량은 방문 이력 3개, 이익은 방문·확정 실적·행사 이력 9개의 릿지 모형.", online_y,
                      "같은 EC 중분류·요일·연도분기에서 등록 행사 없는 날 대 해당 행사일. 양쪽 모두 카드 사용 허용."],
                     ["ETV 방송 편성 상품의 온라인 판매 · 중분류 1일", online_x + "수량은 채널·중분류 학습 실적 규모로 보정한 부스팅, 이익은 기존 이력 릿지.", online_y,
                      "같은 ETV 중분류·요일·연도분기에서 등록 행사 없는 날 대 해당 행사일. 참조 방송과 온라인 매출의 귀속을 구분."],
                 ], "콘텐츠 유형별 기획 입력과 결과변수 및 대조군 설정")


def inventory_table(tv, online, table):
    rows = [[tv_format(r), "방송 1회", f'{r["all"]:,}', f'{r["mature"]:,}', f'{r["registered_none"]:,}',
             f'{r["registered_offer"]:,}', f'{r["registered_matched_none"]:,} / {r["registered_matched_offer"]:,}']
            for r in tv["formats"]]
    contrasts = {r["CHANNEL"]: r for r in online["contrasts"] if r["contrast"] == "any"}
    for r in online["channels"]:
        channel = r["CHANNEL"]
        treated = r["mature_cells"] - r["none"]
        matched = contrasts[channel]
        rows.append([channel, "중분류 1일", f'{r["all_cells"]:,}', f'{r["mature_cells"]:,}', f'{r["none"]:,}',
                     f'{treated:,}', f'{matched["control"]:,} / {matched["treated"]:,}'])
    return table(["판매 콘텐츠", "한 행", "전체", "21일 추적", "등록 없음", "등록 있음", "같은 조건 내 미등록 / 등록"],
                 rows, "콘텐츠별 전체 모수와 등록 행사 비교 표본")


def forecast_table(tv, online, table):
    rows = []
    for r in tv["durations"]:
        rows.append([f'TV {r["EXPT_RUN_MTIME"]}분', "회차 총주문상품수량", f'{r["train_n"]:,} / {r["test_n"]:,}',
                     f'{r["x_units_mae"]:.3f} → {r["xt_units_mae"]:.3f}',
                     f'{r["x_profit_mae"]:,.0f} → {r["xt_profit_mae"]:,.0f}'])
    lookup = {(r["channel"], r["with_offer"]): r for r in online}
    for channel in sorted({r["channel"] for r in online}):
        base, offer = lookup[channel, False], lookup[channel, True]
        rows.append([channel, "중분류·일 표본 순판매수량", f'{base["training"]:,} / {base["evaluation"]:,}',
                     f'{base["units_mae"]:.3f} → {offer["units_mae"]:.3f}',
                     f'{base["profit_mae"]:,.0f} → {offer["profit_mae"]:,.0f}'])
    return table(["범위", "수량 목표", "학습 / 평가 행", "수량 MAE(개) · X만 → X+T", "공헌이익 MAE(원) · X만 → X+T"],
                 rows, "판매 콘텐츠별 실적 예측의 시간순 검증")


def format_difference(value, decimals=2):
    return "—" if value is None else f"{value:+,.{decimals}f}"


def render_demand_features(tv, online, campaign, table):
    tv_names = {"xt": "기준 X+T", "repeat": "상품 재편성 이력", "slot": "최근 90일 같은 편성대 실적",
                "combined": "두 방송 이력 묶음 동시 적용"}
    online_names = {"base": "기준 X+T", "traffic": "이전 방문 세션", "demand": "과거 확정 판매",
                    "offer_history": "이전 행사 빈도·간격", "combined": "방문·판매·행사 이력 동시 적용",
                    "tv_history": "같은 중분류의 직전 장편 TV 편성"}
    rows = []
    for period, scores in [("개발", tv["development"]["overall"]), ("후속 기간", tv["overall"])]:
        for key, name in tv_names.items():
            rows.append([period, "TV 40·60분", name, f'{scores["test_n"]:,}',
                         f'{scores[key + "_units_mae"]:.3f}', f'{scores[key + "_profit_mae"]:,.0f}'])
    for r in online["metrics"]:
        rows.append(["개발" if r["period"] == "development" else "후속 기간", r["channel"], online_names[r["group"]],
                     f'{r["test_n"]:,}', f'{r["units_mae"]:.3f}', f'{r["profit_mae"]:,.0f}'])
    grid = table(["검증 기간", "채널", "기준에 추가한 X", "평가 행", "수량 MAE(개)", "공헌이익 MAE(원)"],
                 rows, "도메인별 판매량 예측 파생변수의 시간순 검증")
    tv_scores = tv["overall"]
    selected = [["TV 40·60분", "총주문상품수량", "상품 재편성 이력", f'{tv_scores["xt_units_mae"]:.3f} → {tv_scores["repeat_units_mae"]:.3f}개'],
                ["TV 40·60분", "공헌이익", "상품 재편성 이력", f'{tv_scores["xt_profit_mae"]:,.0f} → {tv_scores["repeat_profit_mae"]:,.0f}원']]
    for r in campaign["selection"]:
        unit_target = r["target"] == "units"
        fmt, unit = (".3f", "개") if unit_target else (",.0f", "원")
        comparison = f'{r["final_baseline_mae"]:{fmt}} → {r["final_mae"]:{fmt}}{unit}'
        selected.append([r["channel"], "표본 순판매수량" if unit_target else "표본 공헌이익",
                         online_names[r["group"]], comparison])
    shortlist = table(["콘텐츠", "예측 목표", "파생변수", "8~10월 MAE · 기준 → 추가"],
                      selected, "판매량과 공헌이익의 파생변수 선택 결과")
    schedules = []
    for key, label in [("selection", "행사 시작일에 고정"), ("daily_selection", "매일 0시 갱신")]:
        for r in campaign[key]:
            units = r["target"] == "units"
            fmt, scale = (".3f", "개") if units else (",.0f", "원")
            schedules.append([label, r["channel"], "표본 순판매수량" if units else "표본 공헌이익", online_names[r["group"]],
                              f'{r["final_baseline_mae"]:{fmt}} → {r["final_mae"]:{fmt}}{scale}'])
    timing = table(["이력 사용 시점", "채널", "목표", "개발 선택 변수 묶음", "8~10월 MAE · 기준 → 추가"],
                   schedules, "행사 시작일 고정과 판매일별 갱신의 온라인 예측오차")
    return f"""<h3 id="sales-x">판매량 예측에 추가할 도메인 파생변수</h3>
<p>TV는 같은 상품이 얼마나 자주 나왔고 직전 혜택과 판매 흐름이 어땠는지, 온라인은 해당 상품군에 평소 얼마나 많은 고객이 방문했는지를 확인했다.
아래 오차는 같은 시점·표본·모델·등록 혜택 입력에서 사전 X만 바꿔 계산했다. 온라인은 기획을 가정해 행사 시작일 0시에 과거 X를 고정했다.</p>{shortlist}
<ul><li><strong>TV 재편성 이력.</strong> 같은 SKU·채널의 직전 장편 종료부터 대상 방송까지 경과일, 직전 등록 혜택 유형·쿠폰/적립률,
그리고 같은 SKU·채널·길이에서 21일 추적된 최근 두 방송의 총주문상품수량 차이다. 모델의 결정 시점까지 확인 가능한 과거만 사용한다.
같은 채널·중분류·시간대·길이의 90일 방송 횟수·평균 노출·노출 천 회당 수량·반품률도 따로 검증했다.</li>
<li><strong>온라인 방문·판매·행사 이력.</strong> 채널×중분류에서 전날까지 7일 평균 세션, 최근 네 번의 같은 요일 평균 세션,
7일 평균/28일 평균−1로 유입의 규모와 변화를 측정한다. 추적이 끝난 과거 28일의 표본 순수량·이익 평균과 최근 7일 대비 28일 수량 차이,
직전 28일 등록 행사·쿠폰 일수 비중과 직전 등록 행사일까지의 간격도 검증했다.</li>
<li><strong>ETV의 TV 편성 이력.</strong> 전날까지 같은 중분류에서 끝난 40·60분 방송의 최근 7일 총 편성분·고유 SKU 수·등록 행사 비중과
직전 종료 후 경과 시간을 추가했다. 이는 해당 상품군의 편성량이다. 고객별 노출이나 동일 SKU의 유입을 뜻하지 않는다. 이 묶음만 추가했을 때 후속 기간의 오차는 커졌다.</li></ul>
<p>TV는 5월 1일·8월 1일 기준으로 이력을 동결하고 21일 추적분으로 학습했다. 온라인 행사는 원천 약정상 1~7일이고 평균 약 5일이다.
기획안 검증은 행사 시작일 0시, 미등록은 판매일 0시까지 알 수 있는 이력을 사용했다. 세션·행사 이력은 그 전날까지, 판매·이익은 최소 22일 전 판매일까지 반영했다.
관측 시작 전에 등록을 시작한 12개 행사의 시작일 과거 이력은 결측으로 두었다. 실제 기획 결재일은 알 수 없어 행사 시작일로 대신했다. 더 이른 결재일이 확보되면 그 날짜로 이력을 동결해야 한다.</p>
<details><summary>행사 시작일에 한 번 기획할 때와 매일 다시 예측할 때</summary>{timing}
<p>두 방식의 학습·평가 행을 맞췄다. 개발 기간에 걸친 첫 행사는 4월 26일에 시작하므로 그때까지 모델도 적합했다.
채널·목표별 변수는 개발 오차로 골랐다. 기존 8~10월 자료를 다시 쓴 탐색 검증이어서 신규 기간에서의 재현성은 아직 확인할 수 없다.</p></details>
<details><summary>개발·후속 기간 변수 묶음별 오차 · TV 기준일 고정, 온라인 매일 갱신</summary>{grid}</details>
<p>품목 내 상대가격, 품목별 명절·계절, 목표액/유사 편성 과거 매출의 추가 실험은 <a href="#candidate-study">네 기간의 예측오차와 대조군 민감도</a>에서 확인할 수 있다.
목표액·예상 판매수량·예상전환율은 원천에 있으나 지원 결정 전 버전이 필요하다. 주문 표본을 이용한 당일 상품 믹스, 실제 시청·세션, 혜택 사용은 사후 값이다.
<a href="#domain-design">방송 가설과 인자별 자료 요건</a></p>"""


def comparisons_table(records, table):
    formats = {}
    for row in records:
        name = row["CHANNEL"] if row["online"] else tv_format(row)
        formats.setdefault(name, []).append(row)
    sections = []
    for name, group in formats.items():
        rows = []
        for r in sorted(group, key=lambda x: (x["CATEGORY_NM"], x["arm"], x["rate"] or 0)):
            arm = LABELS[r["arm"]]
            if r["rate"] is not None:
                arm += f' {r["rate"]}%'
            profit_range = "—"
            if r["clusters"] >= 2:
                profit_range = (f'{format_difference(r["delta_profit_low"], 0)} ~ '
                                f'{format_difference(r["delta_profit_high"], 0)}')
            campaign_count = "—" if r["distinct_promotions"] is None else r["distinct_promotions"]
            rows.append([r["CATEGORY_NM"], arm, f'{r["n_control"]:,} / {r["n_treated"]:,}', campaign_count,
                         f'{r["blocks"]} / {r["clusters"]}', format_difference(r["delta_gross_units"]),
                         format_difference(r["delta_net_units"]), format_difference(r["delta_profit"], 0), profit_range])
        supported = sum(r["blocks"] > 0 for r in group)
        grid = table(["상품군", "비교할 지원", "대조 / 적용 행", "고유 등록 행사", "공통 조합 / SKU 또는 분기", "총수량 차이(개)",
                      "순수량 차이(개)", "공헌이익 차이(원)", "하나씩 뺀 이익 차이 범위(원)"],
                     rows, name + " 상품군과 혜택별 관측 차이")
        sections.append(f"<details><summary>{name} · 비교가 성립한 상품군·혜택 조합 {supported}/{len(group)}</summary>{grid}</details>")
    return "".join(sections)


def render_content_design(directory, source, table, save_candidate_files=False):
    tv_panel = pl.read_parquet(directory / "stage2_broadcast_panel.parquet")
    online_panel = build_panel(source)
    tv, online = tv_inventory(directory, source), summarize(online_panel)
    scope = inventory_table(tv, online, table)
    tv_study = tv_forecast(directory)
    forecasts = forecast_table(tv_study, online_forecast(online_panel), table)
    enriched = add_airing_history(online_panel, tv_panel)
    online_study = online_feature_study(enriched, extra_groups={"tv_history": list(ETV_TV_FIELDS)})
    campaign_study = run_at_campaign_start(online_panel, source)
    candidates = candidate_study(tv_panel, online_panel, source,
                                 directory / "stage1_tv_sku_errors.parquet" if save_candidate_files else None)
    improvement = forecast_improvement(tv_panel, online_panel, source,
                                       directory / "stage1_selected_forecasts.parquet" if save_candidate_files else None)
    if save_candidate_files:
        save_json(candidates, directory / "stage1_candidate_study.json")
        save_json(improvement, directory / "stage1_forecast_improvement.json")
        write_factor_report(directory, source, tv_panel, online_panel, improvement, table)
    contrasts = comparisons_table(group_differences(tv_panel, False) + group_differences(online_panel, True), table)
    domains = "·".join(sorted({r["CATEGORY_NM"] for r in tv["categories"]}))
    online_counts = " · ".join(f'{r["CHANNEL"]} 표본 주문 {r["sample_orders"]:,}건, 성숙 기간 고유 등록 행사 '
                               f'{r["mature_campaigns"]:,}개' for r in online["channels"])
    observed_grain = " · ".join(f'{r["CHANNEL"]} 행사 {r["campaigns"]:,}건·표본 구매 SKU {r["skus"]:,}종'
                                for r in audit_grain(online_panel, directory, source))
    return f"""<section id="content-design"><h2>판매 콘텐츠별 대조군과 프로모션 효과</h2>
<p><strong>이 콘텐츠에서 현재의 기본 조건을 유지할 때와 특정 혜택을 추가할 때, 판매수량과 공헌이익이 얼마나 달라지는가?</strong>
각 지원 결정 전에 확정된 판매 구성을 고정한다. 기본 혜택이 이미 약속된 콘텐츠는 이를 두 안에 공통으로 두고 추가 지원만 바꾼다.
과거 자료로 기본 약정과 마케팅 추가분이 분리되지 않으면 실제 등록 조건 간 차이로 기록한다.</p>
<p>대조군은 같은 콘텐츠 종류·상품 구성과 유사한 판매 기회를 갖고 비교 대상 혜택이 없는 단위다.
등록 쿠폰·적립·사은품 비교의 기준은 양쪽 모두 실제 카드 사용을 허용한 미등록 단위다.
과거 TV의 운영상 무프로모션은 미등록이면서 전수 청구할인 0원인 방송으로, 무이자 수수료만 발생한 방송도 포함한다.
온라인 미등록일에 표본 카드할인이 없더라도 모든 고객의 카드 조건을 확인할 수 없어 이 기준을 그대로 적용할 수 없다.</p>
<h3 id="content-xy-control">유형별 X · Y · 대조군</h3>{model_setup_table(table)}
<p id="factor-evidence"><a href="{FACTOR_REPORT}#index">인자별 가설 · EDA 그래프 · 관측 결과 · 만든 피처</a>에서 기획 시점에 사용 가능한 입력과 채택 근거를 확인할 수 있다.
<a href="{FACTOR_REPORT}#model-trials">앞선 예측식 비교</a>에 이어 <a href="홈쇼핑_1단계_트리모델_비교.html">기본 트리·LightGBM·CatBoost 비교와 최종 피처 검증</a>에서 같은 평가 행의 예측 오차와 채널·목표별 채택 결과를 확인할 수 있다.</p>
<p>쿠폰은 등록 즉시할인율별, 적립은 등록 적립률별, 사은품은 현재 등록 유무별로 각 대조군과 비교한다.
TV 카드 단독은 전수 청구할인 실현 차이를 본다. 일반 카드 결제나 무이자 수수료만 있으면 미등록·청구할인 0원 대조군에 포함한다.
온라인 카드 혜택의 제공 효과에는 판매일별 제공 카드·약정 기록이 필요하다.</p>
<p>모델 2의 Y는 해당 단위의 총수량·순수량·공헌이익 각각의 적용−대조 차이다. TV 순수량은 고정 단가로 파생하고 온라인 순수량은 완료 표본 주문의 수량을 합한다.
기획 요율·총혜택률은 안에 따라 바뀌는 T다. 기획 수량·목표매출·예상 노출은 지원 전 확정본이 확인될 때 추가할 X이며 당일 실제 세션·카드 사용은 사후 값이다.</p>
<h3>콘텐츠의 종류·기본 구성과 기획 조건</h3>
<p>대상 상품군은 {domains}이다. TV는 LIVE·ONETV의 40·60분 편성이다.
EC는 온라인 전용 상품, ETV는 방송 편성 상품의 온라인 판매다. ETV 매출은 온라인에 귀속되고, 참조 방송 ID는 과거 편성 이력으로 쓰인다.</p>
<ul><li><strong>콘텐츠 조건 C ⊂ X.</strong> 방송의 채널·생재방·예정 길이·SKU·기본 구성, 온라인의 판매면 종류·중분류·기본 상품 구성을 나타낸다.
사전에 확정된 묶음 수량·노출 위치·콘텐츠 버전·시연·진행자를 알면 같은 축에 기록한다. 현재 온라인에서 확인할 수 있는 단위는 날짜×채널×중분류다.
온라인 원천을 대조한 결과는 {observed_grain}이며 모든 등록 행사의 대상은 해당 중분류다. 구매가 발생한 SKU별 표본 실적은 집계할 수 있다.
상품별 진열 기간·노출·미구매 기회가 없어 개별 SKU의 판매 전환과 프로모션 증분은 이 표본으로 확정하기 어렵다.</li>
<li><strong>그 밖의 사전 X.</strong> 달력·가격·시즌·과거 판매 및 노출·편성 간격에 더해 결정 전 확정된 계획 수량·예상 노출·재고·기존 약정을 담는다.
예측에는 결정 시점에 알 수 있는 수요 신호를 쓰고, 효과 보정에는 배정 이유와 기초 수요를 설명하는 선행 변수를 고른다.
당일 실제 세션·카드 사용·시청·구매자 구성·취소는 결과 또는 중간 과정이다.</li>
<li><strong>지원안 T.</strong> 즉시할인·적립·사은품·카드별 적용률, 상한·중복 가능 여부·고객 부담액·총혜택률을 보존한다.
사은품은 제안가/본품가를 알 때 연속 강도를 계산한다. 본품이 미정인 온라인 중분류에서는 제안가(원)까지만 쓴다.
같은 품목을 2개에서 3개로 묶는 것이 이번 제안이라면 바꾼 구성도 T에 넣어 결합 효과로 표시한다.</li></ul>
<h3>판매 단위와 비교 가능한 표본</h3>{scope}
<p>TV는 동일 SKU·채널·시작 시·예정 길이·생방 여부·연도분기를, 온라인은 동일 채널·중분류·요일·연도분기를 맞췄다.
마지막 열은 양쪽 자료가 있는 조합에 속한 행 수다. 온라인은 표본 주문이 없는 날도 세션 원천의 행을 보존한다.
{online_counts}. 같은 행사가 여러 날 이어지므로 행 수와 고유 행사 수를 구분한다.</p>
<h3>모델 1 · 같은 콘텐츠에 지원안을 적용했을 때의 예상 실적</h3>
<p>콘텐츠 조건 C와 그 밖의 X를 고정해 E[Y | X, T]를 기본안과 제안안에 각각 계산한다.
TV는 회차 전체 총주문상품수량(개)·공헌이익(원), 온라인은 중분류·일의 표본 순판매수량(개)·표본 공헌이익(원)을 예측했다.
기존 장편의 순주문 건수 모델과 요율별 검증 결과는 <a href="#final-schema">필드 사전과 장편 모델</a>에서 확인할 수 있다.</p>
{forecasts}
<p>2026년 8월 1일을 기준으로 21일 추적이 끝난 과거 자료로 학습하고, 8월 이후 추적 완료분을 검증했다.
MAE는 실제값과 예측값의 차이를 절댓값으로 평균한 오차다. TV는 히스토그램 그래디언트 부스팅, 온라인은 채널×중분류와 행사 유형·요율의 상호작용을 포함한 릿지 회귀로 비교했다.
온라인의 X는 채널×중분류·요일·계절이고 T는 등록 유형·쿠폰 구분·요율·상한·사은품 제안가다.
오차 변화는 실제 집행 조건에서의 예측 성적이다. 미관측 요율의 효과 검증에는 별도 요율 홀드아웃이나 실제 집행 대조가 필요하다.</p>
{render_improvement(improvement, table)}
{render_demand_features(tv_study, online_study, campaign_study, table)}
{render_candidates(candidates, table)}
<h3 id="content-effects">모델 2 · 콘텐츠 종류·구성별 지원 효과</h3>
<p>목표는 같은 구성 c에서의 평균 증분 E[Y(제안안) − Y(기본안) | C=c]다.
아래는 그 출발점으로 동일 비교 조합에서 적용 평균−대조 평균을 구하고 적용 회차·일수로 가중한 <strong>실측 관측 차이</strong>다.
쿠폰·적립은 등록률별, 사은품은 등록 전체, TV 카드 단독은 미등록 중 실제 청구할인 양수와 0원을 비교했다.
카드 실현 비교에는 구매·환불에 따른 선택이 들어간다. 사은품 품목·쿠폰 구분·추가 카드 약정이 혼합된 행은 해당 운영 조합의 평균을 나타낸다.</p>
<p>방송 전수 총수량은 ORD_CQTY다. 전수 순수량은 이 자료의 회차 내 고정 단가에서 완료 주문의 쿠폰액을 순주문액에 더해 기준가로 나눈 파생값이다.
온라인은 결제 표본의 총수량과 완료 주문 수량을 집계한다. 중분류별 세션은 보유하나 전체 온라인 주문 추출확률이 없어 전수 순증으로 확대하지 않는다.</p>
<p>비교할 양쪽이 없으면 차이는 ‘—’로 표시한다. 마지막 열은 TV에서 SKU 하나씩, 온라인에서 연도분기 하나씩 제외했을 때의 범위다.
표본 민감도 점검이며 95% 신뢰구간과 구분한다. 같은 대조 행이 여러 혜택 비교에 반복되므로 행별 수를 합산하지 않는다.</p>
{contrasts}
<p>운영 판단 시에는 콘텐츠마다 두 안이 모두 관측된 범위, 혜택 전 수요 균형, 상품 믹스·편성 배정·직전 행사 이월을 확인한다.
구성 간 효과 차이는 같은 지원안과 공통 X 분포로 표준화한 뒤 검증한다. 후보가 많은 품목·요율은 기간을 나눠 재검증하고,
실집행은 TV 유사 편성 또는 온라인 행사·노출 단위로 기본안과 제안안을 배정해 독립된 SKU·행사·기간 기준 불확실성을 낸다.</p>
<p>외부 방송·이커머스의 공개 편성과 판매 페이지는 당시 확인 가능한 경쟁·콘텐츠 특성으로 연결한다. 편의점 POS는 별도 분석 자료다.
개별 영상·배너·상품 페이지 수준의 판매 효과를 내려면 콘텐츠 ID/버전·노출 위치·게시 기간·대상 SKU/구성·사전 혜택·노출과 주문의 귀속 키가 필요하다.</p>
</section>"""
