"""Descriptive evidence for TV predictors, limited to the May development training data."""

import json
from pathlib import Path

import polars as pl

from homeshop_content_tv_forecast import prepare as prepare_tv
from homeshop_dose_regression import DEVELOPMENT, MATURITY
from homeshop_goal_difficulty import add_goal_difficulty, goal_eda
from homeshop_relative_price import RATIO, add_relative_price
from homeshop_tv_demand_candidates import prepare as prepare_demand


C = pl.col
REPEAT = "직전 편성 이력은 채택된 TV 수량·이익 예측식의 공통 입력으로 유지했다."
SLOT = "90일 슬롯 지표 묶음은 기존 변수 비교에서 평가했다. 최종 TV 예측식은 상품과 편성 조건별 성숙 판매 이력을 사용한다."
STRUCTURE = "채택된 TV 수량·이익 분해 모형의 입력이다. 개별 변수의 기여는 묶음 성능과 별도로 해석한다."
RELATIVE_Y = "채널·길이 평균 대비 당회 주문수량"


def _bins(field, cuts, labels=None):
    if labels is None:
        labels = ([f"{cuts[0]:g} 미만"] + [f"{a:g} 이상 {b:g} 미만" for a, b in zip(cuts, cuts[1:])]
                  + [f"{cuts[-1]:g} 이상"])
    return C(field).cut(cuts, labels=labels, left_closed=True).cast(pl.String), labels


def _chart(frame, key, title, hypothesis, feature, groups, observed, stat, unit, decision, note=""):
    group, order = groups
    # Keep one broadcast per row. Denominators may be unknown before enough history exists.
    y = C(observed).cast(pl.Float64)
    measured = frame.select(group.alias("label"), y.alias("response")).filter(
        C("label").is_not_null() & C("response").is_finite())
    rows = measured.group_by("label").agg(
        pl.len().alias("n"), C("response").mean().alias("value"), C("response").median().alias("median")
    )
    by_name = {r["label"]: r for r in rows.to_dicts()}
    if not set(by_name) <= set(order):
        raise ValueError(f"Unexpected TV factor group in {key}")
    points = [by_name[label] for label in order if label in by_name]
    result = ""
    if points:
        first, last = points[0], points[-1]
        result = (f"‘{first['label']}’ {first['n']:,}회의 평균은 {first['value']:,.2f}{unit}, "
                  f"‘{last['label']}’ {last['n']:,}회의 평균은 {last['value']:,.2f}{unit}였다.")
    return {"id": "tv-" + key, "title": title, "hypothesis": hypothesis, "feature": feature,
            "result": " ".join(x for x in [result, note] if x), "decision": decision, "unit": unit,
            "points": points, "stat": stat, "missing": frame.height - measured.height, "total": frame.height}


def run(panel):
    """Return JSON-ready chart records. The caller may provide the entire raw TV panel."""
    history = panel.filter(C("BD_END_DT") <= DEVELOPMENT - MATURITY)
    frame = prepare_tv(history, DEVELOPMENT)
    frame = add_goal_difficulty(frame, history)
    frame = add_relative_price(frame, history)
    f = prepare_demand(frame, history).with_columns(
        format_relative_units=C("ORD_CQTY") / C("ORD_CQTY").mean().over("CHANNEL", "EXPT_RUN_MTIME"),
        factual_units_per_1000=pl.when(C("VIEWER_CNT") > 0).then(1000 * C("ORD_CQTY") / C("VIEWER_CNT")),
        factual_return_pct=pl.when(C("ORDER_COUNT") > C("CANCELLED_COUNT")).then(
            100 * C("RETURNED_COUNT") / (C("ORDER_COUNT") - C("CANCELLED_COUNT"))),
        factual_margin_pct=pl.when(C("ORD_AMT") > 0).then(100 * C("CONTB_PRFT_AMT") / C("ORD_AMT")),
        past_return_pct=100 * C("slot_return_share_90d"), past_margin_pct=100 * C("historical_margin"),
        prior_sales_million=C("goal_history_net_sales") / 1e6, profit_wan=C("CONTB_PRFT_AMT") / 1e4,
        observed_slot_multiple=pl.when(C("historical_slot_units") > 0).then(C("ORD_CQTY") / C("historical_slot_units")),
        known_sku_multiple=pl.when(C("sku_prior_n") > 0).then(C("sku_units_relative_to_slot")),
    )
    cards = []

    def chart(key, title, hypothesis, feature, groups, observed, stat, unit, decision, note="", sample=None):
        cards.append(_chart(f if sample is None else sample, key, title, hypothesis, feature, groups,
                            observed, stat, unit, decision, note))

    relative = ("format_relative_units", RELATIVE_Y + "의 방송별 평균. 분모는 이 도표의 학습 방송에서 같은 채널·길이의 평균 주문수량이다.", "배")
    units = ("ORD_CQTY", "당회 실제 총주문수량의 방송별 평균", "개")
    profit = ("profit_wan", "당회 실제 공헌이익의 방송별 평균", "만원")
    chart("repeat-gap", "같은 상품의 방송 간격", "최근에 같은 채널에 다시 등장한 상품은 시청자의 친숙도와 수요가 다를 수 있다.",
          "days_since_product_airing. 같은 SKU·채널의 월초 기준 직전 방송 종료부터 이번 방송 시작까지의 일수다.",
          _bins("days_since_product_airing", [14, 30, 90, 180]), *relative, REPEAT)
    kinds = {"none": "미등록", "coupon": "즉시할인", "points": "구매적립", "gift": "사은품"}
    chart("previous-offer", "직전 방송의 등록 혜택", "같은 상품의 직전 판매 조건이 재편성 수요의 차이와 연결될 수 있다.",
          "previous_offer_kind. 두 채널에서 각각 같은 SKU의 직전 종료 방송에 등록된 혜택 유형을 읽는다.",
          (C("previous_offer_kind").replace_strict(kinds, default=None), list(kinds.values())),
          *relative, REPEAT, "직전 방송이 없는 경우는 미등록과 구분하여 모형에 별도 범주로 넣는다.")
    chart("previous-rate", "직전 할인·적립의 등록 요율", "직전에 강한 혜택을 제안했는지에 따라 이후 편성의 수요가 달라질 수 있다.",
          "previous_offer_rate_pct. 직전 동일 상품·채널 방송에 등록된 할인·적립의 원래 백분율이다.",
          _bins("previous_offer_rate_pct", [5, 8, 12]), *relative, REPEAT,
          "직전 방송이 없거나 미등록·사은품이면 요율이 비어 있다.")
    chart("recent-change", "최근 두 성숙 방송의 주문수량 변화", "직전 실적의 상승·하락이 이번 편성의 수요에도 이어질 수 있다.",
          "recent_units_change. 같은 SKU·채널·길이에서 21일 추적을 마친 최근 두 방송의 총주문수량 차이다.",
          _bins("recent_units_change", [-10, 0, 1, 10], ["−10개 미만", "−10~−1개", "변화 없음", "+1~+9개", "+10개 이상"]),
          *relative, REPEAT)
    chart("slot-count", "유사 슬롯의 90일 편성 횟수", "같은 시간대에 자주 편성된 품목과 드물게 편성된 품목은 수요가 다를 수 있다.",
          "slot_airings_90d. 같은 채널·중분류·시작 시각·길이에서 21일 성숙 기준일 직전 90일의 방송 건수다.",
          _bins("slot_airings_90d", [1, 10, 20, 40]), *relative, SLOT,
          "90일 전체가 관측되지 않은 경우는 결측이고, 온전히 관측한 창에 비교 방송이 없으면 0회다.")
    chart("slot-audience", "유사 슬롯의 과거 시청 규모", "기획 시점에 알 수 있는 과거 시청 규모가 수요 차이를 설명할 수 있다.",
          "slot_avg_views_90d. 같은 채널·중분류·시각·길이의 성숙 90일 방송 평균 시청자 수다.",
          _bins("slot_avg_views_90d", [800, 1200, 1600]), *units, SLOT)
    chart("slot-conversion", "유사 슬롯의 시청 1,000명당 수량", "유사 슬롯에서 관측한 시청 대비 구매가 이번 방송에도 이어질 수 있다.",
          "slot_units_per_1000_views_90d. 성숙 90일 유사 방송의 주문수량 합을 시청자 합으로 나눠 1,000을 곱한다.",
          _bins("slot_units_per_1000_views_90d", [20, 35, 50]), "factual_units_per_1000",
          "당회 시청자 1,000명당 실제 총주문수량의 방송별 평균", "개", SLOT)
    chart("slot-returns", "유사 슬롯의 과거 반품률", "같은 상품군·시각의 반품 실적이 이후 편성의 반품률과 관련될 수 있다.",
          "slot_return_share_90d. 90일 반품 건수 합 ÷ (주문 건수 합 − 취소 건수 합). 과거 반품률은 백분율로 구간을 나눴다.",
          _bins("past_return_pct", [5, 10, 15]), "factual_return_pct",
          "당회 취소 제외 주문 중 실제 반품률의 방송별 평균", "%", SLOT)
    chart("relative-price", "같은 중분류에서의 상대가격", "같은 원화 가격이라도 품목 안에서 저렴한 상품과 비싼 상품의 주문 양상이 다를 수 있다.",
          "relative_price_ratio_90d. 기준가를 이전 90일 같은 중분류의 다른 SKU별 최근 기준가 중앙값으로 나눈다.",
          _bins(RATIO, [.8, 1, 1.2]), *relative,
          "기획 입력 후보로 비교했다. 채택 예측식에는 상품 기준가와 편성·SKU 이력을 사용한다.")
    chart("history-sales", "유사 편성의 과거 순매출", "유사 편성의 확정 매출은 신규 방송의 이익 규모를 가늠할 수 있다.",
          "goal_history_net_sales. 같은 SKU·채널·길이·시간, SKU·채널·길이, 중분류·채널·길이·시간 순으로 3건 이상인 첫 양의 평균 순매출이다. 과거 순매출 구간은 백만원 단위다.",
          _bins("prior_sales_million", [1, 2, 4, 8]), *profit,
          "21일이 지난 과거 순매출만 사용하는 분모는 채택 예측식에서도 독립 변수로 유지했다.")
    proxy = goal_eda(f)["planning_proxy"]
    chart("goal-difficulty", "기획 목표의 과거 순매출 대비 배율", "목표의 강도가 방송 규모 차이를 반영할 수 있으며, 지원 결정 전 확정 시각이 중요하다.",
          "goal_to_prior_net_sales. 원천 매출목표금액(PSAL_GOAL_AMT)을 위 유사 편성의 과거 평균 순매출로 나눈 진단 변수다.",
          _bins("goal_to_prior_net_sales", [.5, 1, 1.5, 2]), *relative,
          "지원 결정 전 확정된 목표 버전과 등록시각이 검증될 때까지 예측·인과 통제 입력에서 보류했다.",
          f"예상수량·예상전환율을 점검한 {proxy['n']:,}건 중 {proxy['rounded_conversion_matches']:,}건에서 "
          "100 × 예상수량 ÷ 당회 실제 시청자를 소수 둘째 자리로 반올림하면 원천 예상전환율과 같았다.")
    chart("slot-hierarchy", "편성 조건별 과거 기준수량", "편성 횟수가 적은 시간·품목의 평균을 넓은 집단 쪽으로 보정하면 예상 수요가 안정될 수 있다.",
          "historical_slot_units. 채널·길이·등록 혜택에서 시작 시각, 중분류 순으로 세분하며 상위 집단 평균 8회분을 더해 보정한다.",
          _bins("historical_slot_units", [20, 40, 70]), *units, STRUCTURE,
          "등록 혜택 유형별로 과거 기준이 달라져 시나리오마다 다시 계산한다.")
    chart("sku-relative", "같은 편성 조건을 감안한 SKU의 상대 실적", "비슷한 편성에 들어가도 반복적으로 더 팔리는 상품이 있을 수 있다.",
          "sku_units_relative_to_slot. SKU의 과거 실적합 ÷ 해당 과거 편성의 기준수량 합을 관측 건수에 따라 1 쪽으로 보정한다.",
          _bins("known_sku_multiple", [.85, 1, 1.15]), "observed_slot_multiple",
          "당회 주문수량 ÷ 당회 편성 기준수량의 방송별 평균", "배", STRUCTURE,
          "SKU 이력이 없는 방송은 이 도표에서 제외하고 실제 예측에서는 중립값 1을 적용한다.")
    chart("structural-units", "편성과 상품을 결합한 기준수량", "상품 고유 수요와 편성 여건을 함께 반영하면 수량의 규모가 맞아질 수 있다.",
          "historical_unit_estimate = historical_slot_units × sku_units_relative_to_slot. 상위 집단에 기초한 편성 추정에 SKU 상대 실적을 곱한다.",
          _bins("historical_unit_estimate", [20, 40, 70]), *units, STRUCTURE)
    chart("margin", "유사 편성의 매출 대비 과거 공헌이익", "유사 품목·채널·혜택의 이익률이 판매수량을 이익으로 바꾸는 데 기여할 수 있다.",
          "historical_margin. 같은 채널·길이·등록혜택·중분류에서 과거 공헌이익 합 ÷ 주문금액 합을 계산한다. 과거 이익률은 백분율로 구간을 나눴다.",
          _bins("past_margin_pct", [18, 20, 22, 24]), "factual_margin_pct",
          "당회 실제 공헌이익 ÷ 주문금액의 방송별 평균", "%", STRUCTURE)
    offers = f.filter(C("registered_benefit").is_in(["coupon", "points"]))
    capped = offers.filter(C("effective_unit_benefit_rate") < C("offer_rate_pct") - 1e-8).height
    rates = {v: f"{v:g}%" for v in offers["offer_rate_pct"].drop_nulls().unique().sort()}
    chart("effective-benefit", "등록 요율과 1개 구매 시 한도 적용 요율", "같은 등록 요율도 기준가와 혜택 한도에 따라 실질 지원 폭이 달라진다.",
          "effective_unit_benefit_rate = min(등록 요율, 100 × 최대 혜택액 ÷ 기준가). 즉시할인·구매적립 등록 방송만 집계했다.",
          (C("offer_rate_pct").replace_strict(rates, default=None), list(rates.values())),
          "effective_unit_benefit_rate", "상품 1개 기준 한도 적용 등가 요율의 방송별 평균", "%", STRUCTURE,
          f"등록 요율보다 낮아지는 방송은 {offers.height:,}건 중 {capped:,}건이다. 복수 구매와 실제 사용률은 이 계산에 포함하지 않는다.",
          sample=offers)
    return cards


if __name__ == "__main__":
    file = Path(__file__).resolve().parents[1] / "data/processed/homeshop/stage2_broadcast_panel.parquet"
    print(json.dumps(run(pl.read_parquet(file)), ensure_ascii=False, allow_nan=False))
