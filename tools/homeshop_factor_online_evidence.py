"""Pre-decision EDA for online sales histories, ETV exposure and the Korean retail calendar."""

import polars as pl

from homeshop_content_online_features import CONTENT
from homeshop_content_tv import eligible_airings
from homeshop_dose_regression import DEVELOPMENT, FINAL, MATURITY, split
from homeshop_etv_airing_features import FIELDS, add_airing_history
from homeshop_online_history_candidates import MEANS, SESSION, UNIT_RATE, MARGIN, prepare
from homeshop_retail_calendar import add_calendar


C = pl.col
UNITS = "sample_net_units"
PROFIT = "sample_profit_krw"


def grouped_points(frame, key, outcome):
    return (frame.group_by(key).agg(pl.len().alias("n"), C(outcome).mean().alias("value"))
            .sort(key).rename({key: "label"}).to_dicts())


def binned(frame, id_, title, hypothesis, feature, field, outcome, unit, decision):
    # Keep ties together. Each channel/category has its own historical size distribution.
    known = frame.filter(C(field).is_finite() & C(outcome).is_finite()).with_columns(
        low=C(field).quantile(.25, interpolation="linear").over(CONTENT),
        high=C(field).quantile(.75, interpolation="linear").over(CONTENT))
    known = known.with_columns(band=pl.when(C(field) <= C("low")).then(pl.lit("1 · 하위"))
                              .when(C(field) <= C("high")).then(pl.lit("2 · 중간")).otherwise(pl.lit("3 · 상위")))
    points = grouped_points(known, "band", outcome)
    example_scope = "ETV" if frame["CHANNEL"].n_unique() == 1 else "EC"
    example = known.filter((C("CHANNEL") == example_scope) & (C("MGROUP") == "FO"))
    q25, q75 = example.select("low", "high").row(0)
    precision = 0 if unit in ("원", "세션") else 2
    values = " · ".join(f"{p['value']:,.{precision}f}" for p in points)
    return {"id": id_, "title": title, "hypothesis": hypothesis, "feature": feature,
            "stat": "채널·중분류 안에서 지표의 25·75백분위로 구분한 구간별 산술평균", "unit": unit,
            "points": points, "missing": frame.height - known.height, "total": frame.height,
            "result": f"하위·중간·상위 구간의 평균은 {values}{unit}였다. {example_scope} 식품의 두 경계는 "
                      f"{q25:,.3f}와 {q75:,.3f}였다. 경계의 동률은 낮은 구간에 넣었다.",
            "decision": decision}


def holiday(frame, scope, field, unit):
    labels = {"ordinary": "일반일", "before": "명절 전 14일", "after": "당일~7일 후"}
    points = grouped_points(frame, "festival_window", field)
    by_phase = {p["label"]: p for p in points}
    points = [dict(by_phase[k], label=label) for k, label in labels.items()]
    events = frame["festival_anchor"].drop_nulls().n_unique()
    return {"id": "holiday-tv" if scope == "TV" else "holiday-online", "title": f"{scope} 명절 전후의 판매수량",
            "hypothesis": "명절 선물 준비와 이후 배송 일정에 따라 같은 품목의 판매 시점이 바뀔 수 있다.",
            "feature": "판매일(DATE) 또는 방송 시작일(BD_START_DT)과 해당 연도 월력요항의 설·추석 당일을 연결했다. "
                       "MGROUP별로 전 14일과 당일~7일 후를 표시해 각각 7개씩 14개 이진 변수를 만든다.",
            "stat": "명절 구간별 관측 판매수량의 산술평균", "unit": unit, "points": points,
            "missing": 0, "total": frame.height,
            "result": f"7개 중분류가 함께 관측된 독립 명절은 {events}회다. 명절 전 {points[1]['n']:,}행, "
                      f"당일~7일 후 {points[2]['n']:,}행이 있다. 같은 명절에 관측된 여러 판매일과 방송이 공통된 수요 환경을 공유한다.",
            "decision": "할인과 상품 구성도 시기에 따라 달라질 수 있다. 예측 후보와 관측 대조의 민감도 조건으로 검증했고 "
                        "최종 기본 예측모형에는 명절 변수를 추가하지 않았다."}


def seasons(frame, scope, datefield, field, unit):
    # The chart reports per-category swing, so a larger category does not mask another's seasonality.
    means = (frame.with_columns(quarter=C(datefield).dt.quarter()).group_by("CATEGORY_NM", "quarter")
             .agg(pl.len().alias("count"), C(field).mean().alias("quarter_mean"), C(field).sum().alias("sold")))
    by_category = (means.group_by("CATEGORY_NM").agg(C("count").sum().alias("n"),
                   ((C("quarter_mean").max() - C("quarter_mean").min()) * 100 * C("count").sum()
                    / C("sold").sum()).alias("value"), C("quarter").n_unique().alias("quarters")).sort("CATEGORY_NM"))
    if by_category["quarters"].min() != 4 or by_category.height != 7:
        raise ValueError("Quarter range comparisons require four quarters in all seven merchandise groups")
    points = by_category.select(C("CATEGORY_NM").alias("label"), "n", "value").to_dicts()
    largest = max(points, key=lambda p: p["value"])
    return {"id": "season-tv" if scope == "TV" else "season-online", "title": f"{scope} 품목별 분기 판매 편차",
            "hypothesis": "식품·패션·생활 등 품목마다 연중 수요가 높은 시기가 다를 수 있다.",
            "feature": f"{datefield}의 연중 일자를 사인·코사인으로 변환하고 MGROUP별로 두 값을 부여했다(14개 변수). "
                       "관측 그래프는 같은 중분류의 각 분기 평균을 비교한다.",
            "stat": "(가장 높은 분기 평균 − 가장 낮은 분기 평균) ÷ 해당 중분류 전체 평균 × 100", "unit": "%",
            "points": points, "missing": 0, "total": frame.height,
            "result": f"가장 큰 분기 편차는 {largest['label']}의 {largest['value']:.1f}%였다. {unit} 단위의 판매수량 평균에서 계산했다. "
                      "서로 다른 연도의 같은 분기를 묶어 장기 추세와 상품 구성이 섞일 수 있다.",
            "decision": "품목별 곡선은 고정 시즌 시작일을 알 수 없을 때의 후보로 평가했다. 중분류 전체에서 시간외 오차가 "
                        "반복해서 줄어드는 근거가 없어 운영용 추가 변수는 보류했다."}


def run(panel, source, tv_panel):
    mature = prepare(panel, source).filter(C("return_observed"))
    window = mature.filter(C("DATE").is_between(DEVELOPMENT.date(), (FINAL - MATURITY).date(), closed="left"))
    cutoff = window["history_asof"].min() - MATURITY
    online = add_calendar(mature.filter(C("DATE") < cutoff), "DATE")
    tv_train, _ = split(eligible_airings(tv_panel), DEVELOPMENT, FINAL - MATURITY)
    tv_train = add_calendar(tv_train, "BD_START_DT")
    rows = [
        binned(online, "online-traffic", "최근 방문과 표본 순판매수량",
               "같은 채널·중분류에서 기획 전 방문 규모가 크면 이후 판매일의 수량도 많을 수 있다.",
               "online_daily_traffic.SESSION_CNT의 직전 7일 평균 sessions_mean_7d. 같은 요일 4주 평균 "
               "sessions_same_weekday_4w와 7일/28일 변화율 sessions_change_7v28도 계산했다.",
               "sessions_mean_7d", UNITS, "개",
               "EC 수량은 방문 이력을 사용한 릿지를 유지하고 ETV 수량은 방문·실적·행사 이력을 포함한 규모 보정 부스팅을 채택했다."),
        binned(online, "online-exposure", "사전 동일 요일 방문과 판매일 실제 방문 세션",
               "행사 전에 알 수 있었던 동일 요일의 방문으로 판매일 노출 규모를 추정할 수 있다.",
               f"{SESSION}은 이전 8개 동일 요일의 SESSION_CNT 평균으로 3회 이상일 때 계산한다. "
               "기준일 전날까지의 기록만 사용하고 실제 판매 요일을 맞춘다. 그래프의 결과값은 당일 SESSION_CNT다.",
               SESSION, "SESSION_CNT", "세션",
               "실제 세션은 방문량 예측의 학습 목표로만 쓰고 판매일 입력에서 제외했다. 예측 세션과 단위 세션당 판매율의 곱은 "
               "별도 검증했으며 최종 운영 모형에는 채택하지 않았다."),
        binned(online, "online-mature-units", "과거 확정 순판매수량과 이후 순판매수량",
               "반품까지 반영한 최근 수요가 같은 품목의 다음 판매 규모를 설명할 수 있다.",
               "주문 표본의 확정 주문(ORD_STAT_CODE=OK)에서 ORD_CQTY를 합산한 sample_net_units를 사용했다. "
               "기획 기준일 22일 전까지 접근 가능한 28일 평균 mature_units_mean_28d와 7일 평균−28일 평균을 계산했다.",
               "mature_units_mean_28d", UNITS, "개",
               "확정 수요는 EC·ETV 이익과 ETV 수량 모형의 이력 묶음에 포함한다. 해당 변수 하나의 독립 효과는 이 구간 평균에서 특정할 수 없다."),
        binned(online, "online-mature-profit", "과거 확정 이익과 이후 표본 공헌이익",
               "매출 규모뿐 아니라 품목별 이익 구조가 반복되면 과거 이익이 이후 실적을 설명한다.",
               "표본 주문별 CONTB_PRFT_AMT 합(sample_profit_krw)의 과거 확정 28일 평균 mature_profit_mean_28d. "
               "양수와 음수를 그대로 더하고, 표본 주문이 없는 판매일은 0원으로 포함했다.",
               "mature_profit_mean_28d", PROFIT, "원",
               "EC·ETV의 공헌이익은 방문·확정 수요·행사 과거 이력을 함께 쓴 릿지를 유지했다. 집계된 표본 공헌이익 범위에서 해석한다."),
        binned(online, "online-weekday-units", "동일 요일의 확정 수요",
               "판매일과 같은 요일을 맞추면 방문 및 구매의 주간 반복을 반영할 수 있다.",
               f"{MEANS[0]}은 최소 22일 전 같은 채널·중분류·판매 요일의 최근 8회 순수량 평균이다(최소 3회). "
               f"이익 {MEANS[1]}, 12회 이력의 세션 천 건당 수량 {UNIT_RATE}, 개당 이익 {MARGIN}도 검증했다.",
               MEANS[0], UNITS, "개",
               "동일 요일 이력은 단순 예측의 기준으로도 사용했다. 예약된 긴 행사는 기획일 기준으로 이력을 동결한 채 실제 판매 요일을 맞췄다."),
        binned(online, "online-offer-history", "직전 등록 행사 빈도와 이후 수량",
               "이전 행사의 반복 빈도가 고객 재방문이나 수요 소진과 함께 움직일 수 있다.",
               "ELIGIBLE_PROMO_CODE와 등록 혜택 유형을 이용해 전날까지 28일 중 행사일 비율 registered_share_28d, "
               "쿠폰일 비율 coupon_share_28d, 마지막 등록일까지 경과일 days_since_registered를 계산했다.",
               "registered_share_28d", UNITS, "개",
               "과거 혜택 이력은 입력 후보이고 당일 등록 유형과 요율은 변경하는 처치다. 행사를 자주 편성한 품목의 수요가 "
               "원래 높을 수 있어 과거 빈도별 단순 차이를 인과효과로 해석할 수 없다."),
        holiday(online, "EC·ETV", UNITS, "개"), seasons(online, "EC·ETV", "DATE", UNITS, "개"),
        holiday(tv_train, "TV", "ORD_CQTY", "개"), seasons(tv_train, "TV", "BD_START_DT", "ORD_CQTY", "개"),
    ]
    # The original TV feature is a day-start snapshot; match the event's planning date explicitly.
    snapshot = (add_airing_history(panel.select("CHANNEL", "DATE", "MGROUP"), tv_panel).filter(C("CHANNEL") == "ETV")
                .select("MGROUP", C("DATE").alias("history_asof"), *FIELDS))
    etv = online.filter(C("CHANNEL") == "ETV").join(snapshot, on=["MGROUP", "history_asof"], how="left", validate="m:1")
    rows.append(binned(etv, "etv-tv-history", "ETV 판매와 같은 품목의 사전 TV 편성",
                       "방송 편성이 많은 품목은 ETV 판매에서도 노출이 이어질 수 있다.",
                       "기획 기준일 이전 7일간 종료한 동일 MGROUP의 40·60분 방송 예정 길이(EXPT_RUN_MTIME) 합 "
                       "etv_tv_minutes_7d. 같은 기간 행사 방송 비율·고유 SKU 수와 마지막 방송 종료 후 경과시간도 산출했다.",
                       FIELDS[0], UNITS, "개", "품목 단위 과거 노출의 대리 지표다. 방송에서 ETV 주문으로 넘어온 고객을 "
                       "연결할 키가 없다. 이 변수 묶음을 추가한 기존 일별 후속 검증에서 오차가 커져 운영용 ETV 모형은 자체 방문·수요 이력을 쓴다."))
    half = (etv.with_columns(half=pl.concat_str(C("DATE").dt.year(),
            pl.when(C("DATE").dt.month() <= 6).then(pl.lit(" 상반기")).otherwise(pl.lit(" 하반기")))))
    points = grouped_points(half, "half", UNITS)
    rows.append({"id": "etv-trend", "title": "ETV의 장기 판매 추세", "hypothesis": "판매 규모가 여러 기간에 걸쳐 "
                 "증가하면 과거 평균을 중심으로 학습한 모형은 수량과 이익 총량을 낮게 예측할 수 있다.",
                 "feature": "DATE에서 학습 중앙일 기준 경과 연수를 만들고 채널·중분류별 시간 기울기를 추정했다. 연중 주기·요일·행사를 함께 통제했다.",
                 "unit": "개", "stat": "반기별 ETV 중분류·일 표본 순판매수량의 산술평균", "points": points,
                 "missing": 0, "total": etv.height,
                 "result": f"첫 관측 반기 평균 {points[0]['value']:.2f}개, 마지막 관측 반기 평균 {points[-1]['value']:.2f}개였다. "
                           "첫해 11월부터, 마지막 해 4월 초까지만 포함해 두 끝 반기의 계절 구성은 다르다.",
                 "decision": "이력과 기획 조건을 맞춘 별도 세 과거 평가에서 추세 추가 후 ETV의 총량 편향 절댓값은 수량·이익 모두 "
                             "3회 감소했으나 이익의 일별 정규화 오차는 3회 모두 커졌다. 최종 ETV 일별 예측에는 추세 변수를 채택하지 않았다."})
    for row in rows:
        if sum(p["n"] for p in row["points"]) + row["missing"] != row["total"]:
            raise ValueError(f"Counts do not reconcile for {row['id']}")
    return rows
