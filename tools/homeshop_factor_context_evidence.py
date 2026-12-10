"""Observed context for the existing TV and online forecast input fields."""

import polars as pl

from homeshop_content_tv import eligible_airings
from homeshop_dose_regression import DEVELOPMENT, FINAL, MATURITY, split


C = pl.col


def points(frame, label, outcome):
    measured = frame.select(label.alias("label"), C(outcome).cast(pl.Float64).alias("observed")).drop_nulls()
    return (measured.group_by("label").agg(pl.len().alias("n"), C("observed").mean().alias("value"))
            .sort("label").to_dicts())


def entry(key, title, hypothesis, feature, decision, frame, values, stat, result):
    return {"id": key, "title": title, "hypothesis": hypothesis, "feature": feature, "decision": decision,
            "unit": "개", "stat": stat, "result": result, "total": frame.height,
            "missing": frame.height - sum(p["n"] for p in values), "points": values}


def run(tv_panel, online_panel):
    tv_development, _ = split(tv_panel, DEVELOPMENT, FINAL - MATURITY)
    tv = eligible_airings(tv_development)
    short = tv_development.filter(C("EXPT_RUN_MTIME") == 5)
    dev = online_panel.filter(C("return_observed") & C("DATE").is_between(
        DEVELOPMENT.date(), (FINAL - MATURITY).date(), closed="left"))
    # These complete campaigns are far inside the observation window. For an ongoing
    # campaign the first eligible selling date reproduces its planning snapshot.
    campaigns = dev["ELIGIBLE_PROMO_CODE"].drop_nulls().unique()
    first_campaign_day = online_panel.filter(C("ELIGIBLE_PROMO_CODE").is_in(campaigns.implode()))["DATE"].min()
    if first_campaign_day == online_panel["DATE"].min():
        raise ValueError("Need the registered campaign start to resolve a left-censored planning cutoff")
    first_plan = dev["DATE"].min()
    if first_campaign_day is not None:
        first_plan = min(first_plan, first_campaign_day)
    online = online_panel.filter(C("return_observed") & (C("DATE") < first_plan - MATURITY))
    stat = "방송 1회당 취소·반품 전 총주문수량(ORD_CQTY)의 산술평균"
    tv_format = pl.concat([tv, short])
    fmt = points(tv_format.filter(C("CHANNEL").is_not_null()), pl.struct("CHANNEL", "EXPT_RUN_MTIME"), "ORD_CQTY")
    for point in fmt:
        channel = point["label"]["CHANNEL"]
        minutes = point["label"]["EXPT_RUN_MTIME"]
        point["reference"] = minutes == 5
        point["label"] = f"{channel} {minutes}분" + (" (참고)" if point["reference"] else "")
    summary = " · ".join(f"{p['label']} {p['value']:.1f}개" for p in fmt if not p["reference"])
    short_note = ""
    if short.height:
        first_long = tv.group_by("GOODS_CODE").agg(C("BD_END_DT").min().alias("first_long_end"))
        prior = (short.join(first_long, on="GOODS_CODE", how="inner", validate="m:1")
                 .filter(C("first_long_end") <= C("BD_START_DT")).height)
        short_note = (f" 개발 기간의 5분 재방송 {short.height:,}회 중 {prior:,}회({prior / short.height:.1%})는 "
                      "실적이 확인된 같은 상품의 40·60분 방송이 끝난 뒤에 시작했다. 이런 재편성 특성을 고려해 "
                      "5분 재방송은 그래프에 참고로 표시하고 1단계 예측과 2단계 방송 대조 표본에서 제외했다.")
    cards = [entry("tv-format", "TV 채널과 예정 방송 길이",
                   "같은 상품을 편성해도 채널의 시청 기반과 확보한 판매 시간이 다르면 회당 주문 규모가 다를 수 있다.",
                   "CHANNEL(LIVE·ONETV), EXPT_RUN_MTIME(40·60분), LIVE_YN을 기획 시점에 사용한다.",
                   "1단계의 기본 예측 입력과 2단계 방송 대조 조건에 유지했다. 채널·길이별 상품 및 혜택 구성이 서로 다를 수 있다."
                   + short_note,
                   tv_format, fmt, stat, f"{summary}. 40·60분 표본에서 LIVE는 전부 생방송이고 ONETV는 전부 비생방송이어서 "
                                         "채널 차이와 생방송 여부의 차이가 겹친다.")]
    hour = C("BD_START_DT").dt.hour()
    bands = {i: f"{i*4:02d}~{i*4+3:02d}시" for i in range(6)}
    hrs = points(tv, (hour // 4).replace_strict(bands), "ORD_CQTY")
    peak = max(hrs, key=lambda r: r["value"])
    cards.append(entry("tv-start-hour", "예정 시작 시간대와 TV 주문 규모",
                       "시청자가 모이는 시간과 상품 편성에 따라 같은 길이의 방송도 다른 수요 환경에서 시작한다.",
                       "BD_START_DT에서 한국 시각의 시작 시와 요일을 만든다. 모형에는 시작 시를 범주로 넣고 "
                       "도표에서는 관측된 시작 시를 4시간씩 묶었다.",
                       "시작 시각은 사전 예측과 방송 대조군의 일치 조건에 사용한다. 시간대별 시청자 수와 상품 구성 차이가 함께 반영된다.",
                       tv, hrs, stat, f"4시간 구간 중 {peak['label']}의 관측 평균이 {peak['value']:.1f}개로 가장 높았다. "
                                      "시간대를 바꿨을 때 같은 방송에서 생길 증분을 이 집계만으로 특정할 수 없다."))
    price = tv["BASE_PRICE"].drop_nulls()
    cuts = [price.quantile(q, interpolation="linear") for q in (.25, .5, .75)]
    bounds = [f"1 · {cuts[0]:,.0f}원 이하", f"2 · {cuts[0]:,.0f}원 초과~{cuts[1]:,.0f}원 이하",
              f"3 · {cuts[1]:,.0f}원 초과~{cuts[2]:,.0f}원 이하", f"4 · {cuts[2]:,.0f}원 초과"]
    prices = points(tv, C("BASE_PRICE").cut(cuts, labels=bounds).cast(pl.String), "ORD_CQTY")
    cards.append(entry("tv-base-price", "상품 기준가와 방송 1회당 주문수량",
                       "기획안에 정해진 기준가는 수량과 원화 이익의 규모를 함께 설명할 수 있다.",
                       "상품 기준가 BASE_PRICE(원)를 연속값으로 입력한다. 그래프는 개발 학습 방송의 기준가를 "
                       "25·50·75백분위에서 나눠 낮은 가격부터 표시했다. 경계와 같은 값은 낮은 구간에 넣었다.",
                       "TV 기준 모형의 가격 입력과 수량·매출·공헌이익 분해의 원 단위 환산에 사용한다. 상대가격은 별도 후보로 검증했다.",
                       tv, prices, stat, f"기준가가 가장 낮은 구간은 방송당 {prices[0]['value']:.1f}개, 가장 높은 구간은 "
                                         f"{prices[-1]['value']:.1f}개였다. 상품군이나 채널 비중이 달라 동일 SKU의 가격 탄력성으로 읽기 어렵다."))
    for channel in ("EC", "ETV"):
        group = online.filter(C("CHANNEL") == channel)
        volumes = points(group, C("CATEGORY_NM"), "sample_net_units")
        low, high = min(volumes, key=lambda r: r["value"]), max(volumes, key=lambda r: r["value"])
        cards.append(entry(f"online-{channel.lower()}-category", f"{channel} 중분류별 하루 표본 순판매수량",
                           "같은 채널의 상품군도 집객 규모와 단가가 달라 기획안의 기본 수요가 다를 수 있다.",
                           "online_daily_traffic의 CHANNEL·MGROUP·DATE가 한 행이다. 상품 마스터의 CATEGORY_NM으로 이름을 붙이고 "
                           "일치하는 표본 주문 중 최종 상태가 확정(OK)인 주문의 ORD_CQTY를 합산했다. 표본 주문 없는 날도 0개로 유지했다.",
                           "1단계에서 채널·중분류를 판매 콘텐츠의 기본 식별자로 사용한다. 2단계 대조는 같은 채널·중분류·요일·분기에서 "
                           "실제 등록 행사일과 미등록일을 비교한다.",
                           group, volumes, "동일 채널·중분류 판매일당 표본 순판매수량(sample_net_units)의 산술평균",
                           f"개발 학습 {group.height:,}행에서 {low['label']}은 하루 평균 {low['value']:.2f}개, "
                           f"{high['label']}은 {high['value']:.2f}개였다. 온라인 전체 주문으로 확대하기 전의 표본 단위다."))
    return cards
