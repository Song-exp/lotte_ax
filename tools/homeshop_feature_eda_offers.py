"""Registered offer strength and matched broadcast outcomes for the feature EDA."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


RAW = Path(__file__).resolve().parents[1] / "data/raw/홈쇼핑_AX_Challenge_데이터/data"
CELL = ["GOODS_CODE", "CHANNEL", "start_hour", "EXPT_RUN_MTIME", "LIVE_YN", "quarter"]
LEVELS = {"none": "등록 행사 없음", "coupon": "즉시할인 쿠폰", "points": "구매 적립", "gift": "사은품"}
OUTCOMES = {
    "VIEWER_CNT": "시청 노출(회)", "ORDER_COUNT": "총주문(건)", "CANCELLED_COUNT": "취소(건)",
    "RETURNED_COUNT": "반품(건)", "orders_net": "순주문(건)", "NET_SALE_AMT": "순주문액(원)",
    "FEE_PSAL_AMT": "수수료매출(원)", "CONTB_TOT_COST_AMT": "당사 공헌비용(원)",
    "CONTB_PRFT_AMT": "공헌이익(원)",
}
OFFERS = {
    **{f"coupon{rate}": f"쿠폰 {rate}%" for rate in (5, 7, 10, 12, 15)},
    **{f"points{rate}": f"적립 {rate}%" for rate in (3, 5, 7)},
    "gift": "사은품",
}
c = pl.col


def registered_offer():
    return (pl.when(c("registered_benefit").is_in(["coupon", "points"]))
            .then(pl.concat_str("registered_benefit", c("DC_SAVU_RATE").cast(pl.String)))
            .otherwise(c("registered_benefit")))


def category_frequency(frame, table):
    def frequencies(column, labels):
        counts = frame.group_by("CATEGORY_NM").agg(
            pl.len().alias("total"), *[(c(column) == key).sum().alias(key) for key in labels]
        ).sort("CATEGORY_NM")
        rows = []
        for category, total, *values in counts.iter_rows():
            if sum(values) != total:
                raise ValueError(f"Unclassified registered offer in {category}")
            rows.append([category, f"{total:,}", *[f"{n:,} ({n / total:.1%})" for n in values]])
        return table(["품목군", "전체 방송", *labels.values()], rows, "품목군별 방송 수와 행사 부착률 · " + column)

    return (frequencies("registered_benefit", LEVELS)
            + "<details><summary>품목군별 등록 요율까지 보기</summary>"
            + frequencies("offer", {"none": LEVELS["none"], **OFFERS}) + "</details>")


def offer_table(panel, table):
    frame = panel.with_columns(
        nominal=c("BASE_PRICE") * c("DC_SAVU_RATE") / 100
    ).with_columns(
        effective=100 * pl.min_horizontal("nominal", "MAX_DC_SAVU_AMT") / c("BASE_PRICE"),
        capped=c("nominal") > c("MAX_DC_SAVU_AMT"),
    )
    rows = []
    for arm, label in LEVELS.items():
        groups = frame.filter(c("registered_benefit") == arm).group_by("DC_SAVU_RATE").agg(
            pl.len().alias("airings"), c("GOODS_CODE").n_unique().alias("products"),
            c("MAX_DC_SAVU_AMT").min().alias("cap_min"), c("MAX_DC_SAVU_AMT").max().alias("cap_max"),
            c("effective").mean(), c("capped").sum(), c("PROMO_USED_COUNT").sum(),
            c("PROMO_ELIGIBLE_COUNT").sum(),
        ).sort("DC_SAVU_RATE")
        for rate, n, goods, low, high, effective, capped, used, eligible in groups.iter_rows():
            numeric = arm in {"coupon", "points"}
            cap = "해당 없음"
            if numeric:
                cap = f"{low:,}" if low == high else f"{low:,}~{high:,}"
            rows.append((f"{label} {rate}%" if numeric else label, f"{n:,}", f"{goods:,}", cap,
                         f"{effective:.2f}%" if numeric else "해당 없음",
                         f"{capped:,} ({capped/n:.1%})" if numeric else "해당 없음",
                         f"{used/eligible:.1%}" if eligible else "대상 주문 없음"))
    return table(["등록 조건", "방송 수", "상품 수", "등록 상한(원)", "평균 실효율", "상한으로 줄어든 방송", "적격 주문 중 사용"],
                 rows, "40·60분 전체 방송의 등록 조건별 상품·사용 분포")


def gift_summary(panel):
    gifts = pl.read_parquet(RAW / "promotion_gifts.parquet", columns=["PROMO_CODE", "GIFT_CODE", "PUAMT"])
    catalog = pl.read_parquet(RAW / "gifts.parquet", columns=["PROL_GIFT_CODE", "OPRI"])
    group = (panel.filter(c("registered_benefit") == "gift")
             .join(gifts, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
             .join(catalog, left_on="GIFT_CODE", right_on="PROL_GIFT_CODE", how="left", validate="m:1"))
    if group.select(pl.any_horizontal(c("PUAMT", "OPRI").is_null()).any()).item():
        raise ValueError("A registered gift is missing its cost or list value")
    kinds, cost_min, cost_median, cost_max, retail_min, retail_max, intensity = group.select(
        c("GIFT_CODE").n_unique(), c("PUAMT").min(), c("PUAMT").median().alias("med"),
        c("PUAMT").max().alias("max"), c("OPRI").min(), c("OPRI").max().alias("retail_max"),
        (100 * c("OPRI") / c("BASE_PRICE")).median().alias("relative_value"),
    ).row(0)
    return (f"사은품 지정 {group.height:,}회에는 {kinds:,}개 품목이 연결됐습니다. 지정 매입가는 "
            f"{cost_min:,}~{cost_max:,}원(방송 기준 중앙값 {cost_median:,.0f}원), 제안가는 "
            f"{retail_min:,}~{retail_max:,}원입니다. 제안가/본품 기준가의 중앙값은 {intensity:.1f}%입니다. "
            "고객에게 제시할 규모는 제안가로, 예상 지출은 매입가·지급 수량·당사 부담 약정으로 계산합니다.")


def coupon_origin_table(frame, mature, table):
    coupons = frame.filter(c("registered_benefit") == "coupon")
    five = coupons.filter(c("DC_SAVU_RATE") == 5)
    base = mature.filter(c("registered_benefit") == "none").select(CELL).unique()
    matched = five.filter(c("return_observed")).join(base, on=CELL, how="semi")
    counts = []
    labels = {"MD": "MD 즉석", "PL": "플러스", "MK": "마케팅"}
    if not coupons["COUPON_DIV_CODE"].is_in(list(labels)).fill_null(False).all():
        raise ValueError("Unclassified coupon type in regular broadcasts")
    for code, label in labels.items():
        counts.append((f"{code} · {label}", *(f'{group["COUPON_DIV_CODE"].eq(code).sum():,}'
                       for group in (coupons, five, matched))))
    rows = table(["쿠폰 구분", "전체 쿠폰(회)", "5% 쿠폰(회)", "미등록과 비교 가능한 5% 쿠폰(회)"],
                 counts, "마케팅 쿠폰 표기로 좁힐 때 남는 회차")
    return f"""<h3>마케팅팀이 고를 수 있는 쿠폰만 보면 몇 회인가요?</h3>
<p>원천의 쿠폰 구분(<code>COUPON_DIV_CODE</code>)을 확인했습니다. 마지막 열은 같은 상품·편성·분기에 등록 행사 없는 비교 방송이 있고
21일 이상 추적 가능한 5% 쿠폰 방송 수입니다.</p>{rows}
<p>쿠폰 5%의 통합 비교에는 세 종류가 함께 들어 있습니다. 마케터가 MK 쿠폰만 집행할 수 있는 안이라면 통합 평균을 그대로 적용하기 어렵습니다.
MK 표기는 등록된 쿠폰 종류입니다. 편성 때 확정됐는지, 나중에 추가됐는지, 비용을 어느 쪽이 부담했는지는 이 코드만으로 알 수 없습니다.</p>"""


def number(value, field, signed=False):
    digits = 0 if field.endswith("AMT") else 2
    return f"{value:+,.{digits}f}" if signed else f"{value:,.{digits}f}"


def observed_outcomes(mature, table):
    rows = []
    counts = ["ORDER_COUNT", "CANCELLED_COUNT", "RETURNED_COUNT", "orders_net"]
    money = ["NET_SALE_AMT", "FEE_PSAL_AMT", "CONTB_TOT_COST_AMT", "CONTB_PRFT_AMT"]
    for arm, label in LEVELS.items():
        groups = mature.filter(c("registered_benefit") == arm).group_by("DC_SAVU_RATE").agg(
            pl.len().alias("airings"), c(counts + money).mean()
        ).sort("DC_SAVU_RATE")
        for rate, n, *values in groups.iter_rows():
            row_label = f"{label} {rate}%" if arm in {"coupon", "points"} else label
            rows.append((row_label, f"{n:,}", *(number(v, k) for v, k in zip(values, counts + money, strict=True))))
    return table(["등록 조건", "방송 수", "총주문(건)", "취소(건)", "반품(건)", "순주문(건)", "순주문액(원)",
                  "수수료매출(원)", "당사 비용(원)", "공헌이익(원)"], rows,
                 "환불 추적이 가능한 방송의 등록 유형·요율별 회차당 성과")


def profit_chart(results):
    font_names = {item.name for item in font_manager.fontManager.ttflist}
    korean = next((item for item in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic")
                   if item in font_names), None)
    names = list(OFFERS.values() if korean else OFFERS.keys())
    with rc_context({"font.family": korean or "DejaVu Sans", "axes.unicode_minus": False}):
        fig = Figure(figsize=(8.3, 4.6), dpi=135, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for i, (estimate, lower, upper) in enumerate(results):
            ax.hlines(i, lower / 10000, upper / 10000, color="#397a91", linewidth=2)
            ax.plot(estimate / 10000, i, "o", color="#153c4d", markersize=6)
        ax.axvline(0, color="#505a64", linewidth=1, linestyle="--")
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - .5, -.5)
        ax.grid(axis="x", color="#e5eaed")
        ax.set_axisbelow(True)
        ax.set_xlabel("회차당 공헌이익 차이 (만원)" if korean else "Profit difference (KRW 10,000 per broadcast)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        png = BytesIO()
        fig.savefig(png, format="png")
    encoded = b64encode(png.getvalue()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{encoded}" style="max-width:100%;height:auto" '
            'width="865" alt="같은 편성·분기에서 등록 행사 없음 대비 각 행사의 회차당 공헌이익 차이와 95% 구간입니다. '
            '비교별 금액과 구간은 아래 표에서 확인할 수 있습니다.">'
            '<figcaption>점은 회차당 평균 차이, 가로선은 상품을 묶어 다시 추출한 95% 구간입니다. '
            '세로 점선은 두 안의 공헌이익이 같아지는 0원입니다.</figcaption></figure>')


def paired_outcomes(frame, base, trial):
    prepared = frame.filter(c("offer").is_in([base, trial]))
    grouped = prepared.group_by(*CELL, "offer").agg(pl.len().alias("n"), c(list(OUTCOMES)).mean())
    arms = []
    for condition in (base, trial):
        arms.append(grouped.filter(c("offer") == condition).drop("offer"))
    matched = arms[0].join(arms[1], on=CELL, how="inner", suffix="_trial", validate="1:1")
    if matched.is_empty():
        raise ValueError(f"No shared cells for {base} and {trial}")
    sku = matched["GOODS_CODE"].to_numpy()
    counts = matched["n_trial"].to_numpy()
    base_values = matched.select(list(OUTCOMES)).to_numpy()
    trial_values = matched.select([name + "_trial" for name in OUTCOMES]).to_numpy()
    goods, index = np.unique(sku, return_inverse=True)
    # A cell's target weight is the number of trial airings. Resampling retains all
    # matched cells and all target weights belonging to a given repeated product.
    sku_count = np.bincount(index, weights=counts)
    sku_diff = np.zeros((len(goods), len(OUTCOMES)))
    np.add.at(sku_diff, index, counts[:, None] * (trial_values - base_values))
    rng = np.random.default_rng(2873)
    resamples = rng.multinomial(len(goods), np.full(len(goods), 1 / len(goods)), size=3000)
    ci = np.quantile((resamples @ sku_diff) / (resamples @ sku_count)[:, None], [0.025, 0.975], axis=0)
    return {
        "episodes": (int(matched["n"].sum()), int(counts.sum())), "goods": len(goods), "cells": len(sku),
        "base": np.average(base_values, axis=0, weights=counts),
        "trial": np.average(trial_values, axis=0, weights=counts), "lo": ci[0], "hi": ci[1],
        "raw_base": prepared.filter(c("offer") == base).select(c(list(OUTCOMES)).mean()).row(0),
        "raw_trial": prepared.filter(c("offer") == trial).select(c(list(OUTCOMES)).mean()).row(0),
    }


def render_offers(panel, table):
    frame = panel.with_columns(
        quarter=c("BD_START_DT").dt.truncate("1q"),
        offer=registered_offer(),
    )
    mature = frame.filter(c("return_observed"))
    summaries = []
    profit_bounds = []
    details = []
    for trial, offer_label in OFFERS.items():
        label = offer_label + " − 등록 행사 없음"
        result = paired_outcomes(mature, "none", trial)
        diffs = result["trial"] - result["base"]
        profit_index = list(OUTCOMES).index("CONTB_PRFT_AMT")
        order_index = list(OUTCOMES).index("ORDER_COUNT")
        before, after = result["episodes"]
        net_index = list(OUTCOMES).index("orders_net")
        baseline_net = result["base"][net_index]
        net_lift = f"{diffs[net_index] / baseline_net:+.1%}" if baseline_net > 0 else "산출 불가"
        summaries.append((label, f"{before:,} / {after:,}", f'{result["goods"]:,}',
                          f"{diffs[order_index]:+.2f}", net_lift, f"{diffs[profit_index]:+,.0f}",
                          f'{result["lo"][profit_index]:+,.0f} ~ {result["hi"][profit_index]:+,.0f}'))
        profit_bounds.append((diffs[profit_index], result["lo"][profit_index], result["hi"][profit_index]))
        metrics = []
        for idx, (field, name) in enumerate(OUTCOMES.items()):
            metrics.append((name, number(result["raw_base"][idx], field), number(result["raw_trial"][idx], field),
                            number(result["base"][idx], field), number(result["trial"][idx], field),
                            number(diffs[idx], field, signed=True),
                            f'{number(result["lo"][idx], field, True)} ~ {number(result["hi"][idx], field, True)}'))
        body = table(["회차당 결과", "전체 기준", "전체 대안", "맞춘 기준", "맞춘 대안", "맞춘 차이", "차이의 95% 구간"],
                     metrics, f"{label}의 원평균과 동일 편성으로 맞춘 회차 평균")
        views, orders = (list(OUTCOMES).index(x) for x in ("VIEWER_CNT", "ORDER_COUNT"))
        conversions = 100 * np.array([result[arm][orders] / result[arm][views] for arm in ("base", "trial")])
        details.append(f"""<details><summary>{label} · 주문에서 이익까지</summary>
<p>맞춘 기준과 대안에서 노출 100회당 주문은 {conversions[0]:.2f}건과 {conversions[1]:.2f}건입니다
(대안 − 기준 {conversions[1] - conversions[0]:+.2f}%p). 같은 표준화 가중치로 집계한 주문을 노출로 나눴습니다.</p>
{body}</details>""")
    main = table(["대안 − 기준", "기준 / 대안 방송", "상품 수", "회차당 총주문 차이(건)", "원본 대비 순주문 증가율", "회차당 공헌이익 차이(원)",
                  "공헌이익 차이의 95% 구간(원)"], summaries, "동일 편성·분기 안에서 비교한 등록 행사별 성과")
    return f"""<section id="offers"><h2>어떤 행사 조건을 바꿔볼 수 있고, 비슷한 방송에서는 성과가 얼마나 달랐나요?</h2>
<h3>1. 고객에게 제공한 조건의 분포를 봅니다</h3>
<p>40·60분 방송 {panel.height:,}회에서 쿠폰과 적립의 등록 요율·상한을 읽었습니다. 본품 1개의 기준가에 요율을 곱하고 상한을 적용해
실효율을 구했습니다. 구매 수량이나 카드사에 따라 달라지는 개별 주문의 할인액은 아래 비율과 달라질 수 있습니다.</p>
{offer_table(panel, table)}
<h3>품목군별로 어떤 행사가 얼마나 자주 붙나요?</h3>
<p>각 비율의 분모는 해당 품목군의 40·60분 방송 전체입니다. 한 방송은 등록 조건 한 곳에 한 번 셉니다.</p>
{category_frequency(frame, table)}
<p>실효율은 방송별 실효율의 단순 평균입니다. ‘상한으로 줄어든 방송’은 기준가×요율이 상한을 초과한 회차입니다.
사용률은 등록 유형의 사용 주문 합계/적격 주문 합계입니다. 현재 방송에서 실현된 사용률은 사후 결과이며 미래 안에는 과거 유사 방송의 값이나 담당자 가정을 씁니다.</p>
<p>{gift_summary(panel)}</p>
{coupon_origin_table(frame, mature, table)}
<p><strong>피처 결정.</strong> 쿠폰·적립은 등록 유형, 요율, 본품 가격에 상한을 적용한 실효율을 후보로 씁니다.
같은 유형 안에서 상한값이 한 가지여서 변경 반응을 학습할 비교 사례는 없습니다. 사은품은 등록 여부와 지정 품목·제안가를 고객 조건에, 매입가를 비용 계산에 둡니다.
실제 지급비·청구할인액·무이자 수수료는 손익 검증에 사용합니다.</p>
<h3>2. 같은 상품·편성·분기의 회차당 주문과 이익을 비교합니다</h3>
<p>환불 관측창을 확보한 방송 {mature.height:,}회(종료일 최대 {mature["BD_END_DT"].max():%Y-%m-%d})에서
상품·채널·시작 시·예정 길이·생방송 여부·연도/분기가 같고 두 안 모두 있었던 조합을 찾았습니다.
각 조합의 기준과 대안 평균을 구하고 <strong>대안 방송 수</strong>로 양쪽에 똑같이 가중했습니다. 표의 방송 수는 가중 전 실제 회차입니다.</p>
<details><summary>편성 조건을 맞추기 전, 모든 등록 요율의 주문·취소·반품·손익</summary>
{observed_outcomes(mature, table)}
<p>각 안을 실제로 운영한 회차들의 단순 평균입니다. 서로 다른 상품·편성 구성이 포함돼 있습니다.</p></details>
{profit_chart(profit_bounds)}
{main}
<p>원본 대비 순주문 증가율은 (맞춘 행사 평균 − 맞춘 원본 평균) / 맞춘 원본 평균입니다.
각 행의 원본은 그 행사와 같은 조건에 편성됐던 등록 행사 없음 회차입니다. 행마다 대상 상품과 원본 회차 구성이 달라집니다.</p>
<p>95% 구간은 같은 상품에 속하는 모든 비교 회차를 묶어 3,000번 복원추출한 백분위 구간입니다. 표의 차이는 각 행의 대안 방송들이 속한 범위에만 해당합니다.
구간이 0을 포함하면 어느 방향의 차이인지 구분하기 어렵습니다. 상품 수가 작은 비교의 구간은 특히 불안정합니다.
진행자·기획 당시 예상수요·사전 카드 약정은 완전히 맞출 수 없어 구간이 0을 벗어나도 추가 지원의 인과 효과로 확정할 수 없습니다.</p>
{''.join(details)}
<p>‘전체’는 각 조건을 운영한 성숙 회차 전체의 단순 평균이고 ‘맞춘’ 값은 위 조건 안에서 표준화한 평균입니다.
종료 후 약 21일의 환불 추적이 가능한 회차를 골랐으며 방송 전수에는 최종 집계가 남습니다. 순주문은 총주문에서 취소와 반품을 빼고,
공헌이익은 수수료매출에서 원천 당사 공헌비용을 차감한 실현액입니다. 등록 행사가 없어도 카드 혜택이 실현된 방송이 있습니다.</p>
<p>자료는 방송 전수 패널과 원천 행사 사은품·사은품 마스터입니다
(<code>stage2_broadcast_panel.parquet</code>, <code>promotion_gifts</code>, <code>gifts</code>).</p></section>"""
