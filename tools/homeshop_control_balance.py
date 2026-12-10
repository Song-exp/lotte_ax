"""Check the retrospective promotion comparison against history available before airing."""

from datetime import timedelta
from math import sqrt

import numpy as np
import polars as pl


C = pl.col
HISTORY = ["GOODS_CODE", "CHANNEL", "EXPT_RUN_MTIME"]
CELL = [*HISTORY, "start_hour", "LIVE_YN", "quarter"]


def _history(panel):
    broadcasts = panel.sort(*HISTORY, "BD_START_DT", "BD_PRGM_ID").with_columns(
        month=C("BD_START_DT").dt.truncate("1mo"),
        quarter=C("BD_START_DT").dt.truncate("1q"),
        minute=C("BD_START_DT").dt.minute(),
        calendar_day=(C("BD_START_DT").dt.date() - C("BD_START_DT").dt.date().min()).dt.total_days(),
        quarter_day=(C("BD_START_DT") - C("BD_START_DT").dt.truncate("1q")).dt.total_days(),
        last_end=C("BD_END_DT").shift().over(HISTORY),
        last_control=C("is_control").shift().over(HISTORY),
        last_offer=C("registered_benefit").shift().over(HISTORY),
        last_promo_end=pl.when(~C("is_control")).then(C("BD_END_DT")).forward_fill().shift().over(HISTORY),
    )
    if broadcasts.filter(C("last_end") > C("BD_START_DT")).height:
        raise ValueError("An airing starts before its previous comparable airing ends")
    first = broadcasts["BD_START_DT"].min()
    batches = []
    for cutoff in sorted(broadcasts["month"].unique()):
        previous = broadcasts.filter(C("BD_END_DT") <= cutoff)
        recent = C("BD_END_DT") > cutoff - timedelta(days=28)
        stats = previous.group_by(HISTORY).agg(
            pl.len().alias("count_all"),
            C("ORDER_COUNT").mean().alias("mean_all"),
            C("ORDER_COUNT").filter(C("is_control")).mean().alias("mean_control"),
            C("ORDER_COUNT").last().alias("prior_order"),
            C("ORDER_COUNT").diff().last().alias("prior_trend"),
            C("ORDER_COUNT").filter(C("is_control")).diff().last().alias("control_trend"),
            recent.sum().alias("count_recent"),
        )
        batches.append(broadcasts.filter(C("month") == cutoff).join(stats, on=HISTORY, how="left", validate="m:1")
                       .with_columns(C("count_all").fill_null(0),
                                     pl.when(pl.lit(cutoff - timedelta(days=28) >= first))
                                     .then(C("count_recent").fill_null(0)).alias("count_recent")))
    return pl.concat(batches).with_columns(
        gap=(C("BD_START_DT") - C("last_end")).dt.total_seconds() / 86400,
        promo_gap=(C("BD_START_DT") - C("last_promo_end")).dt.total_seconds() / 86400,
        days_covered=(C("BD_START_DT") - pl.lit(first)).dt.total_days(),
        last_promo=(~C("last_control")).cast(pl.Float64),
        weekend=C("BD_START_DT").dt.weekday() >= 6,
        special=C("SPCOT_YN") == "Y",
    )


def _shared(frame):
    counts = frame.group_by(CELL).agg(C("is_control").sum().alias("n_control"),
                                      (~C("is_control")).sum().alias("n_offer"))
    counts = counts.filter((C("n_control") > 0) & (C("n_offer") > 0)).with_row_index("_cell")
    return frame.join(counts, on=CELL, how="inner", validate="m:1")


def _moments(values, weights):
    keep = np.isfinite(values) & (weights > 0)
    if not keep.any():
        return np.nan, np.nan
    mean = np.average(values[keep], weights=weights[keep])
    return mean, np.average((values[keep] - mean) ** 2, weights=weights[keep])


def _fmt(value, digits=1):
    return f"{value:,.{digits}f}" if np.isfinite(value) else "—"


def _balance(frame, matched, measures, table):
    base_mask = frame["is_control"].to_numpy()
    target_base = matched["is_control"].to_numpy()
    groups = matched["_cell"].to_numpy()
    sizes = matched["n_offer"].to_numpy()
    rows = []
    chart = []
    for column, label, digits in measures:
        raw = frame[column].cast(pl.Float64).to_numpy()
        values = matched[column].cast(pl.Float64).to_numpy()
        raw_pair = [_moments(raw[mask], np.ones(mask.sum())) for mask in (base_mask, ~base_mask)]
        scale = sqrt((raw_pair[0][1] + raw_pair[1][1]) / 2)
        # Rebuild within-arm weights after dropping missing values. Only cells with
        # at least one observed value on both sides can compare conditional means.
        valid = np.isfinite(values)
        cells = matched["_cell"].n_unique()
        left = np.bincount(groups[valid & target_base], minlength=cells)
        right = np.bincount(groups[valid & ~target_base], minlength=cells)
        shared = (left > 0) & (right > 0)
        weights = sizes / np.maximum(1, np.where(target_base, left[groups], right[groups]))
        weights = np.where(shared[groups] & valid, weights, 0.0)
        matched_means = [_moments(values[mask], weights[mask])[0] for mask in (target_base, ~target_base)]
        arm_weights = np.where(target_base, sizes / matched["n_control"].to_numpy(), 1)
        missing = [_moments((~valid[mask]).astype(float), arm_weights[mask])[0] * 100
                   for mask in (target_base, ~target_base)]
        raw_means = [pair[0] for pair in raw_pair]
        raw_missing = [100 * (~np.isfinite(raw[mask])).mean() if mask.any() else np.nan
                       for mask in (base_mask, ~base_mask)]

        def pair(numbers):
            return " / ".join(_fmt(item, digits) for item in numbers)

        def smd(means):
            return _fmt((means[1] - means[0]) / scale, 2) if scale > 0 else "—"

        rows.append([label, pair(raw_means), smd(raw_means), pair(matched_means), smd(matched_means),
                     f"{shared.sum():,}", " / ".join(_fmt(item) for item in raw_missing),
                     " / ".join(_fmt(item) for item in missing)])
        if column in {"mean_all", "prior_order", "last_promo", "gap"} and scale > 0 and np.all(np.isfinite(matched_means)):
            chart.append((label, abs(raw_means[1] - raw_means[0]) / scale,
                          abs(matched_means[1] - matched_means[0]) / scale))
    scale_max = max([1, *(value for _, before, after in chart for value in (before, after))])
    lines = []
    for label, before, after in chart:
        bars = []
        for name, value, style in [("전체", before, "raw"), ("일치 후", after, "matched")]:
            bars.append(f'<div class="smd-row"><span>{name}</span><span class="smd-track" aria-hidden="true">'
                        f'<i class="{style}" style="width:{100 * value / scale_max:.2f}%"></i></span>'
                        f'<b>{value:.2f}</b></div>')
        lines.append(f'<div class="smd-item"><strong>{label}</strong>{"".join(bars)}</div>')
    figure = ('<figure class="smd-figure"><figcaption>편성을 맞추기 전후의 표준화 평균차 크기 · '
              '0에 가까울수록 양쪽 평균이 비슷합니다.</figcaption>' + "".join(lines) + '</figure>')
    full_table = table(["사전 인자", "전체 대조 / 행사", "전체 SMD", "맞춘 대조 / 행사", "맞춘 SMD",
                  "양쪽 유효 셀", "전체 결측률(%) 대조 / 행사", "맞춘 결측률(%) 대조 / 행사"],
                 rows, "편성 비교 전후 사전 인자의 균형")
    return figure + '<details><summary>인자별 양쪽 평균·차이의 방향·결측률 보기</summary>' + full_table + '</details>'


def _placebo(matched, table):
    rows = []
    for column, label in [("prior_order", "월초 이전 가장 최근 주문(건)"),
                          ("prior_trend", "월초 이전 마지막 두 회차 주문 차이(건)"),
                          ("control_trend", "월초 이전 무프로모션 두 회차 주문 차이(건)")]:
        means = (matched.group_by(*CELL, "is_control").agg(C(column).mean().alias("mean"),
                                                        C("n_offer").first())
                 .drop_nulls("mean"))
        base = means.filter(C("is_control")).select(*CELL, C("mean").alias("before"))
        pairs = means.filter(~C("is_control")).join(base, on=CELL).with_columns(
            weighted=(C("mean") - C("before")) * C("n_offer"))
        products = pairs.group_by("GOODS_CODE").agg(C("weighted").sum(), C("n_offer").sum())
        n = products.height
        diff = lower = upper = np.nan
        if n:
            weighted = products.sort("GOODS_CODE").select("weighted", "n_offer").to_numpy()
            diff = weighted[:, 0].sum() / weighted[:, 1].sum()
            if n >= 2:
                rng = np.random.default_rng(14029)
                totals = rng.multinomial(n, np.full(n, 1/n), size=2000) @ weighted
                lower, upper = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])
        rows.append([label, f"{pairs.height:,}", f"{n:,}", _fmt(diff, 2),
                     f"{_fmt(lower, 2)} ~ {_fmt(upper, 2)}"])
    return table(["사전 결과", "양쪽 관측 셀", "상품", "행사 − 대조", "상품 단위 95% 구간"],
                 rows, "행사 이전 주문 차이와 상품 군집 재표본 구간")


def _carryover(frame, table):
    previous = (pl.when(C("last_control").is_null()).then(pl.lit("관측 이력 없음"))
                .when(C("last_control")).then(pl.lit("무프로모션"))
                .when(C("last_offer") == "none").then(pl.lit("미등록·청구할인 실현"))
                .when(C("last_offer") == "coupon").then(pl.lit("쿠폰"))
                .when(C("last_offer") == "points").then(pl.lit("적립"))
                .when(C("last_offer") == "gift").then(pl.lit("사은품")).otherwise(pl.lit("기타")))
    arms = (frame.filter(C("is_control")).with_columns(previous.alias("previous")).group_by("previous")
            .agg(pl.len(), C("gap").median(), C("ORDER_COUNT").mean(), C("orders_net").mean(),
                 C("CONTB_PRFT_AMT").mean()).sort("len", descending=True))
    results = [[name, f"{n:,}", _fmt(gap if gap is not None else np.nan), _fmt(gross), _fmt(net), _fmt(profit, 0)]
               for name, n, gap, gross, net, profit in arms.iter_rows()]
    washouts = []
    for days in [0, 7, 28, 90]:
        subset = frame if days == 0 else frame.filter(
            (C("days_covered") >= days) & (C("promo_gap").is_null() | (C("promo_gap") >= days)))
        paired = _shared(subset)
        mask = paired["is_control"]
        washouts.append(["제한 없음" if days == 0 else f"{days}일", f"{subset.height:,}",
                         f"{mask.sum():,}", f"{(~mask).sum():,}", f"{paired['GOODS_CODE'].n_unique():,}",
                         f"{paired['_cell'].n_unique():,}"])
    return (table(["직전 장편 상태", "현재 대조 회차", "간격 중앙값(일)", "평균 총주문", "평균 순주문",
                   "평균 공헌이익(원)"], results, "현재 대조군의 직전 행사 상태별 실적") +
            table(["앞선 행사 없는 기간", "기간 요건 충족 회차", "공통셀 대조 회차", "공통셀 행사 회차", "상품", "셀"],
                  washouts, "최근 행사를 제외한 뒤 남는 비교 표본"))


def render_balance(panel, table, directory):
    if panel["is_control"].null_count() or panel["BD_PRGM_ID"].n_unique() != panel.height:
        raise ValueError("Balance EDA requires unique airings with a known control flag")
    frame = _history(panel).filter(C("return_observed"))
    measures = [("BASE_PRICE", "상품 기준가(원)", 0), ("special", "특약 비율(0~1)", 3),
                ("minute", "시작 분", 1), ("calendar_day", "관측 시작 후 날짜(일)", 1),
                ("quarter_day", "분기 시작 후 일수", 1), ("weekend", "주말 비율(0~1)", 3),
                ("count_all", "월초 이전 회차 수", 1), ("count_recent", "월초 직전 28일 회차 수", 2),
                ("mean_all", "과거 전체 평균 주문(건)", 1), ("mean_control", "과거 무프로모션 평균 주문(건)", 1),
                ("prior_order", "월초 이전 최근 주문(건)", 1), ("prior_trend", "최근 두 회차 주문 차이(건)", 1),
                ("control_trend", "최근 무프로모션 두 회차 주문 차이(건)", 1),
                ("last_promo", "직전 회차가 행사인 비율(0~1)", 3), ("gap", "직전 장편 종료 후 경과일", 1)]
    for day, label in enumerate("월화수목금토일", start=1):
        name = f"weekday_{day}"
        frame = frame.with_columns((C("weekday") == day).alias(name))
        measures.append((name, f"{label}요일 비율(0~1)", 3))
    path = directory / "동시간대_경쟁편성" / "내부방송_동시편성.parquet"
    competition = "동시간대 외부 편성 파일이 없어 이 실행에서는 경쟁 조건의 균형을 계산하지 못했습니다."
    if path.is_file():
        columns = ["BD_PRGM_ID", "competition_status", "observed_overlap_share"]
        external = pl.read_parquet(path, columns=columns).with_columns(pl.lit(True).alias("in_pilot"))
        frame = frame.join(external, on="BD_PRGM_ID", how="left", validate="1:1").with_columns(
            (C("competition_status") == "unknown").alias("competition_unknown"),
            pl.when(C("competition_status").is_in(["observed_match", "observed_no_match"]))
            .then((C("competition_status") == "observed_match").cast(pl.Float64)).alias("competition_match"),
            pl.when(C("competition_status").is_in(["observed_match", "observed_no_match"]))
            .then(C("observed_overlap_share")).alias("known_overlap"),
            C("in_pilot").fill_null(False))
        measures.extend([("in_pilot", "경쟁 파일럿 포함 비율(0~1)", 3),
                         ("competition_unknown", "파일럿 내 판정 미상 비율(0~1)", 3),
                         ("competition_match", "판정된 회차의 동종 경쟁 비율(0~1)", 3),
                         ("known_overlap", "판정된 회차의 관측 겹침 비율(0~1)", 3)])
        competition = ("외부 경쟁은 2026년 6~10월 LIVE 일부 품목·4개사 파일럿입니다. 파일럿 밖과 안의 판정 미상을 구분하고, "
                       "동종 경쟁과 겹침 시간은 판정된 회차끼리 비교했습니다. 실제 방송 구간에서 계산해 편성 결정 당시의 가용성은 미정입니다.")
    matched = _shared(frame)
    base = matched["is_control"]
    return f"""<section id="control-balance"><h2>비교 전 수요와 편성은 얼마나 비슷한가요?</h2>
<p>40·60분 중 환불 추적 21일이 확보된 {frame.height:,}회에서 같은 상품·채널·시작 시·예정 길이·생방송 여부·연도 분기에 양쪽이 있는 셀을 찾았습니다.
대조 {base.sum():,}회와 행사 {(~base).sum():,}회, 상품 {matched['GOODS_CODE'].n_unique():,}종, 셀 {matched['_cell'].n_unique():,}개가 남았습니다.
무이자 단독 회차도 대조에 포함합니다. 행사에는 등록 행사와 미등록 상태에서 청구할인이 실현된 회차를 포함합니다.</p>
<h3>편성과 과거 수요의 균형</h3>
<p>전체 값은 각 회차의 단순 평균입니다. 매칭 후에는 각 셀의 행사 회차 수를 양쪽에 같은 비중으로 주었습니다.
값이 결측인 인자는 양쪽 모두 유효 관측이 있는 셀에서만 평균을 계산했습니다. 결측률은 공통셀 전체의 원래 가중치로 계산했습니다.
표준화 평균차(SMD)는 행사 평균에서 대조 평균을 빼고 매칭 전 양쪽 분산 평균의 제곱근으로 나눴습니다.
절댓값이 클수록 원래 변동에 비해 두 군의 차이가 큽니다. 분산이나 유효 표본이 없는 값은 ‘—’입니다.</p>
{_balance(frame, matched, measures, table)}
<p>같은 상품을 맞추면 고정 기준가·특약 조건도 맞습니다. 원 단위 가격은 쿠폰 상한과 이익 계산에 유지합니다.
시작 시·길이·채널은 비교 범위를 고정하며, 시작 분·요일은 잔여 불균형을 봅니다. 주말 비율이 비슷해도 개별 요일은 다를 수 있습니다.
연도·분기는 정확히 맞추고, 분기 안의 일자는 계절·시기 차이를 확인하는 보조 변수로 둡니다.</p>
<p>월초 이전 전체 평균 주문은 수요 보정 후보입니다. 무프로모션 이력만 사용하거나 주문 추세까지 요구하면 양측 유효 셀과 결측률이 달라지므로 별도 민감도로 둡니다.
직전 행사 여부·최근 횟수·간격은 이월과 반복 배정을 점검하는 데 유지합니다.
이력은 같은 상품·채널·예정 길이의 장편에서 구했습니다. 평균과 추세에는 해당 월 1일 0시까지 끝난 회차만 쓰고,
직전 장편 상태와 간격은 현재 방송 시작 직전까지 확인합니다. 28일의 관측 기간이 부족하면 최근 횟수는 미상입니다.
무프로모션 이력은 과거에 실현된 결제 상태를 사용하므로 실제 의사결정에 쓸 때는 당시 정산 확인 시점도 필요합니다.</p>
<h3>사전 주문으로 가짜 효과 점검</h3>
<p>현재 행사가 과거 주문을 바꿀 수 없다는 점을 이용합니다. 차이가 남으면 과거 수요에 따른 선별이나 이월 가능성을 살핍니다.
추세는 최근 주문에서 그 직전 주문을 뺀 건수입니다. 한 셀 안에서 회차들의 과거 이력이 겹칠 수 있고, 뒤 회차의 이력에 앞 회차가 들어갈 수 있습니다.
상품을 묶어 2,000번 재표본했고, 상품 한 개만 남으면 구간을 표시하지 않았습니다.
구간에 0이 들어도 배정의 무작위성이나 평행추세를 보장하지 않습니다.</p>
{_placebo(matched, table)}
<h3>직전 행사의 이월 가능성과 관측 범위</h3>
<p>첫 표는 현재 대조군 안에서 직전 장편 상태가 다른 회차의 단순 평균입니다. 상품과 편성 구성이 섞여 있습니다.
둘째 표는 양쪽 모두 동일하게 최근 7·28·90일 내 같은 상품·채널·길이의 장편 행사가 없었던 회차를 남기고 공통셀을 다시 찾았습니다.
관측 시작부터 해당 기간이 지나야 포함합니다. 기간은 표본 손실을 확인하는 민감도 조건입니다.</p>
{_carryover(frame, table)}
<p>{competition} 사전 수요와 이력은 효과 비교의 보정 후보로 유지하고, 낮은 양측 이력률이나 날짜 제한으로 비교 셀이 좁아지는 범위를 표시합니다.
예산·상품별 재고·쇼호스트와 혜택을 배정한 이유는 이 균형표에서 검증할 수 없습니다.</p></section>"""
