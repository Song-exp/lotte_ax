"""Month-start features and descriptive comparisons for broadcast conversion EDA."""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl


SKU = ["GOODS_CODE", "CHANNEL"]
SUPPLIER = ["ENTP_CODE", "MGROUP"]
ORDERS = pl.col("ORDER_COUNT")
VIEWS = pl.col("VIEWER_CNT").cast(pl.Int64)
GRAIN = ["CHANNEL", "MGROUP", "price_band"]


def ratio(numerator, denominator):
    return pl.when(denominator > 0).then(numerator / denominator)


def rate_lookup(history, keys, name):
    return history.group_by(keys).agg(ratio(ORDERS.sum(), VIEWS.sum()).alias(name))


def online_lookback(traffic, cutoff):
    recent_start = cutoff - timedelta(days=7)
    prior_start = recent_start - timedelta(days=28)
    dates = pl.col("DATE")
    in_recent = dates >= recent_start
    windows = (traffic.filter((dates >= prior_start) & (dates < cutoff))
               .group_by("MGROUP", "CHANNEL").agg(
                   dates.filter(in_recent).n_unique().alias("recent_days"),
                   dates.filter(~in_recent).n_unique().alias("prior_days"),
                   pl.col("SESSION_CNT").filter(in_recent).sum().alias("recent"),
                   pl.col("SESSION_CNT").filter(~in_recent).sum().alias("prior"),
               ).with_columns(
                   pl.when((pl.col("recent_days") == 7) & (pl.col("prior_days") == 28))
                   .then(ratio(pl.col("recent") / 7, pl.col("prior") / 28)).alias("interest")))
    return windows.group_by("MGROUP").agg(*[
        pl.col("interest").filter(pl.col("CHANNEL") == channel).first().alias(f"{channel.lower()}_interest")
        for channel in ("EC", "ETV")
    ])


def month_features(batch, history, cutoff, traffic):
    elapsed = (cutoff.date() - pl.col("date")).dt.total_days()
    last_28 = elapsed <= 28
    last_90 = elapsed <= 90
    sku_rates = history.group_by(SKU).agg(
        pl.len().alias("sku_history"),
        ratio(ORDERS.last(), VIEWS.last()).alias("sku_last_cvr"),
        ratio(ORDERS.tail(3).sum(), VIEWS.tail(3).sum()).alias("sku_last3_cvr"),
        ratio(ORDERS.sum(), VIEWS.sum()).alias("sku_cum_cvr"),
        ratio(ORDERS.filter(last_28).sum(), VIEWS.filter(last_28).sum()).alias("sku_28d_cvr"),
        ratio(ORDERS.filter(last_90).sum(), VIEWS.filter(last_90).sum()).alias("sku_90d_cvr"),
        ratio(pl.col("APP_ORDER_COUNT").sum(), ORDERS.sum()).alias("app_share"),
        elapsed.last().alias("sku_gap_days"),
    )
    batch = batch.join(sku_rates, on=SKU, how="left", validate="m:1").with_columns(
        pl.col("sku_history").fill_null(0))
    levels = [(["MGROUP"], "cat_cvr"), (["MGROUP", "CHANNEL"], "cat_channel_cvr"),
              (["MGROUP", "CHANNEL", "hour"], "fallback_hour_cvr"),
              (["MGROUP", "CHANNEL", "hour", "price_band"], "fine_fallback_hour_cvr"),
              (["MGROUP", "CHANNEL", "slot"], "fallback_cvr"),
              (["MGROUP", "CHANNEL", "slot", "price_band"], "fine_fallback_cvr")]
    for keys, name in levels:
        batch = batch.join(rate_lookup(history, keys, name), on=keys, how="left", validate="m:1")
    batch = batch.with_columns(pl.lit(history.select(ratio(ORDERS.sum(), VIEWS.sum())).item(),
                                      dtype=pl.Float64).alias("global_cvr"))

    # Remove every prior observation of the current product, including observations on the other channel.
    vendor = history.group_by(SUPPLIER).agg(ORDERS.sum().alias("_vo"), VIEWS.sum().alias("_vv"))
    own = history.group_by([*SUPPLIER, "GOODS_CODE"]).agg(ORDERS.sum().alias("_o"), VIEWS.sum().alias("_v"))
    batch = (batch.join(vendor, on=SUPPLIER, how="left", validate="m:1")
             .join(own, on=[*SUPPLIER, "GOODS_CODE"], how="left", validate="m:1")
             .with_columns(ratio(pl.col("_vo") - pl.col("_o").fill_null(0),
                                 pl.col("_vv") - pl.col("_v").fill_null(0)).alias("supplier_cvr"))
             .drop("_vo", "_vv", "_o", "_v"))
    prices = (history.unique(subset=["MGROUP", "GOODS_CODE"], keep="last")
              .group_by("MGROUP").agg(pl.col("BASE_PRICE").median().alias("_median")))
    batch = (batch.join(prices, on="MGROUP", how="left", validate="m:1")
             .with_columns(ratio(pl.col("BASE_PRICE"), pl.col("_median")).alias("relative_price"))
             .drop("_median"))

    for days in (7, 28):
        name = f"recent_category_airings_{days}d"
        recent = history.filter(elapsed <= days)
        group_count = recent.group_by(GRAIN).len("_group")
        own_count = recent.group_by([*GRAIN, "GOODS_CODE"]).len("_own")
        batch = (batch.join(group_count, on=GRAIN, how="left", validate="m:1")
                 .join(own_count, on=[*GRAIN, "GOODS_CODE"], how="left", validate="m:1")
                 .with_columns((pl.col("_group").fill_null(0) - pl.col("_own").fill_null(0)).alias(name))
                 .drop("_group", "_own"))
        if not history.height or history["date"].min() > cutoff.date() - timedelta(days=days):
            batch = batch.with_columns(pl.lit(None, dtype=pl.UInt32).alias(name))
    return batch.join(online_lookback(traffic, cutoff.date()), on="MGROUP", how="left", validate="m:1")


def prepare_features(frame, source):
    """Calculate each month's features using the same information cutoff for every candidate."""
    traffic = (pl.read_parquet(Path(source) / "data" / "online_daily_traffic.parquet",
                               columns=["DATE", "CHANNEL", "MGROUP", "SESSION_CNT"])
               .with_columns(pl.col("DATE").cast(pl.Date)))
    ordered = frame.sort("BD_END_DT", "BD_PRGM_ID")
    cols = list(dict.fromkeys([*SKU, *SUPPLIER, *GRAIN, "slot", "hour", "date", "BD_END_DT",
                               "ORDER_COUNT", "VIEWER_CNT", "APP_ORDER_COUNT", "BASE_PRICE"]))
    months = []
    for month in sorted(ordered["month"].unique()):
        cutoff = datetime.fromisoformat(month + "-01")
        history = ordered.filter(pl.col("BD_END_DT") <= cutoff).select(cols)
        batch = ordered.filter(pl.col("month") == month)
        months.append(month_features(batch, history, cutoff, traffic))
    prepared = pl.concat(months)
    # Both channels' schedules must be available when this proposed schedule feature is used.
    peer = (frame.group_by("BD_START_DT").agg(
        pl.len().alias("_rows"), pl.col("CHANNEL").n_unique().alias("_channels"),
        pl.col("MGROUP").n_unique().alias("_categories"))
        .select("BD_START_DT", pl.when((pl.col("_rows") == 2) & (pl.col("_channels") == 2))
                .then(pl.col("_categories") == 1).alias("peer_category")))
    result = prepared.join(peer, on="BD_START_DT", how="left", validate="m:1").sort("BD_START_DT", "BD_PRGM_ID")
    if result.height != frame.height or result["BD_PRGM_ID"].n_unique() != frame.height:
        raise ValueError("Month-start features changed the number of broadcasts")
    return result


def error_pp(frame, prediction):
    valid = frame.filter(prediction.is_not_null())
    if not valid.height:
        return None
    return valid.select(100 * (ORDERS - VIEWS * prediction).abs().sum() / VIEWS.sum()).item()


def pp(value):
    return "—" if value is None else f"{value:.3f}"


def observed(frame):
    views = frame["VIEWER_CNT"].cast(pl.Int64).sum()
    return f"{100 * frame['ORDER_COUNT'].sum() / views:.3f}%" if views else "—"


def coverage(n, total):
    return f"{n:,} ({n / total:.1%})" if total else "—"


def history_html(valid, table):
    options = [("직전 1회", "sku_last_cvr"), ("최근 최대 3회", "sku_last3_cvr"),
               ("이전 모든 회차", "sku_cum_cvr"), ("월초 직전 28일", "sku_28d_cvr"),
               ("월초 직전 90일", "sku_90d_cvr")]
    fallback = pl.coalesce("fallback_cvr", "cat_channel_cvr", "global_cvr")
    rows, scores = [], []
    fallback_score = error_pp(valid, fallback)
    rows.append(["상품 이력 없이 유사 방송만 사용", "—", f"{valid.height:,}", pp(fallback_score)])
    for label, name in options:
        covered = valid[name].count()
        score = error_pp(valid, pl.coalesce(pl.col(name), fallback))
        rows.append([label, coverage(covered, valid.height), f"{valid.height - covered:,}", pp(score)])
        if score is not None:
            scores.append((score, label))
    comparisons = table(["쓸 과거 실적", "이력이 있는 방송 (비중)", "대체 기준을 쓴 방송", "전체 오차 (%p)"],
                        rows, "상품 이력의 길이별 전환율 예측 오차")
    cold = valid.filter(pl.col("sku_history") == 0)
    cold_rows, cold_scores = [], []
    backoffs = [("품목·가격대·채널·슬롯", "fine_fallback_cvr"),
                ("품목·채널·슬롯", "fallback_cvr"), ("품목·채널", "cat_channel_cvr"),
                ("같은 협력사·품목의 다른 상품", "supplier_cvr")]
    for label, name in backoffs:
        score = error_pp(cold, pl.coalesce(pl.col(name), pl.col("global_cvr")))
        cold_rows.append([label, coverage(cold[name].count(), cold.height), pp(score)])
        if score is not None:
            cold_scores.append((score, label))
    backup_table = table(["대신 볼 집단", "집단 실적이 있는 방송 (비중)", "전체 오차 (%p)"],
                         cold_rows, "상품 이력이 없는 회차에서 대체 집단 비교")
    best = min(scores)[1] if scores else "산출 불가"
    if scores and fallback_score is not None and fallback_score < min(scores)[0]:
        reading = f"유사 방송 평균만 쓴 첫 행의 오차({pp(fallback_score)}%p)가 다섯 방식 모두보다 작았습니다."
    else:
        reading = "첫 행은 상품 이력을 쓰는 방법과 비교할 기준입니다."
    best_cold = min(cold_scores)[1] if cold_scores else "산출 불가"
    return f"""<section id="history"><h2>같은 상품의 과거 실적은 얼마나 돌아봐야 할까?</h2>
<p>여기서부터 가격과 추가 정보 비교까지는 방법을 고르는 기간(2024년 11월~2026년 7월) {valid.height:,}회를 봅니다.
같은 상품이 같은 채널에서 팔렸던 방송을 모아 주문 합계를 시청 노출 합계로 나눴습니다.
직전 한 번만 볼 때, 최근 여러 번을 볼 때, 최근 며칠만 볼 때의 전환율로 다음 달 방송을 각각 예측했습니다.</p>
{comparisons}
<p>상품 이력을 사용한 다섯 방식 가운데 오차가 가장 작은 기준은 <strong>{best}</strong>였습니다.
{reading}
각 월 1일을 기준으로 그 전날까지 끝난 40·60분 방송만 사용했습니다. 최근 최대 3회는 한두 회만 있으면 있는 만큼 사용합니다.
상품 이력이 없으면 모든 방법에 같은 순서로 품목·채널·슬롯 평균, 품목·채널 평균, 전체 평균을 적용했습니다.</p>
<h3>해당 상품·채널의 이력이 없으면 어디를 참고할까?</h3>
<p>검증 방송 {valid.height:,}회 중 {cold.height:,}회는 전월 말까지 같은 상품·채널의 관측 이력이 없었습니다.
이 회차들만 골라 비슷한 방송 집단의 과거 전환율로 예측했습니다.</p>
{backup_table}
<p>이력 없는 방송에서는 <strong>{best_cold}</strong>의 오차가 가장 작았습니다. 각 집단의 이력까지 없으면 전체 과거 전환율을 사용했습니다.
협력사 기준은 현재 상품을 두 채널 모두에서 빼고 계산했습니다. 오차는 네 방법 모두 같은 회차에서 실제 노출 수로 가중한 평균 절대오차입니다.</p></section>"""


def price_html(valid, table):
    ref = pl.col("relative_price")
    relative_bands = (pl.when(ref.is_null()).then(pl.lit("과거 중간값 없음"))
                      .when(ref < .8).then(pl.lit("0.8배 미만")).when(ref < 1.2).then(pl.lit("0.8~1.2배 미만"))
                      .otherwise(pl.lit("1.2배 이상")))
    sections = []
    low_price_rate = observed(valid.filter(ref < .8))
    high_price_rate = observed(valid.filter(ref >= 1.2))
    for column, label in [("price_band", "절대 가격"), ("relative_band", "품목 안 상대가격")]:
        groups = (valid.with_columns(relative_bands.alias("relative_band")).group_by(column)
                  .agg(pl.len().alias("n"), pl.col("GOODS_CODE").n_unique().alias("products"),
                       pl.col("BASE_PRICE").median().alias("median"), ORDERS.sum().alias("orders"),
                       VIEWS.sum().alias("views")).sort("median"))
        rows = [[str(r[column]), f"{r['n']:,}", f"{r['products']:,}", f"{r['median']:,.0f}",
                 f"{100 * r['orders'] / r['views']:.3f}%"] for r in groups.iter_rows(named=True)]
        sections.append(table([label, "방송 수", "상품 수", "기준가 중앙값 (원)", "전환율"],
                              rows, f"{label} 기준으로 묶은 방송 전환율"))
    return f"""<section id="price"><h2>가격을 원 단위로 볼까, 품목 안에서 비교할까?</h2>
<p>가전과 식품의 10만 원은 다른 가격대일 수 있습니다. 먼저 모든 품목을 동일한 가격 구간으로 묶었습니다.
다음으로 각 상품의 기준가가 품목 중간값의 몇 배인지 구해 같은 방송을 다시 묶었습니다.</p>
{sections[0]}{sections[1]}
<p>품목 중간값의 0.8배 미만인 방송의 전환율은 <strong>{low_price_rate}</strong>, 1.2배 이상인 방송은 <strong>{high_price_rate}</strong>였습니다.
품목 중간값은 전월 말까지 방송에 등장한 상품을 한 상품당 한 번씩 세어 구했습니다. 0.8배와 1.2배는 표를 읽기 위한 구간입니다.
표에는 채널과 상품 구성이 함께 반영됩니다. 가격 표현의 선택은 뒤에서 같은 다음 달 방송에 대한 오차로 확인합니다.</p></section>"""


def signals_html(frame, valid, table):
    seeds = frame.filter(pl.col("month") < "2024-11")
    rows = []
    for label, key, unit in [
        ("온라인 방문 변화 · EC", "ec_interest", "배"),
        ("온라인 방문 변화 · ETV", "etv_interest", "배"),
        ("같은 상품·채널의 이전 앱 주문 비중", "app_share", "%"),
        ("최근 7일 비슷한 다른 상품의 방송 횟수", "recent_category_airings_7d", "회"),
        ("최근 28일 비슷한 다른 상품의 방송 횟수", "recent_category_airings_28d", "회"),
    ]:
        median = seeds[key].median()
        if median is None:
            continue
        cut = median * (100 if unit == "%" else 1)
        low = valid.filter(pl.col(key) < median)
        high = valid.filter(pl.col(key) >= median)
        rows.append([label, f"{cut:.2f}{unit}", f"{low.height:,} / {observed(low)}",
                     f"{high.height:,} / {observed(high)}", f"{valid[key].null_count():,}"])
    signals = table(["어떤 정보로 나눴나", "나눈 기준", "기준 미만 방송 수 / 전환율",
                     "기준 이상 방송 수 / 전환율", "이력 없음"], rows, "방송 전 수요 신호별 주문 전환율")
    same = valid.filter(pl.col("peer_category"))
    different = valid.filter(~pl.col("peer_category"))
    return f"""<section id="signals"><h2>상품 이력 외에 어떤 정보를 함께 볼까?</h2>
<p>온라인에서 해당 품목을 찾는 방문이 늘었는지, 과거 방송 주문 중 앱 주문이 얼마나 많았는지,
같은 채널에서 비슷한 상품이 많이 편성됐는지를 확인했습니다.
첫 12개월에서 정한 각 지표의 중앙값으로 검증 기간의 방송을 두 그룹으로 나눴습니다.</p>{signals}
<p>온라인 변화는 해당 품목의 월초 직전 7일 방문 수의 일평균을 그 앞 28일 일평균으로 나눈 값입니다.
앱 주문 비중은 같은 상품·채널의 과거 앱 주문 합계를 전체 주문 합계로 나눈 값입니다.
유사 방송 수는 같은 채널·품목·가격대에서 현재 상품을 제외하고 센 값입니다.</p>
<h3>같은 시간에 다른 자사 채널도 같은 품목을 팔았을까?</h3>
<p>같은 시각에 LIVE와 ONETV가 같은 품목을 편성한 방송은 <strong>{same.height:,}회, 전환율 {observed(same)}</strong>였습니다.
서로 다른 품목을 편성한 방송은 {different.height:,}회, 전환율 {observed(different)}였습니다. 두 채널의 회차를 각각 1회로 셌습니다.
이 비교를 실제 예측에 쓰려면 판단 시점에 양쪽 편성표가 모두 확정돼 있어야 합니다.
위 그룹들의 주문 차이에는 방송 시간과 상품 구성도 반영됩니다.</p></section>"""


def render_features(frame, table):
    valid = frame.filter((pl.col("month") >= "2024-11") & (pl.col("month") <= "2026-07"))
    return history_html(valid, table) + price_html(valid, table) + signals_html(frame, valid, table)
