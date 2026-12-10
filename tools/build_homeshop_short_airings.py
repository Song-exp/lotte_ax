"""Build the offline EDA for five-minute broadcasts with no registered promotion."""

import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from html import escape
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터/data"
OUTPUT = ROOT / "data/processed/homeshop/홈쇼핑_5분_미등록행사_EDA.html"
TEMPLATE = ROOT / "tools/eda_preview/homeshop_short_airings.html"
PROGRAM = "BD_PRGM_ID"
SKU = "GOODS_CODE"
DAY = 86_400_000
SHORT = 300_000
c = pl.col


def panel():
    broadcasts = pl.read_parquet(SOURCE / "broadcasts.parquet")
    lineup = pl.read_parquet(SOURCE / "broadcast_products.parquet", columns=[PROGRAM, SKU])
    goods = pl.read_parquet(SOURCE / "products.parquet", columns=[SKU, "GOODS_NAME", "CATEGORY_NM", "MGROUP"])
    performance = pl.read_parquet(SOURCE / "broadcast_results.parquet")
    schedule = (broadcasts.join(lineup, on=PROGRAM, validate="1:1")
                .join(goods, on=SKU, validate="m:1"))
    if schedule.height != broadcasts.height or schedule.select("CHANNEL", "BD_START_DT").n_unique() != schedule.height:
        raise ValueError("편성-상품 연결 또는 채널 내 시작 시각 확인 필요")
    joined = schedule.join(performance, on=PROGRAM, how="left", validate="1:1")
    if joined["ORDER_COUNT"].count() != performance.height:
        raise ValueError("방송 전체 실적과 편성 연결 확인 필요")
    if joined.filter(c("ORDER_COUNT").is_not_null() & (c("VIEWER_CNT") <= 0)).height:
        raise ValueError("실적이 있는 회차의 시청 노출 확인 필요")
    return (joined.sort("CHANNEL", "BD_START_DT").with_columns(
        start=c("BD_START_DT").cast(pl.Int64), end=c("BD_END_DT").cast(pl.Int64),
        hour=c("BD_START_DT").dt.hour(), duration=(c("BD_END_DT") - c("BD_START_DT")).dt.total_milliseconds(),
        prev_sku=c(SKU).shift().over("CHANNEL"), prev_end=c("BD_END_DT").shift().over("CHANNEL"),
        prior_max_end=c("BD_END_DT").cum_max().shift().over("CHANNEL"),
        net_orders=c("ORDER_COUNT") - c("CANCELLED_COUNT") - c("RETURNED_COUNT"),
    ))


def add_history(short, long):
    """Use only completed long broadcasts for prior history, even on a different channel."""
    starts, ends, same_channel, no_code = (defaultdict(list) for _ in range(4))
    for sku, channel, start, end, promo in long.select(SKU, "CHANNEL", "start", "end", "ELIGIBLE_PROMO_CODE").iter_rows():
        starts[sku].append(start)
        ends[sku].append(end)
        same_channel[sku, channel].append(end)
        if promo is None:
            no_code[sku, channel].append(end)
    for mapping in (starts, ends, same_channel, no_code):
        for times in mapping.values():
            times.sort()
    history = []
    for sku, channel, start, end in short.select(SKU, "CHANNEL", "start", "end").iter_rows():
        all_ends = ends[sku]
        n_prior = bisect_right(all_ends, start)
        channel_ends = same_channel[sku, channel]
        control_ends = no_code[sku, channel]
        n_channel = bisect_right(channel_ends, start)
        n_control = bisect_right(control_ends, start)
        interval_matches = bisect_left(starts[sku], end) - n_prior
        history.append({
            "long_any": len(all_ends),
            "long_channel": len(channel_ends),
            "prior_long": n_prior,
            "prior_same_channel": n_channel,
            "prior_unregistered_same": n_control,
            "within_7d": bool(n_prior and all_ends[n_prior - 1] >= start - 7 * DAY),
            "within_30d": bool(n_prior and all_ends[n_prior - 1] >= start - 30 * DAY),
            "control_within_30d": bool(n_control and control_ends[n_control - 1] >= start - 30 * DAY),
            "last_gap_days": (start - all_ends[n_prior-1]) / DAY if n_prior else None,
            "overlap_long_same_sku": interval_matches > 0,
        })
    return short.hstack(pl.DataFrame(history)).with_columns(
        prev_same_sku=(c(SKU) == c("prev_sku")).fill_null(False),
        overlap_prev=(c("BD_START_DT") < c("prev_end")).fill_null(False),
        overlap_any_prior=(c("BD_START_DT") < c("prior_max_end")).fill_null(False),
        in_prime=c("MAIN_TMSL_YN") == "Y",
    )


def count_rate(numerator, denominator):
    if not denominator:
        return "—"
    percent = 100 * numerator / denominator
    return f"{percent:.2f}%" if 0 < abs(percent) < .1 else f"{percent:.1f}%"


def table(headers, rows, label):
    heading = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in rest)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{cells}</tr>')
    return (f'<div class="table-wrap" tabindex="0" role="region" aria-label="{escape(label)}">'
            f'<table><thead><tr>{heading}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def bars(label, rows, formatter, scale=None):
    rows = list(rows)
    top = scale or max(1e-9, *(v for _, v in rows))
    body = "".join(f'<div class="bar-row"><span>{escape(name)}</span>'
                   f'<div class="track" aria-hidden="true"><i style="width:{100 * v / top:.4f}%"></i></div>'
                   f'<strong>{escape(formatter(v))}</strong></div>' for name, v in rows)
    return f'<figure><figcaption>{escape(label)}</figcaption>{body}</figure>'


def profile(frame):
    p = frame.filter(c("ORDER_COUNT").is_not_null())
    measures = p.select(c("ORDER_COUNT", "net_orders", "NET_SALE_AMT", "FEE_PSAL_AMT",
                          "CONTB_PRFT_AMT", "VIEWER_CNT", "duration").sum()).row(0, named=True)
    return {
        **measures, "n": p.height,
        "med": p["ORDER_COUNT"].median(),
        "no_net": p.filter(c("net_orders") == 0).height,
        "loss": p.filter(c("CONTB_PRFT_AMT") < 0).height,
        "card": p.filter(c("CARD_RQT_DC_AMT") > 0).height,
    }


def perf_row(label, p):
    n, order, net = p["n"], p["ORDER_COUNT"], p["NET_SALE_AMT"]
    won = lambda value: f"{value / 1e8:,.2f}"
    return (label, f"{n:,}", f"{order:,}", f"{p['net_orders']:,}", f"{order/n:.2f}" if n else "—",
            f"{p['med']:g}" if n else "—", f"{order/(p['duration']/60_000):.2f}" if n else "—",
            count_rate(order, p["VIEWER_CNT"]), won(net), won(p["CONTB_PRFT_AMT"]),
            count_rate(p["CONTB_PRFT_AMT"], net), count_rate(p["CONTB_PRFT_AMT"], p["FEE_PSAL_AMT"]),
            count_rate(p["no_net"], n))


def coverage(short, predicate):
    matched = short.filter(predicate)
    return matched.height, matched[SKU].n_unique()


def card_audit(short):
    observed = short.filter(c("ORDER_COUNT").is_not_null())
    sample = (pl.read_parquet(SOURCE / "orders/*.parquet",
                              columns=["ORD_NO", PROGRAM, "ELIGIBLE_PROMO_CODE"])
              .join(observed.select(PROGRAM, "CARD_RQT_DC_AMT"), on=PROGRAM, validate="m:1"))
    payments = pl.read_parquet(SOURCE / "order_payments/*.parquet", columns=[
        "ORD_NO", "CARD_DC_AMT", "TCOM_BRDN_AMT", "CLCO_BRDN_AMT", "SETL_DIV_CODE", "SETL_STAT_CODE"
    ])
    joined = sample.join(payments, on="ORD_NO", how="left", validate="1:1")
    if joined["SETL_STAT_CODE"].null_count():
        raise ValueError("결제가 연결되지 않은 5분 방송 표본 주문")
    cards = joined.filter(c("CARD_DC_AMT") > 0)
    sampled = cards.group_by(PROGRAM).agg(c("CARD_DC_AMT").sum(), c("CARD_RQT_DC_AMT").first())
    uses = pl.read_parquet(SOURCE / "order_promotions/*.parquet", columns=["ORD_NO"])
    checks = [
        ("방송 전체 실적에 등록 행사 대상·사용 건수가 기록됨", observed,
         (c("PROMO_ELIGIBLE_COUNT") != 0) | (c("PROMO_USED_COUNT") != 0)),
        ("방송 전체 실적의 카드 할인액과 당사·협력사 분담 합계 불일치", observed,
         c("CARD_RQT_DC_AMT") != c("TCOM_BRDN_AMT") + c("CLCO_BRDN_AMT")),
        ("수수료매출에서 공헌비용을 뺀 값과 공헌이익 불일치", observed,
         c("CONTB_PRFT_AMT") != c("FEE_PSAL_AMT") - c("CONTB_TOT_COST_AMT")),
        ("연결된 표본 주문에 등록 행사 코드가 있음", joined, c("ELIGIBLE_PROMO_CODE").is_not_null()),
        ("카드 청구할인 표본의 결제 상태·수단 또는 할인 분담 불일치", cards,
         (c("SETL_STAT_CODE") != "OK") | (c("SETL_DIV_CODE") != "CD")
         | (c("CARD_DC_AMT") != c("TCOM_BRDN_AMT") + c("CLCO_BRDN_AMT"))),
        ("방송의 표본 카드 할인액 합계가 해당 방송 전수 카드 할인액을 초과", sampled,
         c("CARD_DC_AMT") > c("CARD_RQT_DC_AMT")),
    ]
    rows = [(label, f"{frame.height:,}", f"{frame.filter(fail.fill_null(True)).height:,}")
            for label, frame, fail in checks]
    promo_uses = joined.join(uses.unique(), on="ORD_NO", how="semi").height
    rows.append(("실제 등록 행사 사용이 연결된 표본 주문", f"{joined.height:,}", f"{promo_uses:,}"))
    summary = (f"전체 실적 {observed.height:,}회 중 카드 청구할인 {observed.filter(c('CARD_RQT_DC_AMT') > 0).height:,}회, "
               f"표본 주문 {joined.height:,}건 중 카드 청구할인 {cards.height:,}건({sampled.height:,}회차)을 확인했다.")
    return summary, table(["검사", "검사 대상 수", "해당 또는 불일치 수"], rows, "5분 방송 카드 청구할인 대조")


def build():
    data = panel()
    short_filter = (c("duration") == SHORT) & c("ELIGIBLE_PROMO_CODE").is_null()
    if data.filter(c("duration") <= 0).height:
        raise ValueError("0 이하 편성 길이 확인 필요")
    long = data.filter(c("duration") > SHORT)
    short = add_history(data.filter(short_filter), long)
    results = profile(short)
    audit_summary, audit_table = card_audit(short)
    total, skus = short.height, short[SKU].n_unique()
    channels = short["CHANNEL"].unique().sort().to_list()
    no_results = total - results["n"]
    missing = short.filter(c("ORDER_COUNT").is_null())
    if no_results and missing["BD_START_DT"].max() >= data.filter(c("ORDER_COUNT").is_not_null())["BD_START_DT"].min():
        raise ValueError("실적 미연결 회차가 관측 기간 안에 있습니다")

    hour = {(h, ch): n for h, ch, n in short.group_by("hour", "CHANNEL").len().iter_rows()}
    hour_rows = [(f"{h:02d}시", *(hour.get((h,ch),0) for ch in channels),
                  sum(hour.get((h,ch),0) for ch in channels)) for h in range(24)]
    occupied = [r for r in hour_rows if r[-1]]
    controls = long.filter(c("ELIGIBLE_PROMO_CODE").is_null())
    comparable_hours = controls.filter(c("hour").is_in(short["hour"].unique().to_list())).height
    channel_rows = []
    for ch in channels:
        sub = short.filter(c("CHANNEL") == ch)
        prime = sub.filter(c("in_prime")).height
        channel_rows.append((ch, f"{sub.height:,}", count_rate(sub.height,total),
                             f"{sub.filter(c('LIVE_YN') == 'Y').height:,}", f"{prime:,}", count_rate(prime,sub.height)))
    category_rows = []
    for (name,), subset in short.group_by("CATEGORY_NM", maintain_order=True):
        p = profile(subset)
        matched, matched_skus = coverage(subset,c("long_any") > 0)
        category_rows.append((name, subset.height, subset[SKU].n_unique(), matched, matched_skus,
                              p["n"], p["ORDER_COUNT"] / p["n"], p["CONTB_PRFT_AMT"], p["NET_SALE_AMT"]))
    category_rows.sort(key=lambda row: -row[1])

    rules = [
        ("직전 같은 채널 편성과 상품 동일", c("prev_same_sku")),
        ("직전 같은 채널 편성과 시간 중첩", c("overlap_prev")),
        ("이전 같은 채널 편성 중 시간 중첩", c("overlap_any_prior")),
        ("동일 상품 장편과 실제 시간 중첩 · 전 채널", c("overlap_long_same_sku")),
        ("전체 기간에 같은 상품 장편 있음", c("long_any") > 0),
        ("전체 기간에 같은 채널·같은 상품 장편 있음", c("long_channel") > 0),
        ("시작 전에 끝난 같은 상품 장편 있음", c("prior_long") > 0),
        ("시작 전에 끝난 같은 채널·같은 상품 장편 있음", c("prior_same_channel") > 0),
        ("시작 전에 끝난 같은 채널·같은 상품 장편 있음 · 장편도 행사 코드 NULL", c("prior_unregistered_same") > 0),
        ("시작 전 7일 안에 종료한 같은 상품 장편 있음", c("within_7d")),
        ("시작 전 30일 안에 종료한 같은 상품 장편 있음", c("within_30d")),
        ("시작 전 30일 안에 종료한 같은 채널·같은 상품 장편 있음 · 장편도 행사 코드 NULL", c("control_within_30d")),
    ]
    counts = [coverage(short,predicate) for _,predicate in rules]
    overlap_table = table(["조건", "해당 회차", "회차 비중", "해당 상품", "상품 비중"], (
        (label, f"{n:,}", count_rate(n,total), f"{k:,}", count_rate(k,skus))
        for (label,_), (n,k) in zip(rules,counts)
    ), "이전 방송 및 장편 중복")
    overlap_chart = bars("장편 연결 가능 회차 비중", ((label, counts[i][0]/total) for i,label in (
        (4,"전체 기간 · 전 채널"), (6,"이전 종료 · 전 채널"), (7,"이전 종료 · 같은 채널"),
        (8,"이전 종료 · 같은 채널 · 행사 코드 NULL"), (9,"이전 7일 · 전 채널"))), lambda x: f"{x:.1%}")

    comparison = [("5분 · 전체",results)]
    for ch in channels:
        comparison.append((f"5분 · {ch}",profile(short.filter(c("CHANNEL")==ch))))
    for minutes in sorted(long["duration"].unique().to_list()):
        for ch in channels:
            frame = controls.filter(c("duration")==minutes, c("CHANNEL")==ch)
            comparison.append((f"{minutes//60_000}분 · {ch}",profile(frame)))
    history_performance = [
        ("이전 동일 상품 장편 있음",profile(short.filter(c("prior_long")>0))),
        ("이전 동일 상품 장편 없음",profile(short.filter(c("prior_long")==0))),
    ]
    headers = ["편성 집단", "실적 회차", "총주문", "순주문", "회차당 총주문", "총주문 중앙값",
               "분당 총주문", "총주문 / 노출", "순주문액(억 원)", "공헌이익(억 원)",
               "공헌이익 / 순주문액", "공헌이익 / 수수료매출", "순주문 0회차 비중"]

    by_item = short.group_by(SKU, "GOODS_NAME", "CATEGORY_NM").agg(
        pl.len().alias("episodes"), c("long_any").first(), (c("prior_long")>0).sum().alias("prior"),
        (c("prior_same_channel")>0).sum().alias("prior_same"),
        c("ORDER_COUNT").count().alias("observed"), c("net_orders").sum().alias("net_orders"),
    ).sort(["episodes", SKU], descending=[True, False])
    items = by_item.select(SKU,"GOODS_NAME","CATEGORY_NM","episodes","long_any","prior","prior_same","observed","net_orders").rows()
    most = category_rows[0]
    gap = short["last_gap_days"].median()
    prime = short.filter(c("in_prime")).height
    starts_at = short["BD_START_DT"].dt.time()
    replay = short.filter(c("PRGM_TYPE_CODE") == "RP").height
    return {
        "SCOPE": f"{short['BD_START_DT'].min():%Y-%m-%d} ~ {short['BD_END_DT'].max():%Y-%m-%d} KST · 홈쇼핑 AX Challenge 합성 데이터",
        "CARDS": "".join(f'<div><span>{label}</span><strong>{value}</strong></div>' for label,value in [
            ("5분 편성",f"{total:,}회"), ("고유 상품",f"{skus:,}종"), ("실적 확인",f"{results['n']:,}회"),
            ("전체 기간 장편과 동일 상품",f"{counts[4][1]:,}종"),
            ("공헌이익 / 순주문액",count_rate(results['CONTB_PRFT_AMT'],results['NET_SALE_AMT'])),
        ]),
        "OVERVIEW": f"<li>5분 편성 시작 시각은 {starts_at.min():%H:%M}~{starts_at.max():%H:%M}다. 재방송은 {replay:,}회({count_rate(replay,total)}), 주요 시간대 편성은 {prime:,}회였다. 가장 많이 편성된 분류는 {escape(most[0])}({most[1]:,}회, {count_rate(most[1],total)})였다.</li>"
                    f"<li>{skus:,}종 중 {counts[4][1]:,}종({count_rate(counts[4][1],skus)})이 전체 기간 장편에 편성됐다. 5분 회차 시작 전에 종료한 동일 상품 장편을 요구하면 {counts[6][0]:,}회({count_rate(counts[6][0],total)})에 해당한다.</li>"
                    f"<li>실적이 있는 5분 편성의 회차당 총주문은 {results['ORDER_COUNT']/results['n']:.2f}건이고, 순주문이 0건인 편성은 {results['no_net']:,}회({count_rate(results['no_net'],results['n'])})다.</li>",
        "HOUR_CHART": bars("방송 시작 시각별 편성 수 · KST", ((r[0],r[-1]) for r in occupied), lambda x: f"{x:,}회"),
        "HOUR_TABLE": table(["시작 시",*channels,"합계"], ((h, *(f"{v:,}" for v in counts)) for h,*counts in occupied), "방송 시작 시각"),
        "CHANNEL_TABLE": table(["채널","편성","편성 비중","생방송","주요 시간대 Y","주요 시간대 비중"],channel_rows,"채널별 편성"),
        "HOUR_CONTEXT": f"행사 코드가 NULL인 장편 {controls.height:,}회 중 5분 방송과 같은 시작 시각대에 편성된 회차는 {comparable_hours:,}회였다.",
        "CATEGORY_CHART": bars("분류별 5분 편성 수", ((r[0],r[1]) for r in category_rows), lambda x:f"{x:,}회"),
        "CATEGORY_TABLE": table(["상품 분류","편성","편성 비중","상품","장편 중복 상품","장편 중복 상품 비중","장편 중복 회차 비중","실적 회차","회차당 총주문","공헌이익률"],(
            (name,f"{n:,}",count_rate(n,total),f"{k:,}",f"{matched_k:,}",count_rate(matched_k,k),
             count_rate(matched,n),f"{observed:,}",f"{mean:.2f}",count_rate(profit,sale))
            for name,n,k,matched,matched_k,observed,mean,profit,sale in category_rows
        ),"상품 분류별 편성 및 실적"),
        "OVERLAP_TABLE": overlap_table, "OVERLAP_CHART": overlap_chart,
        "LAST_GAP": f"{gap:.1f}일" if gap is not None else "—",
        "CONTROL_CONTEXT": f"같은 상품·같은 채널에서 행사 코드가 NULL인 장편이 과거에 끝난 경우는 {counts[8][0]:,}회({count_rate(counts[8][0],total)})였다. "
                           f"최근 30일 조건까지 적용한 경우는 {counts[11][0]:,}회({count_rate(counts[11][0],total)})였다.",
        "PERFORMANCE_CHART": bars("회차당 총주문 · 등록 행사 코드 NULL", ((label,p["ORDER_COUNT"]/p["n"]) for label,p in comparison if p["n"]), lambda x:f"{x:.2f}건"),
        "MARGIN_CHART": bars("공헌이익 / 순주문액 · 0~100% 눈금", ((label,p["CONTB_PRFT_AMT"]/p["NET_SALE_AMT"]) for label,p in comparison if p["NET_SALE_AMT"]), lambda x:f"{x:.1%}", scale=1),
        "PERFORMANCE_TABLE": table(headers, (perf_row(label,p) for label,p in comparison),"길이·채널별 실적"),
        "HISTORY_TABLE": table(headers, (perf_row(label,p) for label,p in history_performance),"이전 장편 편성 여부별 실적"),
        "PERFORMANCE_NOTE": f"실적 미연결 {no_results:,}회는 편성·중복 분석에 포함하고 실적 표의 분모에서 제외했다. "
                            f"5분 실적 회차 중 카드 청구할인액이 발생한 회차는 {results['card']:,}회({count_rate(results['card'],results['n'])}), "
                            f"공헌이익이 음수인 회차는 {results['loss']:,}회였다.",
        "CARD_AUDIT_SUMMARY": audit_summary, "CARD_AUDIT_TABLE": audit_table,
        "ITEMS": json.dumps(items, ensure_ascii=False, allow_nan=False).replace("<","\\u003c"),
    }


if __name__ == "__main__":
    sections = build()
    html = TEMPLATE.read_text(encoding="utf-8")
    for key,value in sections.items():
        html = html.replace("{{" + key + "}}",str(value))
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(html,encoding="utf-8")
    print(OUTPUT)
