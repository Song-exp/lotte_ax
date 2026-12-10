"""Describe broadcast starts and weekdays using the pre-holdout stage 1 population."""

from html import escape
from math import ceil

import polars as pl


DAY_NAMES = {1: "월", 2: "화", 3: "수", 4: "목", 5: "금", 6: "토", 7: "일"}


def _aggregate(frame, keys):
    return frame.group_by(keys).agg(
        pl.len().alias("airings"),
        pl.col("GOODS_CODE").n_unique().alias("products"),
        pl.col("ORDER_COUNT").sum().alias("orders"),
        pl.col("VIEWER_CNT").sum().alias("views"),
        pl.col("registered_benefit").ne("none").sum().alias("offers"),
    ).with_columns((100.0 * pl.col("orders") / pl.col("views")).alias("rate")).sort(keys)


def _standardize(frame, arm, keys, levels):
    """Apply an identical exposure mix to each arm, using cells observed in every arm."""
    cells = _aggregate(frame, [*keys, arm]).with_columns(
        pl.col(arm).n_unique().over(keys).alias("level_count"),
        pl.col("views").sum().over(keys).alias("pooled_views"),
    ).filter(pl.col("level_count") == levels)
    if cells.is_empty():
        return {}, 0, 0
    weighted = cells.group_by(arm).agg(
        ((pl.col("rate") * pl.col("pooled_views")).sum() / pl.col("pooled_views").sum()).alias("rate")
    )
    return dict(weighted.iter_rows()), cells.select(keys).unique().height, int(cells["airings"].sum())


def _rate_table(frame, group, labels, table, title):
    headers = ["구분", "방송(회)", "상품(종)", "주문(건)", "시청 노출(회)", "전환율", "등록 행사 방송 비중"]
    rows = []
    for row in _aggregate(frame, [group]).iter_rows(named=True):
        rows.append([labels.get(row[group], row[group]), f"{row['airings']:,}", f"{row['products']:,}",
                     f"{row['orders']:,}", f"{row['views']:,}", f"{row['rate']:.3f}%",
                     f"{100 * row['offers'] / row['airings']:.1f}%"])
    return table(headers, rows, title)


def _gap_figure(months, gaps):
    """Draw signed monthly differences on a shared, symmetric percentage-point axis."""
    width, height = 700, 180
    left, right, top, bottom = 62, 12, 24, 34
    scale = max(0.1, ceil(max(abs(value) for value in gaps) * 10) / 10)
    plot_h = height - top - bottom
    baseline = top + plot_h / 2
    step = (width - left - right) / len(months)
    elements = []
    for value in (scale, 0, -scale):
        y = baseline - value / scale * plot_h / 2
        color = "#576970" if value == 0 else "#dbe2df"
        elements.append(f'<line x1="{left}" x2="{width-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}"/>')
        elements.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{value:+.1f}</text>')
    label_indexes = {0, len(months) - 1, *(i for i, month in enumerate(months) if month.endswith("-07"))}
    for i, (month, gap) in enumerate(zip(months, gaps)):
        x = left + step * (i + 0.5)
        bar_h = abs(gap) / scale * plot_h / 2
        y = baseline - bar_h if gap >= 0 else baseline
        label = f'{month} {gap:+.3f}%p'
        color = "#167370" if gap >= 0 else "#ad633d"
        elements.append(f'<rect x="{x-step*.35:.2f}" y="{y:.2f}" width="{step*.7:.2f}" '
                        f'height="{bar_h:.2f}" fill="{color}"><title>{label}</title></rect>')
        if i in label_indexes and not (0 < len(months) - 1 - i < 3):
            anchor = "start" if i == 0 else ("end" if i == len(months) - 1 else "middle")
            elements.append(f'<text x="{x:.1f}" y="{height-7}" text-anchor="{anchor}">{month}</text>')
    return (f'<figure><figcaption><strong>월별 전환율 차이</strong> · 10:40에서 10:00을 뺀 값(%p)</figcaption>'
            f'<svg viewBox="0 0 {width} {height}" width="100%" style="display:block;max-width:700px" '
            'role="img" aria-label="0 위로 솟은 달은 10:40의 전환율이 높습니다. 월별 수치가 아래 상세 표에 있습니다." '
            'font-family="sans-serif" font-size="13" fill="#35464b">'
            f'{"".join(elements)}</svg></figure>')


def _slot_section(frame, table):
    short = frame.filter(pl.col("EXPT_RUN_MTIME") == 40)
    pair = short.filter(pl.col("slot").is_in(["10:00", "10:40"]))
    raw = dict(_aggregate(pair, ["slot"]).select("slot", "rate").iter_rows())
    if len(raw) != 2:
        raise ValueError("No paired 10:00/10:40 slot observations")
    merged = 100 * pair["ORDER_COUNT"].sum() / pair["VIEWER_CNT"].sum()
    long_slots = frame.filter(pl.col("EXPT_RUN_MTIME") == 60)["slot"].unique().to_list()
    short_slots = sorted(short["slot"].unique().to_list())
    if any(not s.endswith(":00") for s in long_slots) or short_slots != ["10:00", "10:40", "11:20"]:
        raise ValueError("Scheduled start times changed; review the slot definitions in this report")

    rows = [["전체 10시대 방송", "—", f"{pair.height:,}", f"{raw['10:00']:.3f}%", f"{raw['10:40']:.3f}%",
             f"{raw['10:40'] - raw['10:00']:+.3f}%p"]]
    comparisons = [
        ("같은 채널·품목·가격대·등록 행사", ["CHANNEL", "CATEGORY_NM", "price_band", "registered_benefit"]),
        ("같은 상품·채널", ["GOODS_CODE", "CHANNEL"]),
    ]
    for label, keys in comparisons:
        rates, cell_count, airings = _standardize(pair, "slot", keys, 2)
        if rates:
            rows.append([label, f"{cell_count:,}", f"{airings:,}", f"{rates['10:00']:.3f}%",
                         f"{rates['10:40']:.3f}%", f"{rates['10:40'] - rates['10:00']:+.3f}%p"])
        else:
            rows.append([label, "0", "0", "—", "—", "—"])

    by_month = (_aggregate(pair, ["month", "slot"]).pivot(on="slot", index="month", values="rate")
                .select("month", "10:00", "10:40").sort("month"))
    if by_month.select(pl.any_horizontal(pl.col("10:00", "10:40").is_null()).any()).item():
        raise ValueError("Monthly slot comparison requires both starts in each reported month")
    months = by_month["month"].to_list()
    gaps = (by_month["10:40"] - by_month["10:00"]).to_list()
    monthly_rows = [[m, f"{early:.3f}%", f"{late:.3f}%", f"{late - early:+.3f}%p"]
                    for m, early, late in by_month.iter_rows()]
    n_later = sum(d > 0 for d in gaps)
    n_earlier = sum(d < 0 for d in gaps)
    monthly_table = table(["월", "10:00", "10:40", "차이(10:40 − 10:00)"], monthly_rows, "월별 두 시각 전환율")
    adjusted = table(["비교 범위", "양쪽에 있는 조합", "방송(회)", "10:00", "10:40", "차이(10:40 − 10:00)"],
                     rows, "방송 구성을 맞춘 시각별 전환율")
    return f'''<section id="slots"><h2>시작 시각을 한 시간으로 묶을까요?</h2>
<p>같은 시각대에 시작한 방송의 총주문을 총 시청 노출로 나눴습니다. 40분 방송은 {", ".join(short_slots)}에 시작했고,
60분 방송은 {len(long_slots)}개 시각 모두 정시에 시작했습니다. 30분 단위로 묶어도 실제 시작 시각별 그룹과 같습니다.
한 시간 단위로 바꿀 때 합쳐지는 방송은 10:00과 10:40에 시작한 {pair.height:,}회입니다.</p>
{_rate_table(short, "slot", {}, table, "40분 방송의 시작 시각별 실적")}
<p>두 시각을 합친 전환율은 <strong>{merged:.3f}%</strong>입니다. 나눠 보면 10:00은 {raw["10:00"]:.3f}%,
10:40은 {raw["10:40"]:.3f}%입니다. 10:40이 높았던 달은 {len(months)}개월 중 {n_later}개월, 10:00이 높았던 달은 {n_earlier}개월입니다.</p>
{_gap_figure(months, gaps)}
<details><summary>월별 전환율과 차이를 숫자로 보기</summary>{monthly_table}</details>
<h3>비슷한 방송을 비교해도 차이가 남을까요?</h3>
<p>두 시각 모두에 편성된 조합만 추렸습니다. 각 조합 안에서 시각별 전환율을 구하고, 두 시각에 똑같은 가중치(그 조합의 합산 시청 노출)를 주었습니다.</p>
{adjusted}
<details><summary>40분·60분 방송의 모든 시작 시각 보기</summary>
{_rate_table(frame, "slot", {}, table, "전체 시작 시각별 방송과 등록 행사")}</details>
<p>다음 달 같은 방송을 두 방식으로 예측한 오차는 <a href="#validation">마지막 예측 비교</a>에서 확인할 수 있습니다.</p></section>'''


def _weekday_section(frame, table):
    levels = _aggregate(frame, ["weekday"])
    keys = ["CHANNEL", "CATEGORY_NM", "slot"]
    balanced, cells, airings = _standardize(frame, "weekday", keys, 7)
    if not balanced:
        raise ValueError("Cannot compare weekdays within a common set of schedule groups")
    rows = []
    for row in levels.iter_rows(named=True):
        day = row["weekday"]
        rows.append([DAY_NAMES[day], f"{row['airings']:,}", f"{row['orders']:,}", f"{row['views']:,}",
                     f"{row['rate']:.3f}%", f"{100 * row['offers'] / row['airings']:.1f}%", f"{balanced[day]:.3f}%"])
    highest_raw = DAY_NAMES[levels.sort("rate", descending=True)["weekday"][0]]
    highest = max(balanced, key=balanced.get)
    lowest = min(balanced, key=balanced.get)
    weekday_table = table(["요일", "방송(회)", "주문(건)", "시청 노출(회)", "전체 전환율", "등록 행사 방송 비중",
                           "채널·품목·시각 구성을 맞춘 전환율"], rows, "요일별 전체 실적과 조건을 맞춘 전환율")
    return f'''<section id="weekday"><h2>평일·주말과 일곱 요일을 비교하면 어떨까요?</h2>
<p>먼저 평일·주말의 전환율을 구한 뒤 월요일부터 일요일까지 나눠 봤습니다.
등록 행사 비중은 해당 요일 방송 중 쿠폰·적립·사은품 중 하나를 등록한 방송의 비율입니다.</p>
{_rate_table(frame, "weekend", {False: "평일", True: "주말"}, table, "평일·주말의 전환율과 행사 비중")}
<p>각 요일에 판매한 상품과 시간대가 달라질 수 있어, 같은 채널·품목군·시작 시각에 일곱 요일이 모두 있는
{cells:,}개 조합({airings:,}회, 분석 방송의 {100 * airings / frame.height:.1f}%)을 다시 비교했습니다.
오른쪽 열은 이 조합들의 시청 노출 구성을 모든 요일에 동일하게 적용한 값입니다.</p>
{weekday_table}
<p>전체 전환율은 {highest_raw}요일이 가장 높았습니다. 구성을 맞춘 뒤에는 {DAY_NAMES[highest]}요일이 {balanced[highest]:.3f}%로 가장 높고,
{DAY_NAMES[lowest]}요일이 {balanced[lowest]:.3f}%로 가장 낮았습니다. 차이는 {balanced[highest] - balanced[lowest]:.3f}%p입니다.
이 비교에는 같은 품목군 안의 상품과 행사 차이가 남습니다. 요일을 나누면 다음 달 오차도 줄어드는지는
<a href="#validation">예측 비교 결과</a>에서 볼 수 있습니다.</p></section>'''


def render_slots(frame, table):
    return _slot_section(frame, table) + _weekday_section(frame, table)
