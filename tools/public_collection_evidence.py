"""Render the source-backed performance tables in the public collection report."""

import json
from html import escape
from pathlib import Path
from urllib.parse import urlsplit


EPISODE_METRICS = (
    ("주문액", "reported_order_amount_krw", "원", "reported_amount_qualifier"),
    ("발표 매출", "reported_sales_krw", "원", "reported_sales_qualifier"),
    ("주문 건수", "reported_order_count", "건", "reported_count_qualifier"),
    ("판매 수량", "reported_units", None, "reported_units_qualifier"),
    ("목표 달성률", "reported_target_achievement_pct", "%", None),
)
PERIOD_LABELS = {
    "first_30_minutes": "방송 시작 후 30분",
    "first_40_minutes": "방송 시작 후 40분",
    "first_60_minutes": "방송 시작 후 1시간",
    "single_episode": "방송 1회",
    "single_product_episode": "단일 상품 방송 1회",
}
SOURCE_LABELS = {
    "company_press_release": "방송사 보도자료",
    "reported_company_statement": "방송사 발표 인용",
    "reported_supplier_statement": "공급사 발표 인용",
    "supplier_press_release": "공급사 보도자료",
    "independent_analytics_estimate": "라방바 데이터랩",
    "official_press_release": "회사 보도자료",
    "regulatory_filing": "정기 공시",
    "investor_relations": "IR 자료",
    "issuer_earnings_release": "회사 실적 발표",
}
CAMPAIGN_UNITS = {"KRW": "원", "people": "명", "views": "회", "transactions": "건"}


def _load(root, name):
    with (root / f"{name}.jsonl").open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _link(url, label):
    if urlsplit(url).scheme not in {"https", "http"}:
        return escape(label)
    return f'<a class="source" href="{escape(url, quote=True)}">{escape(label)}</a>'


def _sources(row):
    source = _link(row["source_url"], SOURCE_LABELS[row["source_type"]])
    if row.get("date_source_url"):
        source += "<br>" + _link(row["date_source_url"], "방송일 근거")
    return source


def _value(amount, unit, qualifier=None):
    value = f"{amount:,}{unit}"
    if qualifier in {"approximate", "approx"}:
        value = f"약 {value}"
    elif qualifier in {"lower_bound_inclusive", "at_least"}:
        value += " 이상"
    elif qualifier in {"lower_bound_exclusive", "greater_than"}:
        value += " 초과"
    return f'<span class="num">{escape(value)}</span>'


def _details(title, description, headers, rows):
    headings = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (
        f"<details><summary>{escape(title)} · {len(rows):,}건</summary>"
        f'<p class="note">{escape(description)}</p><div class="table-wrap">'
        f"<table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div></details>"
    )


def _episode_metrics(row):
    values = []
    for label, field, unit, qualifier in EPISODE_METRICS:
        if row.get(field) is not None:
            number = _value(row[field], unit or row["reported_unit"], row.get(qualifier))
            values.append(f"{label} {number}")
    if row.get("reported_order_amount_band_krw"):
        values.append("주문액 " + escape(row["reported_order_amount_band_krw"]) + " (발표 범위)")
    return "<br>".join(values)


def _episode_row(row, metrics):
    title = escape(row["title"])
    if row.get("product_name"):
        title += "<br>" + escape(row["product_name"])
    window = PERIOD_LABELS.get(row.get("metric_period"), "해당 방송")
    description = escape(window) + "<br>" + escape(row["notes"])
    return (escape(row["date"]), escape(row["company"]), title, metrics, description, _sources(row))


def _campaign_row(row):
    period = row["period_start"] or "시작·종료일 미공개"
    if row.get("period_end") and row["period_end"] != row["period_start"]:
        period += " ~ " + row["period_end"]
    value = _value(row["value"], CAMPAIGN_UNITS[row["unit"]], row["qualifier"])
    return (
        escape(row["company"]), escape(row["scope"]), escape(period), escape(row["metric"]),
        value, escape(row["date"]), _sources(row),
    )


def _financial_row(row):
    period = f'{row["period_start"]} ~ {row["period_end"]}'
    unit = {"KRW": "원 (KRW)", "USD": "달러 (USD)"}[row["unit"]]
    return (
        escape(row["company"]), escape(period), escape(row["scope"]), escape(row["metric"]),
        _value(row["value"], unit), escape(row["notes"]), _sources(row),
    )


def render_evidence(root: Path) -> str:
    """Build the evidence section from the public collection JSONL directory."""
    episode_headers = ("방송일", "회사", "방송명·상품", "공개 실적", "집계 범위·발표 기준", "근거")
    episodes = sorted(_load(root, "home") + _load(root, "sales_episodes"),
                      key=lambda x: (x["date"], x["company"], x["title"]))
    reported = []
    estimated = []
    for row in episodes:
        if row.get("observation_kind") != "broadcast":
            continue
        metrics = _episode_metrics(row)
        if metrics:
            reported.append(_episode_row(row, metrics))
        if row.get("estimated_sales_krw") is not None:
            estimate = "추정 매출 " + _value(row["estimated_sales_krw"], "원")
            estimated.append(_episode_row(row, estimate))

    campaigns = [_campaign_row(row) for row in _load(root, "commerce_campaign_metrics")]
    financial = sorted(_load(root, "financial"),
                       key=lambda x: (x["company"], x["period_start"], x["period_end"], x["scope"], x["metric"]))
    return "".join((
        '<section id="evidence"><h2>공개 실적과 출처</h2>',
        '<p class="section-intro">방송사·공급사의 회차 발표, 쇼핑 행사의 집계 지표, '
        '외부 분석업체의 추정치, 기업의 기간 실적을 원문과 함께 확인할 수 있습니다.</p>',
        _details("방송사·공급사가 발표한 회차 실적",
                 "주문 건수와 판매 수량은 단위가 다릅니다. 회차 전체 실적에는 여러 상품이 포함될 수 있습니다. "
                 "금액과 수량은 발표 단위를 유지했고, 하한·근삿값·금액대에는 해당 표현을 붙였습니다.",
                 episode_headers, reported),
        _details("쇼핑 행사·판매 프로그램의 지표",
                 "같은 행사에서도 전체 판매액, 일평균, 개별 상품 거래 건수의 집계 범위가 다릅니다. "
                 "각 행의 기간과 대상을 기준으로 읽어야 중복 집계를 피할 수 있습니다.",
                 ("회사", "행사·집계 대상", "집계 기간", "지표", "발표값", "발표일", "근거"), campaigns),
        _details("외부 분석업체가 추정한 온라인 방송 매출",
                 "라방바 데이터랩이 추정한 각 방송의 매출입니다. 해당 방송의 확정 결제·정산액은 공개되지 않았습니다.",
                 episode_headers, estimated),
        _details("공시·IR·실적 발표의 기간별 금액",
                 "IR 74건, 정기 공시 60건, 회사 실적 발표 20건입니다. 원화 141건과 달러 13건을 원 통화로 표시했습니다. "
                 "연간·분기 또는 전체·채널 금액은 집계 범위가 겹칠 수 있습니다. 대상 기간이 끝난 뒤 발표된 과거 실적도 있어 "
                 "예측에 사용할 때는 해당 시점까지 발표된 자료인지 원문 발표일을 확인해야 합니다.",
                 ("회사", "집계 기간", "집계 범위", "지표", "금액·통화", "공시 기준", "근거"),
                 [_financial_row(row) for row in financial]),
        "</section>",
    ))
