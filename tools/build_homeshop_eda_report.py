"""Build the offline, aggregate-only final-round EDA report after stages 0–3."""

import argparse
import hashlib
import json
from collections import Counter
from html import escape
from pathlib import Path

import polars as pl

from homeshop_eda_benefit_checks import render_benefit_checks
from homeshop_eda_chart import render_trend
from homeshop_eda_design_html import render_design
from homeshop_eda_installments import render_installments
from homeshop_eda_outcomes_html import render_outcomes

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
TEMPLATE = ROOT / "tools/eda_preview/homeshop_report.html"
BENEFITS = {"none": "등록 행사 없음", "coupon": "즉시할인 쿠폰", "points": "구매 적립", "gift": "구매 사은품"}


def table(headers, rows, label, long=False):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in rest)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{cells}</tr>')
    style = ' class="long"' if long else ""
    return (f'<div class="tablewrap"><table{style} aria-label="{escape(label)}">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def source_section(s0, s1):
    states = Counter(row["status"] for row in s1["checks"])
    checks = table(["항목", "판정", "예외 수", "검사 분모"],
                   ((r["check"], r["status"], f'{r["exceptions"]:,}', f'{r["denominator"]:,}') for r in s1["checks"]),
                   "전체 무결성 검사")
    inventory = table(["테이블", "자료 범위", "파일", "행", "열"],
                      ((name, v["coverage"], len(v["files"]), f'{v["rows"]:,}', v["columns"])
                       for name, v in s0["tables"].items()), "원천 파일 명세")
    return f"""<section id="inventory"><h2>0단계 · 원천 데이터와 관측 범위</h2>
<p data-anno-anchor="input" data-anno-child="2">2023년 11월 1일부터 2026년 10월 31일까지의 합성 주문을 담은 테이블 {len(s0['tables'])}개와 파일별 사전을 대조했다.
방송 실적은 LIVE·ONETV 전체 주문, 결제·사용 혜택·고객 특성은 4채널 약 10% 주문 표본, 협력사 정산은 전체 주문의 월 합계다.</p>
<details data-anno-anchor="input" data-anno-child="6"><summary>원천 테이블별 범위와 행 수</summary>{inventory}</details></section>
<section id="input"><h2>1단계 · 데이터 무결성 검증</h2>
<p data-anno-anchor="input" data-anno-child="4">기본키 결측·중복은 0건이었다. {len(s1['checks'])}개 검사 중 {states['통과']}개가 통과했다.
정상 예외는 ETV 주문 28건이 참조 방송 도중에 발생한 경우다. 이 주문은 온라인 매출에 귀속한다.
월 정산은 22,041개 그룹에서 배송·반품 수량과 금액, 수수료매출액이 상품별 상세 집계와 일치했다.</p>
<details data-anno-anchor="input" data-anno-child="8"><summary>무결성 검사 전체 보기</summary>{checks}</details></section>"""


def card_realization_eda(panel):
    flag = pl.col("realized_card_discount")
    counts = [
        pl.len().alias("episodes"), flag.sum().alias("positive"),
        (~flag).sum().alias("zero"), flag.null_count().alias("unknown"),
    ]
    groups = panel.group_by("registered_benefit").agg(*counts)
    by_benefit = {r["registered_benefit"]: r for r in groups.to_dicts()}
    total = panel.select(*counts).row(0, named=True)
    no_campaign = by_benefit["none"]
    levels = [(label, by_benefit[key]) for key, label in BENEFITS.items()]
    levels.append(("전체 방송", total))

    def coverage_table(levels, group_title, title):
        headers = [group_title, "전체 회차", "청구할인 발생", "실적 0원"]
        if total["unknown"]:
            headers.append("금액 미상")
        headers.append("발생 회차 비중")
        rows = []
        for label, row in levels:
            cells = [label, f'{row["episodes"]:,}', f'{row["positive"]:,}', f'{row["zero"]:,}']
            if total["unknown"]:
                cells.append(f'{row["unknown"]:,}')
            cells.append(f'{row["positive"] / row["episodes"]:.2%}')
            rows.append(cells)
        return table(headers, rows, title)

    cross = coverage_table(levels, "회차 등록 행사", "등록 행사 유형과 실제 카드 청구할인 교차 집계")
    durations = (panel.filter(pl.col("registered_benefit") == "none")
                 .group_by("duration_minutes").agg(*counts).sort("duration_minutes"))
    by_length = coverage_table([(f'{r["duration_minutes"]:g}분', r) for r in durations.to_dicts()],
                               "방송 길이", "등록 행사 없는 방송의 길이별 카드 청구할인")
    return f"""<div id="card-realization"><h3>등록 행사 유형 × 실제 카드 청구할인</h3>
<p>등록 행사 없는 <strong>{no_campaign['episodes']:,}회</strong> 중
<strong>{no_campaign['positive']:,}회({no_campaign['positive'] / no_campaign['episodes']:.2%})</strong>에서
카드 청구할인이 발생했다. 해당 회차는 <strong>‘등록 행사 없음 · 청구할인 발생’</strong>으로 표시한다.
쿠폰·적립·사은품 회차에도 같은 기준을 적용한다.</p>
{cross}
<p class="note">단위는 방송 회차다. 발생 비중은 해당 등록 유형 전체 회차 중 청구할인액이 양수인 회차의 비율이다.
회차에 주문 한 건이라도 실제 청구할인이 반영되면 발생으로 센다. 실적 0원인 회차의 사전 카드 제공 여부는 알 수 없다.</p>
<details><summary>등록 행사 없는 방송을 길이별로 보기</summary>{by_length}
<p class="note">주문이 많은 방송일수록 청구할인을 쓴 주문이 한 건 이상 관측될 기회도 많다. 길이별 비중만으로 방송 길이가 청구할인 사용에 미친 효과를 추정할 수는 없다.</p></details>
<p class="sources">등록 행사는 편성의 적격 행사 코드로 정한다. 별도 표시값 <code>realized_card_discount</code>는
방송 전체 실적의 <code>CARD_RQT_DC_AMT &gt; 0</code>이다. 무이자 할부 수수료는 별도 항목이다.</p></div>"""


def panel_section(panel, manifest, benefit_checks, installments):
    summary = manifest["totals"]
    if any(result["stage1"] != result["stage2"] for result in summary.values()):
        raise ValueError("Stage 2 reconciliation failed")
    b, s = summary["broadcast"]["stage2"], summary["sample"]["stage2"]
    raw = panel.group_by("registered_benefit").agg(
        pl.len().alias("episodes"), pl.col("ORDER_COUNT", "orders_net", "NET_SALE_AMT", "CONTB_PRFT_AMT").sum())
    by_type = {r["registered_benefit"]: r for r in raw.to_dicts()}
    rows = []
    for name, label in BENEFITS.items():
        row = by_type[name]
        rows.append((label, f'{row["episodes"]:,}', f'{row["ORDER_COUNT"]:,}', f'{row["orders_net"]:,}',
                     f'{row["NET_SALE_AMT"]/1e8:,.1f}', f'{row["CONTB_PRFT_AMT"]/1e8:,.1f}'))
    observed = table(["회차 등록 행사", "방송 수", "총주문", "순주문", "순주문액(억 원)", "공헌이익(억 원)"],
                     rows, "등록 행사별 방송 귀속 실적 합계")
    return f"""<section id="panel"><h2>2단계 · 방송 한 회를 한 행으로</h2>
<p>직접 귀속 실적이 있는 {b['rows']:,}회와 대표상품을 1대1로 연결했다. 주문 기간 전 참조 편성
{manifest['excluded_reference_schedules']}회는 실적 분모에서 제외했다. 별도의 주문 패널 {s['rows']:,}건에는 결제·사용 혜택과 환불 시각을 연결했다.</p>
{observed}<p class="note">행사별 관측 합계는 방송 횟수·길이·상품 구성을 함께 반영한다. 순주문 = 총주문 − 취소 − 반품.
청구할인의 실제 사용 여부는 행사 분류와 별개다. 총주문·수량·금액·취소·반품의 단계 간 합계 차이는 0이다.</p>
{card_realization_eda(panel)}
{benefit_checks}
{installments}
<h3 data-anno-anchor="panel" data-anno-child="7">월별 방송 주문</h3>{render_trend(panel)}
<details data-anno-anchor="panel" data-anno-child="10"><summary>변수의 시점과 비용 정의</summary><p>같은 상품·채널의 직전 편성 간격과 차수는 방송 시작 전에 알 수 있는 이력이다.
원천 시작 이전 회차는 알 수 없다. 실제 카드 할인액·회차 전체 시청 노출·초반 주문 속도는 사후 값이다. 판매 목표·예상수량의 결정 시점도 미확인이다.</p>
<p>순주문액은 즉시할인과 환불을 차감한 금액이다. 실현 공헌이익은 수수료매출액에서 당사 카드 부담·무이자 수수료·적립·사은품 비용을 뺀 제공자 지표다. 광고·제작·반품 물류비 및 미시행 이익은 별도 자료나 가정이 필요하다.</p></details></section>"""


def order_flow_section(flow):
    live = flow["live_airings"]
    rows = []
    for label, group in [("방송 직접 귀속 전체", flow["all"]), ("그중 생방송", live)]:
        valid = group["defined_fraction"]
        orders = group["orders"]
        share = f"{valid / orders:.1%}" if orders else "—"
        rows.append([label, f"{orders:,}", f'{group["two_complete_windows"]:,}',
                     f"{valid:,} ({share})", f'{group["zero_to_positive"]:,}'])
    counts = table(["범위", "표본 주문", "두 구간 관측", "변화율 계산 가능 (표본 대비)", "앞 구간 0건 → 직전 구간 1건 이상"],
                   rows, "해당 주문 직전 흐름을 계산할 수 있는 주문 건수")
    return f"""<section id="order-flow"><h2>내 주문 직전 5분, 주문이 몰리고 있었나?</h2>
<p>같은 방송에서 각 주문이 접수되기 직전까지의 누적 표본 주문 수를 계산했다. 직전 5분과 그 앞 5분의 주문 건수를
비교하면 주문이 빨라졌는지도 볼 수 있다. 예를 들어 2건에서 5건으로 늘면 분당 0.6건 증가, 상대 변화율은 +150%다.
현재 주문과 같은 초에 접수된 주문은 모두 제외했다.</p>
{counts}
<p>생방송 표본 주문 중 {live['zero_to_positive']:,}건은 앞선 5분에 주문이 잡히지 않다가 직전 5분에 주문이 들어왔다.
이런 상황까지 포착하려면 각 구간의 건수와 분당 속도 차이를 함께 봐야 한다. 방송 시작 후 10분 미만은 두 구간을 비교할 수 없다.
표의 단위는 주문이며 여러 주문에서 관측 구간이 겹칠 수 있다.</p>
<p class="note">생방송 여부는 편성의 LIVE_YN으로 확인했다. 전체 주문 중 약 10%만 접수 시각을 알 수 있고
회차별 쇼호스트 이름과 방송 멘트 시각은 제공되지 않는다. 이 흐름은 방송 중 수요 예측에 쓸 수 있다.
실제 멘트에 대한 주문 반응을 검토하려면 발화 시각과 그 직전부터 진행된 주문 추세가 필요하다.</p></section>"""


def competitor_section(panel):
    # Choose a price-comparable example using scheduling support only.
    peers = panel.filter((pl.col("CHANNEL") == "ONETV") & (pl.col("CATEGORY_NM") == "패션"))
    keys = ["GOODS_CODE", "BASE_PRICE", "start_hour", "duration_minutes", "LIVE_YN"]
    shared = (peers.group_by(keys).agg((pl.col("registered_benefit") == "gift").sum().alias("gift"),
                                     (pl.col("registered_benefit") == "none").sum().alias("reference"))
              .filter((pl.col("gift") > 0) & (pl.col("reference") > 0)))
    by_hour = shared.group_by("start_hour").agg(pl.col("GOODS_CODE").n_unique().alias("products"),
                                                pl.col("gift", "reference").sum()).sort(
        ["products", "gift", "start_hour"], descending=[True, True, False])
    time_table = table(["시작 시각대", "비교 가능 상품", "사은품 지정 회차", "등록 행사 없는 회차"],
                       ((f"{r['start_hour']:02d}시대", r["products"], r["gift"], r["reference"])
                        for r in by_hour.to_dicts()), "ONETV 패션의 시각대별 공통 편성")
    cell = (shared.filter(pl.col("BASE_PRICE").is_between(79900, 99900))
            .sort(["gift", "reference", *keys], descending=[True, True, *([False] * len(keys))]).row(0, named=True))
    episodes = peers.filter(pl.all_horizontal([pl.col(k) == cell[k] for k in keys])
                            & pl.col("registered_benefit").is_in(["gift", "none"]))
    first, last = episodes["BD_DATE"].min(), episodes["BD_DATE"].max()
    public_rows = [
        ["당사 · ONETV", f"익명 패션 상품 {cell['GOODS_CODE']}", f"{cell['BASE_PRICE']:,}원 (기준가)", "구성 미상",
         f"{first}~{last} 중 {cell['start_hour']:02d}시대, {cell['duration_minutes']:.0f}분 편성",
         f"사은품 지정 {cell['gift']}회 · 등록 행사 없음 {cell['reference']}회"],
        ["CJ온스타일", "셀렙샵에디션 26FW 드레이프 실루엣 니트 3종", "89,900원", "29,967원",
         "26FW 상품 목록, 정확한 방송일시 미확인", "무료배송·무료반품·무이자 3개월 표시"],
        ["GS SHOP", "모르간 26FW 에센셜 브이넥 니트 3종", "79,900원", "26,633원",
         "목록의 9월 8일 08:15 방송 표기", "무료배송·무이자 표시, 상세 카드 조건 미확인"],
    ]
    cases = table(["출처", "상품/구성", "표시 가격", "1벌 환산", "기간·시간", "혜택 조건"],
                  public_rows, "유사 가격대의 당사 편성과 경쟁사 공개 혜택", True)
    return f"""<section id="benchmark"><h2>경쟁 사례 · 패션 3종 구성의 표시 조건</h2>
<p>같은 시각대와 방송 형식에서 사은품 지정과 등록 행사 없음이 모두 관측된 상품이 가장 많은 상품군·채널은 ONETV 패션이다.
이 중 79,900~99,900원 구간에서 사은품 편성 반복 수가 많은 사례를 골라, 경쟁 채널이 비슷한 가격대의 혜택을 어떻게 표시하는지 살폈다.</p>
{cases}<details><summary>ONETV 패션에서 비교 가능한 시작 시각대 전체</summary>{time_table}
<p class="note">같은 상품·채널·시작 시·길이·생방송 여부에서 각 조건이 1회 이상인 셀 기준이다. 같은 상품이 여러 시각대에 포함될 수 있다.</p></details>
<p>공개 사례는 두 곳 모두 3벌 묶음과 무료배송을 명시하며, 한 곳은 무료반품·할부 개월 수도 표시한다.
따라서 후속 제안에서는 고객에게 보이는 1벌 가격, 배송·반품 조건과 사은품 가치를 나란히 제시할 수 있다.
당사 익명 상품의 소재·구성량과 경쟁사 비용·주문은 미상이다. 동일 SKU 가격차, 고객 실결제가, 혜택의 판매 효과는 이 표에서 계산할 수 없다.</p>
<p class="sources">공개 판매처 목록 조회일 2026-11-24. 검색 색인의 공개 화면에 표시된 가격이며 방송 당일 거래가격과 다를 수 있다.
행사 종료일·카드사별 자격은 미확인이다. 단위 가격은 표시 판매가를 3으로 나누어 원 단위로 반올림했다.
<a href="https://display.cjonstyle.com/nfront/search/searchAllList?k=%EB%8B%88%ED%8A%B8">CJ온스타일 니트 방송상품</a> ·
<a href="https://m.gsshop.com/main/ranking/category/1734481?bnclick=main-r71_rbst71B_apiLowestCateBestItemsBadge&amp;mseq=421817">GS SHOP 패션 상품 목록</a></p></section>"""


def insight_section(design, outcome, source):
    steps = [
        ("product_channel", "상품·채널"),
        ("product_channel_duration_live", "+ 길이·생방송 여부"),
        ("product_channel_hour_duration_live", "+ 시작 시각대"),
        ("product_channel_hour_duration_live_quarter", "+ 같은 연도·분기"),
    ]
    index = {(r["benefit"], r["design"]): r for r in design["overlap"] if r["min_each"] == 1}
    charts = []
    buttons = []
    for benefit in ("gift", "coupon", "points"):
        name = BENEFITS[benefit]
        buttons.append(f'<option value="{benefit}">{name}</option>')
        rows = []
        for key, label in steps:
            row = index[benefit, key]
            width = 100 * row["benefit_retention"]
            rows.append(f'<li><div class="barlabel"><span>{label}</span>'
                        f'<strong>{row["benefit_episodes"]:,}회</strong></div>'
                        f'<div class="track" aria-hidden="true"><i style="width:{width:.4f}%"></i></div></li>')
        strict = index[benefit, steps[2][0]]
        total = sum(r["episodes"] for r in design["by_benefit_channel"] if r["registered_benefit"] == benefit)
        hidden = " hidden" if benefit != "gift" else ""
        charts.append(f'<div id="chart-{benefit}" data-benefit="{benefit}"{hidden}>'
                      f'<p class="chartunit">{name} 등록 방송 {total:,}회 기준 · 단위 회</p>'
                      f'<ul class="supportbars">{"".join(rows)}</ul>'
                      f'<p class="chartreading">시작 시각대까지 맞추면 {name} <b>{strict["benefit_episodes"]:,}회'
                      f'({strict["benefit_retention"]:.1%})</b>와 등록 행사 없는 방송 '
                      f'<b>{strict["reference_episodes"]:,}회</b>가 남는다.</p></div>')
    groups = sorted(outcome["broadcast_return"]["by_category_mature"], key=lambda r: -r["return_rate"])
    mature = outcome["broadcast_return"]["mature"]
    ceiling = max(0.05, (int(groups[0]["return_rate"] * 20) + 1) / 20)
    mark = mature["return_rate"] / ceiling * 100
    rates = []
    for row in groups:
        label = escape(row["CATEGORY_NM"])
        width = row["return_rate"] / ceiling * 100
        rates.append(f'<li><span>{label}</span><div class="track rate" aria-hidden="true">'
                     f'<i style="width:{width:.4f}%"></i><em style="left:{mark:.4f}%"></em></div>'
                     f'<strong>{row["return_rate"]:.2%}</strong></li>')
    candidates = [r for r in design["selection_by_category_channel"] if r["benefit"] == "gift"]
    best = max(candidates, key=lambda r: r["hour_duration_live_both"])
    no_campaign = next(r for r in source["observed_card_discounts_by_registered_benefit"] if r["PROMO_TYPE_CODE"] is None)
    five = next(r for r in design["distributions"]["duration_minutes"]
                if r["registered_benefit"] == "none" and r["duration_minutes"] == 5)
    return f"""<section id="findings" aria-label="결론"><h2>결론 · 비교할 수 있는 방송과 성과</h2>
<div class="chartgrid" data-anno-anchor="findings" data-anno-child="1"><article class="insight-chart"><h2>조건을 맞추면 몇 회가 남나?</h2>
<div class="picker"><label for="benefit-picker">등록 행사</label><select id="benefit-picker">{"".join(buttons)}</select></div>
<div aria-live="polite">{"".join(charts)}</div>
<p class="note">각 막대는 앞선 조건을 모두 포함한다. 같은 조건에 등록 행사 없는 방송이 1회 이상 있어야 비교 후보에 들어간다.</p>
<a href="#overlap">상품 수와 비교 조건 보기</a></article>
<article class="insight-chart"><h2>어떤 품목에서 반품이 많나?</h2>
<p class="chartunit">21일 추적 가능한 {mature['broadcasts']:,}회 · 취소 제외 주문 기준</p>
<ul class="ratebars">{"".join(rates)}</ul><p class="chartkey"><i></i> 전체 반품률 {mature['return_rate']:.2%} · 막대 축 0~{ceiling:.0%}</p>
<p class="chartreading">{escape(groups[0]['CATEGORY_NM'])}과 {escape(groups[-1]['CATEGORY_NM'])}의 차이는 <b>{100*(groups[0]['return_rate']-groups[-1]['return_rate']):.2f}%p</b>다.
순주문을 비교할 때 상품군 구성을 맞춰야 한다.</p><a href="#returns">분모와 환불 관측창 보기</a></article></div>
<h2 class="readtitle">마케터의 편성 판단</h2><div class="insight-actions">
<div><strong>편성 길이를 먼저 맞춘다</strong><p>등록 행사 없는 방송의 {five['share_within_benefit']:.1%}가 5분 편성이다. 등록 행사는 모두 40·60분에 편성돼 전체 평균 비교에는 방송 길이 차이가 섞인다.</p></div>
<div><strong>사은품 비교는 {escape(best['CHANNEL'])} {escape(best['CATEGORY_NM'])}부터</strong><p>유사한 편성에서 두 조건을 모두 관측한 상품이 {best['hour_duration_live_both']}종으로 가장 많다. 사은품 {best['matched_exposed']}회와 등록 행사 없음 {best['matched_reference']}회가 후속 비교 후보다.</p></div>
<div><strong>카드 제공 여부는 별도 확인한다</strong><p>등록 행사 없는 {no_campaign['broadcasts']:,}회 중 {no_campaign['broadcasts_with_card_discount']:,}회에 실제 청구할인이 발생했다. <a href="#card-realization">등록 행사별 청구할인 집계 보기</a></p></div></div></section>"""


def build(directory, source_directory=SOURCE):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    source, integrity = read("stage0_profile.json"), read("stage1_integrity.json")
    manifest, design = read("stage2_manifest.json"), read("stage3_design_eda.json")
    outcome = read("stage3_outcomes.json")
    flow = read("stage3_order_flow.json")
    panel_path = directory / "stage2_broadcast_panel.parquet"
    with panel_path.open("rb") as handle:
        panel_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        if panel_hash != design["panel_sha256"] or panel_hash != flow["inputs"]["panel"]["sha256"]:
            raise ValueError("Re-run design and order flow EDA for this broadcast panel")
    sample_path = directory / "stage2_order_sample.parquet"
    with sample_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != flow["inputs"]["sample"]["sha256"]:
            raise ValueError("Re-run order flow EDA for this order sample")
    for table_name in ("promotion_gifts", "products"):
        for relative_path, metadata in source["tables"][table_name]["files"].items():
            with (source_directory / relative_path).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != metadata["sha256"]:
                    raise ValueError(f"{table_name} differs from the Stage 0 inventory")
    panel = pl.read_parquet(panel_path)
    sample = pl.read_parquet(sample_path)
    b = manifest["totals"]["broadcast"]["stage2"]
    if not (panel.height == b["rows"] == design["universe"]["broadcasts"] == outcome["broadcast_return"]["all"]["broadcasts"]):
        raise ValueError("Broadcast populations disagree")
    findings = insight_section(design, outcome, source)
    scope = (f'2023.11–2026.10 · 방송 전수 {panel.height:,}회 · 방송 주문 {b["ORDER_COUNT"]:,}건'
             f' · 4채널 주문 상세 표본 {source["sample_order_ids"]:,}건')
    final = """<section id="decision"><h2>다음 분석에서 사용할 범위</h2>
<p><strong>기준수요 예측</strong>은 같은 상품·채널의 지난 방송을 기준으로 삼고, 5분 편성과 40·60분 편성의 오차를 분리해 검증할 수 있다.
<strong>등록 행사 탐색</strong>은 공통 편성 조건이 있는 상품에서 출발한다. 사은품은 ONETV 패션을 우선 점검할 수 있으나 분기까지 맞추면 사례가 급감한다.</p>
<p>등록 행사가 없는 회차에서도 카드할인이 실현됐다. 사전 카드 제공 여부, 방송 후 7일 전수 주문, 쇼호스트·혜택 배정 사유가 확보되기 전에는 원래 세 가지 혜택의 인과효과나 대안별 증분 ROI를 판정할 수 없다.</p>
<details><summary>실행 순서와 근거 파일</summary><pre>.venv/Scripts/python.exe tools/profile_homeshop_raw.py
.venv/Scripts/python.exe tools/check_homeshop_integrity.py
.venv/Scripts/python.exe -m src.homeshop_panel
.venv/Scripts/python.exe tools/homeshop_design_eda.py
.venv/Scripts/python.exe tools/homeshop_outcome_eda.py
.venv/Scripts/python.exe tools/homeshop_order_flow.py
.venv/Scripts/python.exe tools/build_homeshop_eda_report.py</pre>
<p class="sources"><a href="stage0_profile.json">0단계 기본 정보</a> · <a href="stage1_integrity.json">1단계 검증</a> ·
<a href="stage2_manifest.json">2단계 열 사전·합계 대조</a> · <a href="stage3_design_eda.json">비교 조건별 전체 수치</a> ·
<a href="stage3_design_eda_cells.parquet">상품·채널·편성별 비교 후보 목록</a> · <a href="stage3_outcomes.json">반품·고객 전체 수치</a> ·
<a href="stage3_order_flow.json">주문 직전 흐름 집계와 계산식</a> · <a href="../../../docs/본선_분석계획.md">본선 분석계획</a></p></details></section>"""
    benefit_checks = render_benefit_checks(panel, sample, source_directory, table)
    products = pl.read_parquet(source_directory / "data/products.parquet", columns=["GOODS_CODE", "CATEGORY_NM"])
    installments = render_installments(panel, sample, table, products)
    sections = [source_section(source, integrity), panel_section(panel, manifest, benefit_checks, installments), render_design(design),
                render_outcomes(outcome), order_flow_section(flow), competitor_section(panel), findings, final]
    return (TEMPLATE.read_text(encoding="utf-8").replace("{{scope}}", scope).replace("{{body}}", "\n".join(sections))
            .replace("<!-- reader-annotations -->",
                     TEMPLATE.with_name("homeshop_annotations.html").read_text(encoding="utf-8"), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    output = args.data / "홈쇼핑_EDA_보고서.html"
    output.write_text(build(args.data, args.source), encoding="utf-8")
    print(output)
