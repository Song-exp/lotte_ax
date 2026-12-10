"""Describe the payment terms on sampled orders with a realized card discount."""

from html import escape

import polars as pl


def pct(numerator, denominator):
    return f"{numerator / denominator:.2%}" if denominator else "—"


def category_installments(discounted, label, table, scope_key):
    installment = pl.col("PAYIN_MON_CNT") >= 2
    rows = (
        discounted.group_by("CATEGORY_NM")
        .agg(pl.len().alias("orders"), installment.sum().alias("installments"),
             (pl.col("NORS_YN") == "Y").sum().alias("interest_free"))
        .with_columns(share=pl.col("installments") / pl.col("orders"))
        .sort(["share", "CATEGORY_NM"], descending=[True, False])
    )
    total = rows["orders"].sum()
    financed = rows["installments"].sum()
    average = 100 * financed / total
    bars, details = [], []
    for name, n, count, free, share in rows.iter_rows():
        bars.append(f'<li><span>{escape(name)}</span><div class="track rate" aria-hidden="true">'
                    f'<i style="width:{100 * share:.4f}%"></i><em style="left:{average:.4f}%"></em></div>'
                    f'<strong>{pct(count, n)}</strong><small>{count:,} / {n:,}건</small></li>')
        details.append((name, f"{n:,}", f"{count:,} ({pct(count, n)})",
                        f"{count - free:,} ({pct(count - free, n)})", f"{free:,} ({pct(free, n)})"))
    free_total = rows["interest_free"].sum()
    details.append(("전체", f"{total:,}", f"{financed:,} ({pct(financed, total)})",
                    f"{financed - free_total:,} ({pct(financed - free_total, total)})",
                    f"{free_total:,} ({pct(free_total, total)})"))
    category_table = table(["품목군", "청구할인 주문", "전체 할부", "일반 할부", "무이자 할부"],
                           details, f"{label} 품목군별 할부 건수와 청구할인 주문 대비 비율")
    return f"""<div id="installment-categories-{scope_key}" class="category-installments">
<h4>품목군별 할부 비율</h4>
<figure class="installment-chart"><figcaption>{label} · 품목 내 할부 주문 수 / 청구할인 주문 수</figcaption>
<ul class="ratebars category-bars">{''.join(bars)}</ul>
<p class="chartkey"><i></i> 전체 할부 비율 {pct(financed, total)} · 막대 축 0~100%</p></figure>
<details><summary>품목군별 일반 할부·무이자 할부 건수와 비율</summary>{category_table}
<p class="note">일반 할부와 무이자 할부의 합이 전체 할부다. 각 비율은 해당 행의 청구할인 주문 수를 분모로 계산했다. 품목군은 상품 마스터의 중분류명(<code>CATEGORY_NM</code>)을 사용했다.</p></details></div>"""


def installment_scope(orders, label, table, scope_key):
    discounted = orders.filter(pl.col("CARD_DC_AMT") > 0)
    if discounted.is_empty():
        return f"<p>{label}의 표본 주문 {orders.height:,}건에서 청구할인이 발생한 결제는 0건이다.</p>"
    month, free = pl.col("PAYIN_MON_CNT"), pl.col("NORS_YN")
    valid = (
        (pl.col("SETL_DIV_CODE") == "CD") & (pl.col("SETL_STAT_CODE") == "OK")
        & (((month == 0) & (free == "N")) | ((month >= 2) & free.is_in(["N", "Y"])))
        & pl.col("NORS_FEE_RATE").is_not_null() & pl.col("CARD_DC_RATE").is_not_null()
    )
    if not discounted.select(valid.fill_null(False).all()).item():
        raise ValueError(f"Review card payment status, installment codes and rates for {label}")

    monthly = discounted.group_by("PAYIN_MON_CNT").agg(
        pl.len().alias("orders"), (free == "Y").sum().alias("free"),
        pl.col("NORS_FEE_RATE").filter(free == "Y").unique().sort().alias("rates"),
        pl.col("NORS_FEE_AMT").sum().alias("fee"),
    ).sort("PAYIN_MON_CNT")
    total = discounted.height
    upfront = monthly.filter(month == 0)["orders"].sum()
    installments = total - upfront
    interest_free = monthly["free"].sum()
    regular = installments - interest_free
    breakdown = [
        ("일시불", upfront), ("일반 할부", regular), ("무이자 할부", interest_free),
    ]
    composition = table(
        ["결제 방식", "표본 주문", "청구할인 주문 중 비중"],
        [(name, f"{n:,}건", pct(n, total)) for name, n in breakdown],
        f"{label} 청구할인 주문의 결제 방식",
    )

    terms = monthly.filter(month >= 2)
    counts = dict(terms.select("PAYIN_MON_CNT", "orders").iter_rows())
    common = (2, 3, 6, 12, 18, 24, 36)
    groups = [(f"{m}개월", counts[m]) for m in common if m in counts]
    other = sum(n for m, n in counts.items() if m not in common)
    if other:
        groups.append(("기타 개월", other))
    bars = "".join(
        f'<li><span>{name}</span><div class="track" aria-hidden="true">'
        f'<i style="width:{100 * n / installments:.4f}%"></i></div>'
        f'<strong>{pct(n, installments)}</strong></li>'
        for name, n in groups
    )
    term_rows = []
    for row in terms.iter_rows(named=True):
        n, no_interest = row["orders"], row["free"]
        rates = ", ".join(f"{v:g}%" for v in row["rates"]) or "—"
        term_rows.append((f'{row["PAYIN_MON_CNT"]}개월', f"{n:,}", pct(n, installments),
                          f"{n - no_interest:,}", f"{no_interest:,}", rates, f'{row["fee"]:,}'))
    terms_table = table(["개월", "할부 주문", "할부 중 비중", "일반 할부", "무이자 할부",
                         "무이자 수수료율", "무이자 수수료 합계(원)"], term_rows,
                        f"{label} 할부 개월별 주문 수와 무이자 수수료")

    by_rate = discounted.group_by("CARD_DC_RATE").agg(
        pl.len().alias("orders"), (month == 0).sum().alias("upfront"),
        ((month >= 2) & (free == "N")).sum().alias("regular"), (free == "Y").sum().alias("free"),
    ).sort("CARD_DC_RATE")
    rate_rows = []
    for r in by_rate.iter_rows(named=True):
        n = r["orders"]
        rates = [f'{r[k]:,}건 ({pct(r[k], n)})' for k in ("upfront", "regular", "free")]
        rate_rows.append((f'{r["CARD_DC_RATE"]:g}%', f"{n:,}건", *rates))
    rate_table = table(["청구할인율", "청구할인 주문", "일시불", "일반 할부", "무이자 할부"],
                       rate_rows, f"{label} 카드 청구할인율별 결제 방식 및 행 비율")
    return f"""<p>{label} 표본 주문 {orders.height:,}건에서 실제 청구할인을 받은 주문은 <strong>{total:,}건</strong>이다.
그중 할부는 <strong>{installments:,}건({pct(installments, total)})</strong>이다.</p>
{composition}
<figure class="installment-chart"><figcaption>할부 개월별 주문 비중 · 청구할인을 받은 할부 {installments:,}건 기준</figcaption>
<ul class="ratebars">{bars}</ul></figure>
<p>할부 {installments:,}건 중 무이자는 {interest_free:,}건({pct(interest_free, installments)})이다.</p>
<details><summary>전체 개월별 건수와 무이자 수수료 보기</summary>{terms_table}
<p class="note">수수료율은 무이자 거래에 기록된 요율이며, 금액은 해당 개월의 무이자 수수료 실적 합계다. 고객이 부담한 일반 할부 이자율은 제공되지 않는다.</p></details>
<details><summary>청구할인율별 일시불·할부 비중 보기</summary>{rate_table}
<p class="note">괄호 안 비율의 분모는 같은 청구할인율을 적용받은 표본 주문 수다.</p></details>
{category_installments(discounted, label, table, scope_key)}"""


def render_installments(panel, sample, table, products):
    sample = sample.select("GOODS_CODE", "BD_PRGM_ID", "CHANNEL", "SETL_DIV_CODE", "SETL_STAT_CODE",
                           "PAYIN_MON_CNT", "NORS_YN", "NORS_FEE_RATE", "NORS_FEE_AMT", "CARD_DC_AMT", "CARD_DC_RATE")
    sample = sample.join(products, on="GOODS_CODE", how="left", validate="m:1")
    if sample["CATEGORY_NM"].null_count():
        raise ValueError("Missing product category for a sampled order")
    direct = sample.filter(pl.col("CHANNEL").is_in(["LIVE", "ONETV"]))
    no_campaign = direct.join(panel.filter(pl.col("registered_benefit") == "none").select("BD_PRGM_ID"),
                              on="BD_PRGM_ID", how="semi")
    scopes = [("broadcast", "방송 직접 귀속", direct), ("no-campaign", "등록 행사 없는 방송", no_campaign),
              ("all", "4채널 전체", sample)]
    options = "".join(f'<option value="{key}">{label}</option>' for key, label, _ in scopes)
    blocks = []
    for key, label, orders in scopes:
        hidden = "" if key == "broadcast" else " hidden"
        blocks.append(f'<div id="installment-{key}" data-installment="{key}"{hidden}>'
                      f'{installment_scope(orders, label, table, key)}</div>')
    return f"""<div id="installment-usage"><h3>청구할인을 받은 주문은 몇 개월로 결제했나?</h3>
<div class="picker"><label for="installment-picker">주문 범위</label><select id="installment-picker">{options}</select></div>
<div aria-live="polite">{''.join(blocks)}</div>
<p class="sources">약 10% 주문 표본의 정상 완료 카드 결제에서 <code>CARD_DC_AMT &gt; 0</code>인 주문을 센다.
할부 개월은 <code>PAYIN_MON_CNT</code>(0은 일시불), 무이자 여부는 <code>NORS_YN</code>, 무이자 수수료율은 <code>NORS_FEE_RATE</code>로 확인했다.
방송 직접 귀속은 LIVE·ONETV이며, 4채널에는 EC·ETV도 포함된다. 이 분포는 고객이 실제 선택한 결제 조건을 보여준다.</p></div>"""
