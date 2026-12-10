"""Last-settled payment choices and broadcast contribution ledger for feature selection."""

from pathlib import Path

import polars as pl


ORDER_SAMPLE = Path(__file__).resolve().parents[1] / "data/processed/homeshop/stage2_order_sample.parquet"
COMPONENTS = {
    "TCOM_BRDN_AMT": "당사 카드 청구할인 부담",
    "NORS_FEE_AMT": "무이자 할부 수수료",
    "DRT_SPAMT_SAVEAMT": "구매 적립 비용",
    "DRT_SPAMT_GIFT_AMT": "구매 사은품 비용",
}
c = pl.col


def share(value, total):
    return f"{value / total:.2%}" if total else "—"


def payment_summary(cards, group):
    completed = c("SETL_STAT_CODE") == "OK"
    free = c("NORS_YN") == "Y"
    return cards.group_by(group).agg(
        pl.len().alias("orders"),
        free.sum().alias("free"),
        completed.sum().alias("completed"),
        c("RICT_AMT").filter(completed).sum().alias("amount"),
        c("RICT_AMT").filter(completed & free).sum().alias("free_amount"),
        c("NORS_FEE_AMT").filter(completed).sum().alias("fee"),
    )


def render_costs(panel, table):
    mature = panel.filter(c("return_observed"))
    if not mature.height or mature["BD_PRGM_ID"].n_unique() != mature.height:
        raise ValueError("Cost summaries require unique, mature broadcast episodes")
    sample = pl.read_parquet(ORDER_SAMPLE, columns=[
        "BD_PRGM_ID", "CHANNEL", "ORD_NO", "SETL_DIV_CODE", "SETL_STAT_CODE",
        "PAYIN_MON_CNT", "NORS_YN", "RICT_AMT", "NORS_FEE_AMT",
        "CARD_DC_RATE", "CARD_DC_AMT", "TCOM_BRDN_AMT", "CLCO_BRDN_AMT",
    ])
    cards = (sample.filter(c("SETL_DIV_CODE") == "CD")
             .join(mature.select("BD_PRGM_ID", "CHANNEL", "CATEGORY_NM"),
                   on=["BD_PRGM_ID", "CHANNEL"], how="inner", validate="m:1"))
    terms = c("PAYIN_MON_CNT")
    free = c("NORS_YN") == "Y"
    regular = c("NORS_YN") == "N"
    completed = c("SETL_STAT_CODE") == "OK"
    valid = (((terms == 0) & regular) | ((terms >= 2) & (free | regular)))
    if cards["ORD_NO"].n_unique() != cards.height or not cards.select(valid.fill_null(False).all()).item():
        raise ValueError("Unresolved card order keys or repayment terms")
    paid = cards.filter(completed)
    amount = paid["RICT_AMT"].sum()
    free_count = cards.filter(free).height
    free_amount = paid.filter(free)["RICT_AMT"].sum()
    categories = payment_summary(cards, "CATEGORY_NM").with_columns(
        free_share=c("free") / c("orders")).sort("free_share", descending=True)
    category_rows = [
        (r["CATEGORY_NM"], f'{r["orders"]:,}', f'{r["free"]:,}',
         share(r["free"], r["orders"]), share(r["free_amount"], r["amount"]))
        for r in categories.iter_rows(named=True)
    ]
    categories_html = table(
        ["품목", "카드 결제(건)", "무이자 선택(건)", "건수 중 무이자", "완료 카드 결제액 중 무이자"],
        category_rows, "품목별 전체 카드 결제에서 무이자를 선택한 비중")

    common = (2, 3, 6, 12, 18, 24, 36)
    repayment = (pl.when(terms == 0).then(pl.lit("일시불"))
                 .when(regular).then(pl.lit("일반 할부 전체"))
                 .when(terms.is_in(common)).then(pl.format("무이자 {}개월", terms))
                 .otherwise(pl.lit("그 외 무이자 개월")))
    breakdown = payment_summary(cards.with_columns(repayment.alias("term")), "term")
    rows_by_term = {row["term"]: row for row in breakdown.iter_rows(named=True)}
    ordered = ["일시불", "일반 할부 전체", *(f"무이자 {m}개월" for m in common), "그 외 무이자 개월"]
    term_rows = []
    for name in ordered:
        if name in rows_by_term:
            r = rows_by_term[name]
            term_rows.append((name, f'{r["orders"]:,}', share(r["orders"], cards.height),
                              share(r["amount"], amount), share(r["fee"], r["amount"])))
    terms_html = table(["선택 방식", "카드 결제(건)", "전체 카드 건수 비중",
                        "전체 완료 카드 결제액 비중", "완료 결제액 대비 실현 수수료"],
                       term_rows, "선택 개월과 정상 완료액 기준 무이자 비용")
    discount = paid.group_by("CARD_DC_RATE").agg(
        pl.len().alias("n"), c("CARD_DC_AMT").sum().alias("discount"),
        c("TCOM_BRDN_AMT").sum().alias("company"),
        c("CLCO_BRDN_AMT").sum().alias("partner"),
    ).sort("CARD_DC_RATE")
    disc_rows = [(f"{rate:g}%", f"{n:,}", share(n, paid.height), f"{total:,}",
                  f"{own:,}", share(own, total)) for rate, n, total, own, _ in discount.iter_rows()]
    discount_html = table(["결제기록 청구할인율", "완료 카드(건)", "완료 카드 중 비중", "실제 할인액(원)",
                           "당사 부담액(원)", "할인액 중 당사 부담"], disc_rows,
                          "정상 완료 카드 결제의 청구할인율 및 실현 분담")
    unreg = mature.filter(c("registered_benefit") == "none")
    card_paid = unreg.filter(c("CARD_RQT_DC_AMT") > 0).height
    fee_paid = unreg.filter(c("NORS_FEE_AMT") > 0).height
    bad_cost = mature.filter(pl.sum_horizontal(*COMPONENTS) != c("CONTB_TOT_COST_AMT")).height
    bad_profit = mature.filter(c("FEE_PSAL_AMT") - c("CONTB_TOT_COST_AMT") != c("CONTB_PRFT_AMT")).height
    required = [*COMPONENTS, "FEE_PSAL_AMT", "CONTB_TOT_COST_AMT", "CONTB_PRFT_AMT"]
    if any(mature.select(required).null_count().row(0)):
        raise ValueError("Missing monetary inputs for the broadcast ledger reconciliation")
    total_cost = mature["CONTB_TOT_COST_AMT"].sum()
    cost_rows = []
    for key, desc in COMPONENTS.items():
        total = mature[key].sum()
        cost_rows.append((desc, f"{total:,}", f"{total / mature.height:,.0f}", share(total, total_cost)))
    ledger_html = table(["당사 공헌비용 구성", "전체 합계(원)", "전체 회차당 평균(원)", "공헌비용 중 비중"],
                        cost_rows, "21일 이상 추적할 수 있는 정규 방송의 전수 공헌비용")
    commission, profit = (mature[key].sum() for key in ("FEE_PSAL_AMT", "CONTB_PRFT_AMT"))
    top, bottom = categories.row(0, named=True), categories.row(-1, named=True)
    return f"""<section id="costs"><h2>무이자·청구할인은 어떻게 비용 입력으로 바꿀까요?</h2>
<p>마지막 환불 처리 기록일인 2026년 11월 10일까지 방송 종료 후 21일을 확보한 40·60분 방송
{mature.height:,}회에서 계산했습니다. 결제 표본과 전수 손익 모두 이 기간을 사용합니다.</p>
<h3>카드 결제 전체에서 실제로 고른 할부</h3>
<p>방송에 직접 귀속된 약 10% 주문 표본에서 청구할인 사용 여부와 관계없이 카드 결제 <strong>{cards.height:,}건</strong>을 모았습니다.
이 중 무이자 선택은 <strong>{free_count:,}건({share(free_count, cards.height)})</strong>입니다.
건수 비중에는 추후 취소·반품된 주문을 포함합니다. 금액 비중은 정상 완료 카드 {paid.height:,}건의 결제액
{amount:,}원에서 계산했고, 그중 무이자 결제액 비중은 {share(free_amount, amount)}입니다.</p>
{terms_html}
<p>마지막 열은 해당 방식의 완료 무이자 수수료 합계를 해당 방식의 전체 완료 카드 결제액으로 나눈 값입니다.
예를 들어 최대 6개월 제공안을 검토하면, 담당자가 가정한 3개월·6개월 선택 금액 비중을 각각 예상 적격 완료 카드 결제액에 곱하고 해당 개월의 당사 수수료율을 적용합니다.
과거 개월별 실현율은 가정의 출발점이며 새 약정이 확인되면 그 요율을 사용합니다.</p>
<details><summary>품목별 무이자 선택 비중</summary>{categories_html}</details>
<p>카드 결제 중 무이자 선택 비중은 {bottom["CATEGORY_NM"]} {share(bottom["free"], bottom["orders"])}에서
{top["CATEGORY_NM"]} {share(top["free"], top["orders"])}까지 차이가 납니다. 품목별 이용률을 비용 시나리오의 참고 범위로 사용합니다.
제공 가능한 최대 개월과 선택하지 않은 고객의 선택지는 기록되지 않았습니다.</p>
<h3>행사 미등록 회차에서도 카드 혜택이 발생했나요?</h3>
<p>등록 행사가 없는 {unreg.height:,}회 중 실제 청구할인액이 양수인 방송은 {card_paid:,}회({share(card_paid, unreg.height)})이고,
무이자 수수료가 발생한 방송은 {fee_paid:,}회({share(fee_paid, unreg.height)})입니다. 편성의 등록 행사는 비교 조건으로,
실제 카드 사용과 비용은 사후 결과로 구분합니다.</p>
{discount_html}
<p>결제액 분담은 실제 완료 결제에 지급된 합계입니다. 마케팅 의사결정 시점에 받을 수 있었던 카드,
제공 할인율·한도·당사 분담률은 새 방송에서 별도로 입력해야 합니다.</p>
<h3>결과로 사용할 공헌이익은 원천에서 맞아떨어지나요?</h3>
{ledger_html}
<p>전수 수수료매출 {commission:,}원에서 공헌비용 {total_cost:,}원을 차감한 제공 공헌이익은 <strong>{profit:,}원</strong>입니다.
회차별로 네 비용 합계와 제공 공헌비용 불일치는 {bad_cost:,}회, 수수료매출에서 비용을 뺀 값과 제공 공헌이익 불일치는 {bad_profit:,}회입니다.
즉시할인·환불이 반영된 순주문액과 수수료매출을 사용하고, 원천에 이미 들어간 비용은 한 번만 반영합니다.</p>
<p><strong>피처 결정.</strong> 기본안·후보안의 예정 제공 개월, 적격 카드와 부담 약정은 담당자 입력값으로 둡니다.
실제 선택 개월·실현 수수료·당사 부담액은 과거 이용률과 단가를 구하거나 사후 손익을 검산할 때 씁니다.
사전 조건이 없는 과거 회차는 무이자 변경의 순증 주문을 확정하기 어려워 가정별 손익분기 추가 주문을 제시합니다.</p>
<p class="note">근거 자료는 회차 전수 <code>stage2_broadcast_panel.parquet</code>와 결제·주문 연결 표본
<code>stage2_order_sample.parquet</code>입니다. 금액 비중의 분모는 정상 완료 수납액(<code>RICT_AMT</code>)입니다.
21일은 충분한 추적 가능 기간을 맞춘 기준입니다. 회차 지표에는 최종 취소·반품이 반영됩니다.</p></section>"""
