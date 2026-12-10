"""Render the return-window and customer sections of the home shopping EDA."""

from html import escape


def _pct(value):
    return "미정" if value is None else f"{value:.2%}"


def _num(value):
    return f"{value:,}"


def _table(label, headers, rows):
    head = "".join(f'<th scope="col">{escape(title)}</th>' for title in headers)
    body = []
    for first, *cells in rows:
        data = "".join(f"<td>{value}</td>" for value in cells)
        body.append(f'<tr><th scope="row">{first}</th>{data}</tr>')
    return (f'<div class="tablewrap"><table aria-label="{escape(label)}"><thead><tr>{head}</tr>'
            f'</thead><tbody>{"".join(body)}</tbody></table></div>')


def _returns(report):
    window = report["refund_window"]
    outcomes = report["broadcast_return"]
    mature = outcomes["mature"]
    groups = sorted(outcomes["by_category_mature"], key=lambda row: row["return_rate"], reverse=True)
    high, low = groups[0], groups[-1]
    cap = high["return_rate"] or 1
    categories = []
    for row in groups:
        rate = row["return_rate"]
        bar = (f'<span aria-hidden="true" style="display:inline-block;width:4rem;height:.42rem;'
               f'background:#e1e8e6;vertical-align:middle;margin-right:.45rem">'
               f'<span style="display:block;width:{100 * rate / cap:.2f}%;height:100%;'
               f'background:#256761"></span></span><strong>{_pct(rate)}</strong>')
        quartiles = f'{_pct(row["product_rate_p25"])} ~ {_pct(row["product_rate_p75"])}'
        categories.append([escape(row["CATEGORY_NM"]), _num(row["eligible_orders"]), _pct(row["cancel_rate"]),
                           bar, quartiles])
    category_table = _table("품목군별 반품 기초 통계",
                            ["품목군", "취소 제외 주문", "취소율", "반품률", "상품별 반품률 가운데 50%"], categories)

    delays = []
    year = window["validation_order_start"][:4]
    for label, period in [("기준", "training"), ("검증", "validation")]:
        for code, title, key in [("RT", "반품", "days"), ("CN", "취소", "cancel_days")]:
            row = window[period][code]
            delays.append([f"{title} · {label}", _num(row["events"]), f'{row["p50"]:.2f}일',
                           f'{row["p95"]:.2f}일', f'{window[key]}일', _pct(row["within_window_share"])])
    delay_table = _table("표본 주문에서 환불 처리까지의 시간",
                         ["상태·기간", "환불 표본", "중앙값", "95% 도달", "관측창", "관측창 내 비율"], delays)
    cutoff = escape(window["cutoff"].replace("T", " "))
    last_end = escape(window["last_eligible_end"].replace("T", " "))

    return f'''
<section id="returns">
  <h2>반품을 얼마나 기다려야 하나</h2>
  <p>방송 종료 후 <strong>{window["days"]}일</strong> 이상 추적할 수 있는 {_num(mature["broadcasts"])}회에서
  취소 제외 주문 {_num(mature["eligible_orders"])}건 중 {_num(mature["returns"])}건이 반품됐다.
  전체 반품률은 <strong>{_pct(mature["return_rate"])}</strong>다.</p>
  <h3>품목군별 반품률</h3>
  <p>{escape(high["CATEGORY_NM"])} {_pct(high["return_rate"])}, {escape(low["CATEGORY_NM"])} {_pct(low["return_rate"])}로
  품목군에 따라 반품을 반영한 순주문 전망이 달라진다. 같은 품목군 안에서도 상품별 반품률에 차이가 있다.</p>
  {category_table}
  <p class="note">취소율은 총주문, 반품률은 취소 제외 주문을 분모로 삼았다.
  마지막 열은 상품마다 회차를 합쳐 반품률을 구한 뒤 상품에 같은 가중치를 준 25~75분위 범위다.
  회차별 분포에서 분모가 0인 {_num(mature["zero_denominator"])}회는 제외했다.</p>
  <details><summary>관측창 선택과 최근 방송 제외 기준</summary>
  <p>4채널 주문 표본에서 주문 시각부터 환불 처리 시각까지의 경과시간을 구했다.
  {year}년 이전 주문에서 누적 95%에 도달한 시간을 일 단위로 올렸다.
  {escape(window["validation_order_start"][:10])}~{escape(window["validation_order_end"][:10])}
  주문으로 따로 검증해 마지막 환불까지 최소 60일의 여유를 뒀다.</p>
  {delay_table}
  <p>마지막 관측 환불인 {cutoff}(KST)를 기준으로, 방송 종료가 {last_end}를 지난
  {_num(window["recent_broadcasts"])}회({_num(window["recent_orders"])}건 주문)는 비교에서 제외했다.
  마지막 시각에 반품 환불 {_num(window["returns_at_exact_cutoff"])}건이 동시에 기록돼
  최근 환불 이력의 완결 여부는 확인하기 어렵다. 자료에서 확인되는 날짜는 결제 환불 처리일이다.</p>
  </details>
</section>'''


def _customers(report):
    sample = report["sample"]
    coverage = report["broadcast_coverage"]
    total = sum(row["orders"] for row in sample["by_channel"])
    zero_sample = sum(row["positive_orders_zero_sample"] for row in coverage)
    tv_table = _table("방송 채널별 주문 및 전환율", ["방송 채널", "전체 시청 노출", "전체 주문", "주문 / 노출", "표본 0건 회차"],
                      [[escape(row["CHANNEL"]), _num(row["viewers"]), _num(row["orders"]),
                        _pct(row["order_per_viewer"]), _num(row["zero_sample_broadcasts"])] for row in coverage])
    online_table = _table("온라인 채널별 집계 범위", ["온라인 채널", "전체 방문 세션", "표본 주문"],
                          [[escape(row["CHANNEL"]), _num(row["sessions"]), _num(row["sample_orders"])]
                           for row in sample["online"]])
    ages = sample["by_age_card"]
    target = sum(row["orders"] for row in ages if row["AGEB_CODE"] in ("40", "50", "60"))
    card_table = _table("연령대별 결제 구성", ["연령대", "표본 주문", "카드 결제 주문", "카드 결제 비중", "청구할인 발생 주문"],
                        [[escape(row["AGEB_CODE"]) + "대", _num(row["orders"]), _num(row["card_orders"]),
                          _pct(row["card_order_share"]), _num(row["discounted_orders"])] for row in ages])
    age_missing = sum(row["missing_age"] + row["unknown_nonnull_age"] for row in sample["by_channel"])
    path_missing = sum(row["missing_path"] + row["unknown_nonnull_path"] for row in sample["by_channel"])
    return f'''
<section id="customers">
  <h2>구매자 구성과 채널별 전환</h2>
  <h3>방송 주문과 시청 노출</h3>
  <p>TV 채널에서는 방송별 전체 주문과 시청 노출을 같은 회차에서 집계한다.
  아래 비율은 반복 시청을 포함한 노출 100회당 주문 건수다.</p>
  {tv_table}
  <p class="note">주문 표본에 한 건도 잡히지 않았지만 전체 실적에는 주문이 있는 방송이
  <strong>{_num(zero_sample)}회</strong>다. 방송 실적을 비교할 때는 전체 집계를 사용한다.</p>
  <h3>표본 주문자의 연령대와 실제 카드 결제</h3>
  <p>4채널 표본 주문 {_num(total)}건 중 40~60대 주문은 {_num(target)}건({_pct(target / total)})이다.
  연령은 자료 종료 시점 기준이며, 같은 고객의 반복 주문을 포함한다.</p>
  {card_table}
  <p class="note">카드 결제 비중은 해당 연령대 표본 주문 중 카드로 결제한 비율이다.
  청구할인은 정상 완료 결제에서 할인액이 발생한 건수다. 연령별로 제안된 카드 조건과 노출 인원이 없어
  이 표에서 연령별 구매 전환이나 할인 효과를 추정하기 어렵다.
  코드 누락·미상은 연령대 {_num(age_missing)}건, 접수 경로 {_num(path_missing)}건이다.</p>
  <details><summary>온라인 방문 세션과 주문의 범위</summary>
  {online_table}
  <p>방문 세션은 일자·채널·중분류별 전체 집계이고 주문은 약 10% 표본이다.
  EC·ETV의 전체 구매전환율을 계산하려면 동일 기간 전체 주문 건수가 필요하다.</p>
  </details>
</section>'''


def render_outcomes(d: dict) -> str:
    """Return the returns and customers sections for a parsed stage3_outcomes.json."""
    return _returns(d) + _customers(d)
