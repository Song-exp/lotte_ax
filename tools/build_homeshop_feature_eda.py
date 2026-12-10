"""Build the offline feature EDA for choosing promotions after scheduling."""

from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

from build_homeshop_stage1_eda import ASSETS, DATA, SOURCE, load_panel, table
from homeshop_feature_eda_controls import render_controls
from homeshop_feature_eda_costs import render_costs
from homeshop_feature_eda_offers import OFFERS, registered_offer, render_offers


REPORT_NAME = "홈쇼핑_프로모션_피처_EDA.html"


def support_figure(panel):
    keys = ["GOODS_CODE", "CHANNEL", "start_hour", "EXPT_RUN_MTIME", "LIVE_YN"]
    panel = panel.with_columns(quarter=pl.col("BD_START_DT").dt.truncate("1q"), offer=registered_offer())
    figures = {}
    for window, grouping in [("편성 일치", keys), ("같은 분기까지", [*keys, "quarter"])]:
        counts = panel.group_by(grouping).agg(
            *[(pl.col("offer") == code).sum().alias(code) for code in ["none", *OFFERS]]
        )
        for other in OFFERS:
            comparable = counts.filter(pl.col("none") > 0)
            figures[other, window] = int(comparable[other].sum())
    ceiling = max(figures.values(), default=0)
    rows = []
    for other, label in OFFERS.items():
        rows.append(f"<h4>{label}</h4>")
        for window in ("편성 일치", "같은 분기까지"):
            count = figures[other, window]
            width = 100 * count / max(ceiling, 1)
            color = "strict" if window == "같은 분기까지" else "broad"
            rows.append(f'<div class="barrow"><span>{window}</span>'
                        f'<span class="track" aria-hidden="true"><i class="{color}" '
                        f'style="width:{width:.2f}%"></i></span><b>{count:,}회</b></div>')
    return ('<figure class="support"><figcaption>등록 행사 없는 대조 방송을 찾은 행사 회차 수</figcaption>'
            + "".join(rows) + '<p class="note">각 막대는 해당 행사의 회차 수입니다. 환불 추적 요건 적용 전 기준입니다.</p></figure>')


def decisions():
    rows = [
        ("대조군 선정", "상품 코드, 채널, 시작 시, 예정 길이, 생방송 여부",
         "양쪽 안이 모두 있는 편성을 고릅니다. 같은 연도·분기까지 맞췄을 때 몇 회가 남는지도 표시합니다."),
        ("기존 수요 보정", "월초 이전 상품 주문 평균, 과거 회차 수·이력 유무, 편성 간격",
         "반복 편성된 상품과 처음 등장한 상품을 구분합니다. 이력이 적으면 품목 수준으로 넓히고 근거를 표시합니다."),
        ("상품·판매조건", "품목, 기준가, 일반·특약, 사전에 합의한 가격·구성",
         "가격은 쿠폰의 실효 할인율과 수수료 계산에 사용합니다. 과거 상품 기준가를 사용할 때와 실제 기획가를 입력받을 때를 구분합니다."),
        ("등록 혜택 비교", "등록 유형, 쿠폰 구분(MD·PL·MK), 쿠폰·적립률과 상한, 실효 금액, 사은품 종류·단가",
         "방송에 지정된 조건을 사용합니다. MK만 집행할 수 있는 경우에는 해당 구분의 사례 수를 확인합니다. 각 요율의 기준은 같은 편성의 등록 행사 없음입니다."),
        ("비용 시나리오", "제공할 카드·무이자 개월, 이용 금액 비중, 당사 분담률·수수료율",
         "실제 선택 분포는 가정의 참고값입니다. 편성 전 제공 조건을 입력받아 당사 비용과 손익분기 추가 주문을 계산합니다."),
        ("방송 후 결과", "시청 노출, 주문·취소·반품, 결제 개월, 실현 비용·공헌이익",
         "현재 회차의 결과는 예측 검증과 손익 집계에 씁니다. 과거 완료 회차의 집계만 다음 방송의 이력으로 씁니다."),
    ]
    matrix = table(["피처의 용도", "쓸 값", "사용 방법"], rows, "시뮬레이터 피처 판단표")
    return f"""<section id="decisions"><h2>어떤 값을 시뮬레이터에 넣을까요?</h2>
<div class="feature-matrix">{matrix}</div>
<p>쇼호스트, 준비 재고, 마케팅 개입 전 카드 약정은 현업에서 알더라도 과거 자료에는 충분한 기록이 없습니다.
편성표의 예상전환율·판매예상수량·목표액도 작성 시각이 확인돼야 사전 입력으로 쓸 수 있습니다.
구매자 연령은 주문 표본의 구성 설명에만 사용합니다. 연령별 시청 노출과 완전한 첫 구매 이력이 없어 신규 유입 효과는 산출하기 어렵습니다.</p>
<p class="callout"><strong>결정이 남은 부분</strong>은 쿠폰 5%를 추가했을 때의 순증 공헌이익입니다.
이를 확인하려면 기획 기본안과 마케팅 변경분을 기록하고 유사 편성에서 기본 유지와 쿠폰 지원을 배정해 비교해야 합니다.</p></section>"""


def build():
    panel, full_count = load_panel(DATA, SOURCE)
    groups = [
        ("summary", "결론 먼저 보기"), ("controls", "Phase 1 · 대조군"),
        ("offers", "Phase 2 · 혜택과 성과"), ("costs", "Phase 2 · 할부와 비용"),
        ("decisions", "피처 판단표"), ("evidence", "근거 자료"),
    ]
    mature_count = int(panel["return_observed"].sum())
    values = {
        "episodes": f"{panel.height:,}", "mature": f"{mature_count:,}",
        "excluded": f"{full_count - panel.height:,}",
        "dates": f"{panel['BD_DATE'].min():%Y.%m.%d} – {panel['BD_DATE'].max():%Y.%m.%d}",
        "nav": "".join(f'<a href="#{anchor}">{escape(name)}</a>' for anchor, name in groups),
        "figure": support_figure(panel),
        "body": "\n".join([render_controls(panel, table), render_offers(panel, table),
                            render_costs(panel, table), decisions()]),
    }
    html = (ASSETS / "homeshop_feature_report.html").read_text(encoding="utf-8")
    for name, body in values.items():
        html = html.replace("{{" + name + "}}", body)
    if "{{" in html or any(html.count(f'id="{anchor}"') != 1 for anchor, _ in groups):
        raise ValueError("The feature report has an unresolved placeholder or section")
    return html


if __name__ == "__main__":
    report = build()
    target = DATA / REPORT_NAME
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=DATA, suffix=".tmp", delete=False) as temp:
        temp.write(report)
    Path(temp.name).replace(target)
    print(target.name)
