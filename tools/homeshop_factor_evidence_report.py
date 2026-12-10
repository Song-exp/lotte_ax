"""Build the offline Phase 1 feature report from observed planning cohorts and saved scores."""

from base64 import b64encode
from html import escape
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from homeshop_factor_context_evidence import run as context_evidence
from homeshop_factor_tv_evidence import run as tv_evidence
from homeshop_factor_online_evidence import run as online_evidence
from homeshop_factor_offer_evidence import run as offer_evidence
from homeshop_model_trial_inventory import render as model_inventory


REPORT_NAME = "홈쇼핑_1단계_인자별_EDA.html"
MAIN_REPORT = "홈쇼핑_1단계_전환율_EDA.html"
TEMPLATE = Path(__file__).parent / "eda_preview/homeshop_factor_evidence.html"


def display(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def graph(item, color):
    points = item["points"]
    if not points or any(not isfinite(p["value"]) or p["n"] < 0 for p in points):
        raise ValueError(f'Invalid graph values in {item["id"]}')
    labels = [fill(str(p["label"]).replace("−", "-"), width=19) for p in points]
    values = [p["value"] for p in points]
    # Leave room for long bins and show a true zero for every bar.
    fig = Figure(figsize=(6.25, max(1.6, sum(s.count("\n") + 1 for s in labels) * .34 + .65)), dpi=130)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    fig.subplots_adjust(left=.28, right=.89, bottom=.30 / fig.get_figheight(), top=.98)
    colors = ["#a97842" if p.get("reference") else color for p in points]
    ax.barh(range(len(points)), values, height=.55, color=colors, zorder=2)
    ax.set_yticks(range(len(points)), labels, fontsize=9)
    ax.invert_yaxis()
    low, high = min(min(values), 0), max(max(values), 0)
    span = high - low or 1
    ax.set_xlim(low - (.20 * span if low < 0 else 0), high + .24 * span)
    for pos, value in enumerate(values):
        ax.annotate(display(value), (value, pos), xytext=(4 if value >= 0 else -4, 0),
                    textcoords="offset points", ha="left" if value >= 0 else "right", va="center",
                    color="#19372e", fontsize=8.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2, integer=item["unit"] in ("건", "회")))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: display(x)))
    ax.tick_params(axis="both", length=0, pad=5, labelcolor="#384e47")
    ax.tick_params(axis="x", labelsize=8)
    ax.axvline(0, color="#83968e", linewidth=.8)
    ax.grid(axis="x", color="#dde6e0", linewidth=.7)
    ax.spines[:].set_visible(False)
    data = BytesIO()
    fig.savefig(data, format="png", facecolor="white", bbox_inches="tight", pad_inches=.08)
    return b64encode(data.getvalue()).decode("ascii")


def feature_card(item, color, table):
    pts = item["points"]
    missing = item["missing"]
    if sum(p["n"] for p in pts) + (missing or 0) != item["total"]:
        raise ValueError(f'Graph counts do not reconcile in {item["id"]}')
    median = all("median" in p for p in pts)
    headers = ["구간", "표본 수", f'그래프 값 ({item["unit"]})']
    if median:
        headers.append(f'중앙값 ({item["unit"]})')
    numbers = [[p["label"], f'{p["n"]:,}', display(p["value"])] +
               ([display(p["median"])] if median else []) for p in pts]
    count_label = f'대상 {item["total"]:,} · 집계 {sum(p["n"] for p in pts):,}'
    if missing:
        count_label += f' · 비교 가능한 이력·측정값 없음 {missing:,}'
    alt = f'{item["stat"]}. ' + ", ".join(f'{p["label"]} {display(p["value"])}{item["unit"]}' for p in pts)
    return f"""<article id="{escape(item['id'])}"><h3>{escape(item['title'])}</h3>
<p class="hypothesis"><b>가설</b> {escape(item['hypothesis'])}</p>
<div class="study"><figure><figcaption><b>EDA 그래프</b> {escape(item['stat'])} <span>단위 {escape(item['unit'])}</span></figcaption>
<img alt="{escape(alt, quote=True)}" src="data:image/png;base64,{graph(item, color)}">
<details><summary>구간별 값과 표본 수 <small>{count_label}</small></summary>
{table(headers, numbers, item['title'] + ' 구간별 수치')}</details></figure>
<div class="reading"><h4>관측 결과</h4><p>{escape(item['result'])}</p><h4>만든 피처</h4><p>{escape(item['feature'])}</p>
<h4>모델 반영</h4><p>{escape(item['decision'])}</p></div></div></article>"""


def baseline(improvement, table):
    info = improvement["low_information"]
    scores = {(r["channel"], r["target"], r["method"]): r for r in info["scores"]}
    rows, zero_rows = [], []
    for channel in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        units, profit = (scores[channel, t, "pooled_mean"] for t in ("units", "profit"))
        row = ["TV 통합" if channel == "TV" else channel, f'{units["n"]:,}']
        for r in (units, profit):
            row += [f'{r["nmae"]:.2f}% → {r["retained_nmae"]:.2f}%', f'{r["relative_reduction_pct"]:.1f}%']
        rows.append(row)
        u0, p0 = (scores[channel, t, "zero"] for t in ("units", "profit"))
        zero_rows.append([row[0], f'{u0["nmae"]:.2f}%', f'{u0["relative_reduction_pct"]:.1f}%',
                          f'{p0["nmae"]:.2f}%', f'{p0["relative_reduction_pct"]:.1f}%'])
    comparison = table(["채널", "평가 행", "수량 오차 · 전체평균 → 채택안", "수량 감소율",
                        "이익 오차 · 전체평균 → 채택안", "이익 감소율"], rows, "학습 전체평균 대비 정규화 MAE 감소율")
    zero_table = table(["채널", "0개 예측 오차", "채택안 수량 감소율", "0원 예측 오차", "채택안 이익 감소율"],
                       zero_rows, "동일 평가 행에서 0 예측의 정규화 오차와 채택안 감소율")
    changes = []
    for channel in ("TV", "EC", "ETV"):
        row = [channel]
        for target in ("units", "profit"):
            score = scores[channel, target, "incumbent"]
            drop = score["nmae"] - score["retained_nmae"]
            row.append(f'{score["nmae"]:.2f}% → {score["retained_nmae"]:.2f}%')
            row.append(f'{drop:.2f}%p' if drop > 1e-7 else '기존식 유지')
        changes.append(row)
    incumbent = table(["채널", "수량 · 기존식 → 채택안", "추가 감소폭", "이익 · 기존식 → 채택안", "추가 감소폭"],
                      changes, "기존 예측식 교체로 줄어든 정규화 오차")
    constants = []
    for channel, name in (("TV", "TV 방송"), ("EC", "EC·ETV 중분류·일")):
        u, p = (scores[channel, t, "pooled_mean"] for t in ("units", "profit"))
        constants.append(f'{name} {u["train_n"]:,}행의 평균은 {u["constant"]:,.2f}개·{p["constant"]:,.0f}원')
    return f"""<p>상품·편성·행사 정보를 모두 모를 때의 예측값을 학습 전체평균으로 고정했다.
{'이고, '.join(constants)}이다. 평가 기간은 {info['test_start']}~{info['test_end']}이다.</p>
{comparison}<p>각 행의 절대오차를 학습기간 실적 절댓값의 평균으로 나눈다. TV는 같은 SKU에서 학습 관측이 3회 이상이고 평균이 양수면 그 값을,
그 외에는 중분류 평균을 쓴다. 온라인은 채널·중분류 평균을 쓴다. 행별 비율을 중분류 안에서 평균한 뒤 7개 중분류를 같은 비중으로 평균한다.
감소율은 (기준선 오차 − 채택안 오차) ÷ 기준선 오차다. TV 통합에는 LIVE와 ONETV가 모두 포함된다.
전체평균 대비 감소율에는 상품·편성·행사 정보를 사용한 효과가 함께 들어간다. <a href="{MAIN_REPORT}#no-information-baseline">0 예측을 포함한 기준선별·품목별 전체 결과</a></p>
<details><summary>수량 0개·공헌이익 0원을 모든 행에 예측하면</summary>{zero_table}</details>
<h3>기존 예측식에서 모델을 교체한 추가 성과</h3>{incumbent}
<p>이미 살펴본 8~10월 표본에 대한 재평가다. 이후 새 기간에서 같은 개선폭이 재현되는지는 별도 검증이 필요하다.</p>"""


def write_report(directory, source, tv_panel, online_panel, improvement, table):
    context = context_evidence(tv_panel, online_panel)
    populations = {record["id"]: record["total"] for record in context}
    groups = [
        ("features-context", "기본 편성·가격·상품 중분류", "#4a6552", context),
        ("features-tv", "방송 편성·상품 이력", "#326755", tv_evidence(tv_panel)),
        ("features-online", "온라인 수요·채널 및 달력", "#476788", online_evidence(online_panel, source, tv_panel)),
        ("features-offer", "프로모션 조건·경쟁 편성", "#90623e", offer_evidence(tv_panel, directory, source)),
    ]
    ids = [item["id"] for _, _, _, items in groups for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate feature identifiers")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    korean_font = next((f for f in ("Malgun Gothic", "Noto Sans KR", "Noto Sans CJK KR", "AppleGothic", "NanumGothic") if f in fonts), None)
    if korean_font is None:
        raise RuntimeError("Install a Korean font to render labeled EDA figures")
    sections, index = [], []
    with mpl.rc_context({"font.family": [korean_font, "DejaVu Sans"], "axes.unicode_minus": False}):
        for anchor, title, color, items in groups:
            links = "".join(f'<li><a href="#{e["id"]}">{escape(e["title"])}</a></li>' for e in items)
            index.append(f'<details><summary>{title} <small>{len(items)}개</small></summary><ul>{links}</ul></details>')
            cards = "".join(feature_card(e, color, table) for e in items)
            sections.append(f'<section id="{anchor}" class="features"><h2>{title}</h2>{cards}</section>')
    content = TEMPLATE.read_text(encoding="utf-8")
    for marker, body in (("{{main}}", MAIN_REPORT), ("{{baseline}}", baseline(improvement, table)),
                         ("{{tv_count}}", f'{populations["tv-start-hour"]:,}'),
                         ("{{online_count}}", f'{populations["online-ec-category"] + populations["online-etv-category"]:,}'),
                         ("{{count}}", str(len(ids))), ("{{index}}", "".join(index)),
                         ("{{studies}}", "".join(sections)), ("{{models}}", model_inventory(table, improvement))):
        content = content.replace(marker, body)
    target = directory / REPORT_NAME
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as fp:
        fp.write(content)
    Path(fp.name).replace(target)
    return target


if __name__ == "__main__":
    import polars as pl
    from build_homeshop_stage1_eda import DATA, SOURCE, table
    from homeshop_content_online import build_panel

    result = json.loads((DATA / "stage1_forecast_improvement.json").read_text(encoding="utf-8"))
    print(write_report(DATA, SOURCE, pl.read_parquet(DATA / "stage2_broadcast_panel.parquet"),
                       build_panel(SOURCE), result, table).name)
