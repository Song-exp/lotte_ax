"""Build the sales-content Phase 1 report and its detailed broadcast studies."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

from homeshop_control_backtest import render_backtest
from homeshop_control_balance import render_balance
from homeshop_control_definition import classify_controls, render_definition
from homeshop_control_overlap import render_overlap
from homeshop_content_report import render_content_design
from homeshop_content_tv import eligible_airings
from homeshop_matched_model_plan import render_model_plan
from homeshop_model_xy import render_model_xy
from homeshop_dose_report import render_dose_validation
from homeshop_schema_report import render_schema_report
from homeshop_source_feature_audit import render_source_audit
from homeshop_stage1_features import prepare_features, render_features
from homeshop_stage1_slots import render_slots
from homeshop_stage1_validation import evaluate, render_validation


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
ASSETS = ROOT / "tools/eda_preview"
REPORT_NAME = "홈쇼핑_1단계_전환율_EDA.html"
FIRST_VALIDATION = "2024-11"
FIRST_TEST = "2026-08"
LABELS = {"none": "등록 행사 없음", "coupon": "즉시할인 쿠폰", "points": "구매 적립", "gift": "구매 사은품"}
c = pl.col


def table(headers, rows, label):
    head = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = []
    for name, *rest in rows:
        if len(rest) != len(headers) - 1:
            raise ValueError(f"Column count mismatch in {label}")
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in rest)
        body.append(f'<tr><th scope="row">{escape(str(name))}</th>{cells}</tr>')
    return (f'<div class="tablewrap" tabindex="0" role="region" aria-label="{escape(label)}">'
            f'<table aria-label="{escape(label)}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def verify_file(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Input differs from the EDA inventory: {path.name}")


def load_panel(directory, source):
    inventory = json.loads((directory / "stage0_profile.json").read_text(encoding="utf-8"))
    design = json.loads((directory / "stage3_design_eda.json").read_text(encoding="utf-8"))
    for name in ("products", "online_daily_traffic"):
        for subpath, metadata in inventory["tables"][name]["files"].items():
            verify_file(source / subpath, metadata["sha256"])
    path = directory / "stage2_broadcast_panel.parquet"
    verify_file(path, design["panel_sha256"])
    all_airings = pl.read_parquet(path)
    frame = eligible_airings(all_airings)
    products = pl.read_parquet(source / "data/products.parquet", columns=[
        "GOODS_CODE", "SPCOT_YN", "RETURN_YN", "TV_YN", "INTERNET_YN", "MOBILE_YN", "LIMIT_SALE_YN", "FRAME_YN",
    ])
    frame = frame.join(products, on="GOODS_CODE", how="left", validate="m:1")
    valid = ((c("VIEWER_CNT") > 0) & (c("ORDER_COUNT") >= 0) & (c("ORDER_COUNT") <= c("VIEWER_CNT"))
             & c("SPCOT_YN").is_not_null() & c("CHANNEL").is_in(["LIVE", "ONETV"])
             & (c("EXPT_RUN_MTIME") == c("duration_minutes")))
    if frame["BD_PRGM_ID"].n_unique() != frame.height or not frame.select(valid.fill_null(False).all()).item():
        raise ValueError("Unexpected broadcast key, audience, product, or planned runtime")
    start, price = c("BD_START_DT"), c("BASE_PRICE")
    frame = frame.with_columns(
        date=start.dt.date(), month=start.dt.strftime("%Y-%m"), slot=start.dt.strftime("%H:%M"),
        hour=start.dt.hour(), weekday=start.dt.weekday(), weekend=start.dt.weekday() >= 6,
        price_band=pl.when(price < 50_000).then(pl.lit("5만 원 미만"))
        .when(price < 100_000).then(pl.lit("5만~10만 원 미만"))
        .when(price < 200_000).then(pl.lit("10만~20만 원 미만")).otherwise(pl.lit("20만 원 이상")),
    ).sort("BD_START_DT", "CHANNEL", "BD_PRGM_ID")
    return frame, all_airings.height


def render_scope(frame, explored, full_count):
    def metrics(part):
        views, orders = part["VIEWER_CNT"].sum(), part["ORDER_COUNT"].sum()
        return [f"{part.height:,}", f"{part['GOODS_CODE'].n_unique():,}", f"{views:,}", f"{orders:,}",
                f"{100 * orders / views:.2f}%"]

    channel_rows = [(label, *metrics(explored.filter(c("CHANNEL") == key)))
                    for key, label in (("LIVE", "LIVE"), ("ONETV", "ONETV"))]
    channel_rows.append(("전체", *metrics(explored)))
    scope_table = table(["방송 채널", "방송 수", "상품 수", "시청 노출 수", "주문 수", "전환율"],
                        channel_rows, "탐색 기간의 채널별 방송·노출·주문")
    categories = explored.group_by("CATEGORY_NM", "CHANNEL").agg(
        pl.len().alias("n"), (100 * c("ORDER_COUNT").sum() / c("VIEWER_CNT").sum()).alias("rate"))
    by_category = {(cat, channel): (n, rate) for cat, channel, n, rate in categories.iter_rows()}
    cat_rows = []
    for cat in sorted(explored["CATEGORY_NM"].unique()):
        row = [cat]
        for channel in ("LIVE", "ONETV"):
            n, rate = by_category.get((cat, channel), (0, None))
            row.extend([f"{n:,}", f"{rate:.3f}%" if rate is not None else "—"])
        cat_rows.append(row)
    cat_table = table(["품목군", "LIVE 방송 수", "LIVE 전환율", "ONETV 방송 수", "ONETV 전환율"],
                      cat_rows, "방송 채널과 품목별 주문 전환율")
    flag_names = {"RETURN_YN": "반품 가능", "TV_YN": "TV 판매 가능", "INTERNET_YN": "인터넷 판매 가능",
                  "MOBILE_YN": "모바일 판매 가능"}
    all_yes = [label for col, label in flag_names.items() if explored[col].unique().to_list() == ["Y"]]
    period_rows = []
    for title, period, group in [
        ("첫 12개월", "2023.11–2024.10", frame.filter(c("month") < FIRST_VALIDATION)),
        ("방법 비교 21개월", "2024.11–2026.07", explored.filter(c("month") >= FIRST_VALIDATION)),
        ("최종 확인 3개월", "2026.08–2026.10", frame.filter(c("month") >= FIRST_TEST)),
    ]:
        period_rows.append((title, period, f"{group.height:,}"))
    periods = table(["용도", "기간", "방송 수"], period_rows, "시간순 학습·비교·최종 확인 기간")
    return f"""<section id="scope"><h2>40·60분 방송 분석 · 어떤 방송의 전환율을 예측했나?</h2>
<p>방송 한 회를 한 행으로 놓고, 방송 중 주문을 시청 노출로 나눕니다. 시청 노출 100회에 주문이 3건이면 전환율은 3%입니다.
여러 방송을 묶을 때는 주문 합계를 노출 합계로 나눕니다. 같은 사람이 여러 번 본 경우도 노출에 포함될 수 있습니다.</p>
<p>방송 실적 {full_count:,}회에서 5분 편성 {full_count - frame.height:,}회를 제외했습니다.
아래 표는 마지막 3개월을 남겨 둔 탐색 기간(2023년 11월~2026년 7월)의 실적입니다.</p>{scope_table}
<p class="note">행사 유무와 관계없이 40·60분 방송을 포함합니다. EC·ETV 온라인 주문과 약 10% 주문 표본은 방송 전환율 계산에 더하지 않습니다.</p>
<details><summary>같은 품목도 채널에 따라 전환율이 다를까요?</summary>{cat_table}
<p>같은 품목군에서 LIVE와 ONETV의 방송별 주문과 시청 노출을 합산했습니다. 두 채널은 편성한 상품과 방송 방식도 달라서 이 표의 차이에는 여러 조건이 함께 반영됩니다.</p>
<p>탐색 자료에서 모든 방송에 공통인 상품 속성은 {", ".join(all_yes) or "없음"}입니다.
이 속성으로는 방송 간 전환율 차이를 설명할 수 없습니다. 협력사 {explored["ENTP_CODE"].n_unique():,}곳은 뒤에서 신규 상품의 비교 대상으로 검토합니다.</p></details>
<h3>미래 방송을 미리 본 효과가 없도록 월 단위로 나눴습니다</h3>{periods}
<p>첫 12개월의 실적으로 다음 달 방송을 예측하고, 한 달씩 앞으로 이동합니다. 각 회차의 과거 실적은 해당 월이 시작되기 전에 끝난 방송에서만 가져옵니다.
실제 편성 검토일은 자료에 없어 월초를 공통 예측 시점으로 정했습니다. 마지막 3개월은 변수 선택을 끝낸 뒤 성능을 확인하는 데 씁니다.</p></section>"""


def render_terms(explored):
    accrual = 100 * c("ORDER_COUNT").sum() / c("VIEWER_CNT").sum()
    groups = explored.group_by("registered_benefit").agg(
        pl.len().alias("n"), accrual.alias("conversion"),
        c("realized_card_discount").sum().alias("card"), (c("NORS_FEE_AMT") > 0).sum().alias("free"),
    )
    rows = []
    for code, label in LABELS.items():
        row = groups.filter(c("registered_benefit") == code).row(0, named=True)
        rows.append((label, f'{row["n"]:,}', f'{row["conversion"]:.2f}%',
                     f'{row["card"] / row["n"]:.1%}', f'{row["free"] / row["n"]:.1%}'))
    campaign = table(["최종 등록 행사", "방송 수", "전환율", "청구할인 발생 방송 비중", "무이자 수수료 발생 방송 비중"],
                     rows, "탐색 기간에 행사별로 관측된 전환율과 결제 혜택")
    coupons = (explored.filter(c("registered_benefit") == "coupon")
               .with_columns(face=c("BASE_PRICE") * c("DC_SAVU_RATE") / 100)
               .with_columns(discount=pl.min_horizontal("face", "MAX_DC_SAVU_AMT"))
               .group_by("DC_SAVU_RATE").agg(pl.len().alias("n"),
                   (c("face") > c("MAX_DC_SAVU_AMT")).sum().alias("capped"),
                   (100 * c("discount") / c("BASE_PRICE")).mean().alias("effective"), accrual.alias("conversion"))
               .sort("DC_SAVU_RATE"))
    detail = table(["등록 쿠폰율", "방송 수", "1개 구매 시 상한에 걸리는 방송", "평균 실효 할인율", "관측 전환율"],
                   [(f"{r:g}%", f"{n:,}", f"{cap:,}", f"{eff:.2f}%", f"{conv:.2f}%")
                    for r, n, cap, eff, conv in coupons.iter_rows()], "쿠폰 상한을 반영한 판매조건")
    metrics = []
    for label, group in [("방법 비교 기간 전체", explored.filter(c("month") >= FIRST_VALIDATION)),
                         ("그중 등록 행사 없음", explored.filter((c("month") >= FIRST_VALIDATION) & (c("registered_benefit") == "none")))]:
        estimate, actual, weight = c("EXPT_CONV_RATE"), 100 * c("ORDER_COUNT") / c("VIEWER_CNT"), c("VIEWER_CNT")
        count, predicted, observed, error = group.drop_nulls("EXPT_CONV_RATE").select(
            pl.len(), ((estimate * weight).sum() / weight.sum()).alias("predicted"),
            ((actual * weight).sum() / weight.sum()).alias("observed"),
            (((estimate - actual).abs() * weight).sum() / weight.sum()).alias("mae")).row(0)
        metrics.append((label, f"{count:,}", f"{predicted:.2f}%", f"{observed:.2f}%", f"{error:.3f}%p"))
    md_table = table(["평가 범위", "방송 수", "편성표 예상", "실제 전환율", "평균 절대오차"], metrics,
                     "방법 비교 기간 편성표 예상전환율과 실제 전환율의 노출 가중 비교")
    return f"""<section id="terms"><h2>어떤 판매조건을 방송 전에 알 수 있을까요?</h2>
<p>먼저 등록 행사별 전환율과 카드 혜택이 실제 발생한 방송 비중을 집계했습니다. 행사 등록과 카드 사용은 동시에 관측될 수 있습니다.</p>
{campaign}<p class="note">발생 비중은 각 행의 방송 수가 분모입니다. 상품·채널·편성이 다른 상태에서 계산한 값이라 행사 때문에 전환율이 얼마나 올랐는지는 이 표만으로 알 수 없습니다.</p>
<details><summary>쿠폰율에 상한을 적용해 보면 어떻게 달라질까요?</summary>{detail}
<p>기준가로 상품 1개를 구매한다고 가정했습니다. 기준가에 등록 쿠폰율을 곱한 뒤 쿠폰 상한까지 적용했습니다. 방송별로 계산한 실효 할인율을 단순 평균했습니다.</p></details>
<h3>편성표에 적힌 예상전환율은 얼마나 맞았을까요?</h3>{md_table}
<p>판매예상수량은 상품 개수이고 시청 노출은 사람이 본 횟수입니다. 예상노출분은 예정 방송 길이입니다.
편성표 예상전환율과 판매예상수량이 언제 확정됐는지 알 수 없어, 편성표 예상치는 비교 기준으로만 표시했습니다.</p>
<p class="callout">예측 시 이미 약정한 혜택은 기본 판매조건으로 넣을 수 있습니다. 과거 자료에는 최종 등록 행사만 남아 있어,
최종 행사 정보를 알려주는 실험은 별도 참고 성적으로 봅니다. 실제 청구할인액·할부 개월·시청 노출은 방송 후에 확인합니다.</p></section>"""


def render_handoff(evaluation):
    example = table(
        ["회차당 평균 · 설명용 가상 예시", "기획 기본안 유지", "같은 기본안에 사은품 추가"],
        [("방송 전 예상 주문", "300건", "300건"), ("방송 후 실제 주문", "315건", "340건"),
         ("실제 주문과 예측의 차이", "+15건", "+40건")],
        "예상 수요가 같은 두 집단에 서로 다른 지원안을 무작위로 배정한 가상 예시",
    )
    return f"""<section id="handoff"><h2>1단계 예측에서 2단계 프로모션 순효과로 어떻게 넘어갈까요?</h2>
<p>1단계에서 기본 판매조건에 따른 예상 전환율과 예상 노출을 곱해 기준 주문 수를 구합니다.
마케팅 단계에서는 같은 방송의 기본안을 고정하고 지원안을 바꿨을 때의 추가 주문과 공헌이익을 별도로 추정합니다.
기획 때 이미 합의한 혜택은 기본안에 둡니다. 현재 자료에는 최종 등록 행사가 기록돼 있어, 1단계 예측에는 과거의 행사 운영 방식이 섞여 있습니다.
그래서 ‘마케팅이 아무것도 추가하지 않았을 때’의 전환율은 기본안을 유지한 비교 회차에서 따로 추정해야 합니다.</p>
<div id="net-effect"><h3>예상보다 더 팔린 주문 중 사은품 덕분인 주문은 몇 건일까요?</h3>
<p>1단계 모델이 마지막 3개월에 기록한 전환율 오차는 {evaluation["final"]["mae"]:.4f}%p입니다.
이 수치는 방송 예측의 정확도를 보여줍니다. 아래 표는 순효과를 설명하기 위한 가상 실험이며 실제 행사 추정치는 아닙니다.</p>
{example}
<p>같은 상품·편성·기본 판매조건에 1단계 예상 수요도 비슷한 회차를 모아, 방송 전에 절반에는 사은품을 추가하고 나머지는 기본안을 유지했다고 가정합니다.
사은품을 준 방송은 예상보다 40건 더 팔렸지만 기본안을 유지한 방송도 예상보다 15건 더 팔렸습니다.
이 실험에서 추정한 사은품의 추가 주문은 <strong>회차당 평균 25건</strong>입니다(340 − 315).</p>
<h3>추가 주문이 회사에 얼마를 남겼을까요?</h3>
<p>같은 가상 실험에서 취소·반품을 반영한 수수료매출이 기본안보다 회차당 30만 원 늘었다고 가정합니다.
사은품 등 당사 판촉비가 18만 원, 별도 운영비가 2만 원 더 들었다면 <strong>회차당 추가로 남은 금액은 10만 원</strong>입니다.
추가 투자 20만 원에 대한 ROI는 50%입니다. 사은품 비용에는 원래 구매했을 고객에게 지급한 물량도 포함합니다.</p>
<p class="note">실제 자료에서 제공 공헌이익의 두 집단 차이를 쓰면 당사 카드 부담·무이자 수수료·적립·사은품 비용은 이미 차감돼 있습니다.
여기서는 자료에 포함되지 않은 추가 운영비만 한 번 더 차감합니다. 추가 투자액이 0 이하이면 금액 차이로 판단합니다.</p>
<h3>과거 자료로 어디까지 보고, 실제 방송에서 무엇을 검증할까요?</h3>
<ol><li><strong>과거 회차에서 후보를 추립니다.</strong> 회차 당시보다 이전 자료로 계산한 1단계 예측값과 상품·채널·슬롯·가격·이력을 함께 사용합니다.
예를 들어 같은 상품·채널 안에서 사은품 지정 방송과 등록 행사·실현 카드할인이 모두 없는 대조 방송이 있었는지 확인합니다. 사은품과 카드할인이 함께 관측된 방송은 그 조합을 표시합니다.
양쪽의 방송 시간, 가격, 예상 수요 분포를 맞춘 뒤 전수 방송실적에서 전환율·순주문·공헌이익 차이를 구합니다.
실제 카드 사용이나 할부 선택으로 집단을 나누면 주문이 많은 방송이 한쪽에 몰릴 수 있습니다.
과거 자료만으로는 MD의 기대수요, 기존 카드 약정, 마케팅이 나중에 추가한 부분을 모두 복원할 수 없습니다.</li>
<li><strong>다음 방송에서 혜택 자체를 확인합니다.</strong> 기본안·추가 혜택·당사 부담을 먼저 기록하고,
같은 상품·채널·슬롯과 예상 수요가 비슷한 회차 안에서 기본 유지와 추가 지원을 무작위로 배정합니다.
혜택 사용 여부와 관계없이 처음 배정한 회차 전체를 비교합니다. 총주문 차이를 먼저 확인하고, 양쪽 모두 방송 후 21일 이상 추적한 뒤 취소·반품을 반영한 순주문·공헌이익과 미반영 비용까지 대조합니다.
과거 방송 전수 실적에는 최종 합계가 있어 정확히 21일째의 값은 복원하기 어렵습니다.</li>
<li><strong>어디까지 확신할 수 있는지 봅니다.</strong> 두 집단의 방송 수, 회차당 추가 이익과 95% 구간을 제시합니다.
반복 편성된 같은 상품은 묶어서 불확실성을 계산합니다. 구간 하한이 회사의 최소 이익 기준을 넘으면 확대 근거가 되고,
구간이 기준을 걸치면 아직 어느 쪽인지 판단하기 어렵습니다. 추천 규칙 전체의 가치는 다음 기간에 그 규칙을 쓸 집단과 기존 운영을 따를 집단을 비교합니다.</li></ol>
</div>
<details data-anno-anchor="handoff" data-anno-child="4"><summary>데이터와 계산 기준</summary><p>챌린지 합성 데이터의 방송·편성상품·방송실적, 상품 마스터, 온라인 품목별 방문 세션을 사용했습니다.
방송은 LIVE·ONETV 직접 귀속, 금액은 원, 시각은 한국 표준시 기준입니다. 내부 편성표는 실제 시각 조합이 알려졌다고 가정했습니다.
쇼호스트, 사전 알림, 준비 재고, 연령별 시청 노출은 제공되지 않았습니다. 기획 시점의 카드 제공 조건이나 쿠폰 부담 약정은 확인할 수 없습니다.</p>
<p>재현 명령</p><pre>.venv/Scripts/python.exe tools/build_homeshop_stage1_eda.py</pre></details></section>"""


def build(directory, source, save_candidate_files=False):
    panel, full_count = load_panel(directory, source)
    panel = classify_controls(panel)
    frame = prepare_features(panel, source)
    if frame.height != panel.height or frame["BD_PRGM_ID"].n_unique() != panel.height:
        raise ValueError("Feature joins changed the broadcast population")
    explored = frame.filter(c("month") < FIRST_TEST)
    evaluation = evaluate(frame)
    backtest_finding, backtest_section = render_backtest(panel, table)
    sections = [render_content_design(directory, source, table, save_candidate_files),
                render_schema_report(panel, directory, source, table), render_definition(panel, directory, table, backtest_finding),
                render_overlap(panel, table),
                backtest_section, render_balance(panel, table, directory), render_model_xy(panel, table),
                render_dose_validation(panel, directory, source, table), render_model_plan(panel, table),
                render_source_audit(source, table),
                render_scope(frame, explored, full_count), render_slots(explored, table),
                render_features(explored, table), render_terms(explored), render_validation(evaluation, table),
                render_handoff(evaluation)]
    template = (ASSETS / "homeshop_stage1_report.html").read_text(encoding="utf-8")
    return (template.replace("{{body}}", "\n".join(sections))
            .replace("{{episodes}}", f"{frame.height:,}").replace("{{products}}", f"{frame['GOODS_CODE'].n_unique():,}")
            .replace("{{annotations}}", (ASSETS / "homeshop_annotations.html").read_text(encoding="utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    report = build(args.data, args.source, save_candidate_files=True)
    target = args.data / REPORT_NAME
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as temp:
        temp.write(report)
    Path(temp.name).replace(target)
    print(target.name)
