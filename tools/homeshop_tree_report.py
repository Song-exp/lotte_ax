"""Render the measured tree-family comparison and the observed Phase 2 estimators."""

from html import escape
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

from homeshop_candidate_report import CATEGORY_NAMES
from homeshop_tree_causal_report import render as render_stage2
from homeshop_tree_models import LABELS


REPORT_NAME = "홈쇼핑_1단계_트리모델_비교.html"
MAIN = "홈쇼핑_1단계_전환율_EDA.html"
FACTORS = "홈쇼핑_1단계_인자별_EDA.html"
WINDOWS = {
    "chuseok25": "2025.08.01~10.31", "seollal26": "2026.01.01~03.31",
    "development": "2026.05.01~07.10", "audit25": "2025.02.01~04.30", "final": "2026.08.01~10.20",
}
DEV = ("chuseok25", "seollal26", "development")
CHANNELS = ("TV", "EC", "ETV")
TARGETS = ("units", "profit")
GOALS = {"units": "수량", "profit": "공헌이익"}


def pct(value):
    return f"{value:.2f}%"


def native(value, target):
    return f"{value:,.2f}개" if target == "units" else f"{value:,.0f}원"


def old_model(row):
    if row["channel"] == "TV":
        return "이력 보정 수량·이익 분해 부스팅"
    if row["incumbent"] == "scaled_boost" or (row["channel"], row["target"]) == ("ETV", "units"):
        return "중분류 규모 보정 부스팅"
    return "방문 이력 릿지" if row["target"] == "units" else "방문·판매·행사 이력 릿지"


def winner_name(row):
    extra = "기본+추가" if row["features"] == "enriched" else "기본"
    return f'{LABELS[row["family"]]} ({extra})'


def decisions_table(decisions, table):
    rows, steps = [], []
    for r in decisions:
        target = r["target"]
        name = GOALS[target]
        old = old_model(r)
        winner = winner_name(r)
        retained = r["final_candidate"] if r["adopt"] else r["final_incumbent"]
        delta = r["final_candidate"] - r["final_incumbent"]
        lo, hi = r["interval"]
        missed = [label for label, passed in (("개발", min(r["dev_basic"], r["dev_enriched"]) < r["dev_incumbent"]),
                  ("교차", r["audit_candidate"] < r["audit_incumbent"]), ("후속 95% 구간", hi < 0)) if not passed]
        decision = "후보 채택" if r["adopt"] else "기존식 유지 · " + ", ".join(missed) + " 기준 미충족"
        rows.append([r["channel"], name, winner, old, decision,
                     pct(retained), native(r["final_mae"], target), f'{r["final_bias"]:+.2f}%', f'{r["final_n"]:,}'])
        steps.append([r["channel"], name, LABELS[r["family"]], pct(r["dev_basic"]), pct(r["dev_enriched"]),
                      f'{r["dev_enriched"]-r["dev_basic"]:+.2f}', pct(r["dev_incumbent"]), pct(r["final_basic"]), pct(r["final_enriched"]),
                      f'{r["audit_candidate"]:.2f} / {r["audit_incumbent"]:.2f}',
                      f'{r["final_candidate"]:.2f} / {r["final_incumbent"]:.2f}',
                      f'{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]'])
    headline = table(["콘텐츠", "목표", "선정 트리와 피처", "비교한 기존식", "결정", "최종 정규화 오차",
                      "원 단위·개수 MAE", "총량 편향", "평가 행"], rows, "채널·목표별 채택 모형과 최종 평가 실적")
    detail = table(["콘텐츠", "목표", "기본 입력 1위", "개발 기본(%)", "개발 추가(%)", "개발 추가−기본(%p)",
                    "개발 기존식(%)", "후속 기본(%)", "후속 추가(%)", "교차 후보 / 기존(%)", "후속 후보 / 기존(%)",
                    "후속 후보−기존(%p) [95% 구간]"], steps, "선정 알고리즘의 피처 추가 효과와 기존식 대비 검증")
    return headline, detail


def rankings(periods, table):
    rows = {(r["channel"], r["target"], r["method"], r["period"]): r["macro"] for r in periods
            if r["features"] == "basic" and r["period"] in DEV and r["method"] in LABELS}
    summary = {family: [label] for family, label in LABELS.items()}
    details = []
    for channel in CHANNELS:
        for target in TARGETS:
            folds = {family: [rows[channel, target, family, period] for period in DEV] for family in LABELS}
            ordered = sorted(folds, key=lambda family: (fmean(folds[family]), family))
            for rank, family in enumerate(ordered, 1):
                summary[family].append(f'{fmean(folds[family]):.2f}% ({rank}위)')
            period_scores = [[LABELS[f], *(pct(x) for x in folds[f]), pct(fmean(folds[f]))] for f in ordered]
            title = f"{channel} {GOALS[target]} 기간별 순위 근거"
            grid = table(["모델", *(WINDOWS[p] for p in DEV), "개발 세 기간 평균"],
                         period_scores, title)
            details.append(f"<details><summary>{title}</summary>{grid}</details>")
    header = ["알고리즘", *(f"{k} {GOALS[t]}" for k in CHANNELS for t in TARGETS)]
    return table(header, summary.values(), "7개 모델의 기본 피처 개발 정규화 MAE와 순위") + "".join(details)


def subgroup_tables(result, table):
    def cells(records, group_key):
        rows = []
        for r in records:
            group = r[group_key]
            name = CATEGORY_NAMES.get(group, group) if group_key == "category" else group
            gain = 100 * (1 - r["retained"] / r["pooled"]) if r["pooled"] else None
            rows.append([name, GOALS[r["target"]], f'{r["n"]:,}', pct(r["pooled"]), pct(r["incumbent"]),
                         pct(r["candidate"]), pct(r["retained"]), f'{gain:+.1f}%' if gain is not None else "—",
                         native(r["retained_mae"], r["target"])])
        return rows

    headers = ["구분", "목표", "평가 행", "학습 전체평균", "기존식", "선정 후보", "최종 채택식",
               "전체평균 대비 감소율", "채택식 MAE"]
    blocks = [table(headers, cells(result["by_channel"], "format"), "채널별 1단계 최종 성능")]
    for ch in CHANNELS:
        records = sorted((r for r in result["categories"] if r["channel"] == ch),
                         key=lambda r: (r["category"], TARGETS.index(r["target"])))
        grid = table(headers, cells(records, "category"), f"{ch} 상품 중분류별 오차와 기준선")
        blocks.append(f"<details><summary>{ch} 중분류별 정규화 오차</summary>{grid}</details>")
    return "".join(blocks)


def field_list(fields):
    return " ".join(f"<code>{escape(f)}</code>" for f in fields)


def scope_table(result, table):
    rows = []
    for period, window in WINDOWS.items():
        first = {r["channel"]: r for r in result["periods"] if r["period"] == period and r["target"] == "units"}
        purpose = "모델·피처 선택" if period in DEV else "교차 확인" if period == "audit25" else "후속 확인"
        rows.append([window, purpose, f'{first["TV"]["train_n"]:,} / {first["TV"]["n"]:,}',
                     f'{first["EC"]["train_n"]:,}', f'{first["EC"]["n"]:,}', f'{first["ETV"]["n"]:,}'])
    return table(["평가 판매일", "용도", "TV 학습 / 평가", "EC·ETV 공동 학습", "EC 평가", "ETV 평가"],
                 rows, "개발·교차·후속 평가의 시계열 모집단")


STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:1rem}body{margin:0;background:#f4f6f1;color:#20372f;font:16px/1.7 "Malgun Gothic","Apple SD Gothic Neo",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
header{background:#1d4135;color:white}header div,main,nav div,footer div{width:min(1270px,calc(100% - 52px));margin:auto}header div{padding:32px 0}
h1{font-size:clamp(1.9rem,3.5vw,2.8rem);line-height:1.3;letter-spacing:-.04em;margin:12px 0}header p{margin:0;color:#d4e7dc}
a{color:#246347;text-underline-offset:3px}header a{color:#dcece1}nav{background:white;border-bottom:1px solid #d5ded5}nav div{display:flex;flex-wrap:wrap;padding:12px 0;gap:6px 25px}
main>section{padding:22px 25px;margin:22px 0;background:white;border:1px solid #d4ddd3;border-radius:10px}h2{font-size:1.52rem;margin:0 0 12px;line-height:1.35}h3{font-size:1.12rem;line-height:1.4;margin:20px 0 6px}
p{margin:.55em 0 .82em}p,li{max-width:100ch}.tablewrap{overflow-x:auto;margin:12px 0 18px}table{border-collapse:collapse;width:100%;font-size:.88rem}
td,th{padding:8px 10px;border-bottom:1px solid #dde5dc;text-align:left;vertical-align:top;font-variant-numeric:tabular-nums}thead th{background:#eaf0e6}td{min-width:5.5ch}
details{padding:8px 0;border-top:1px solid #dce5db}summary{cursor:pointer;color:#2e634a;font-weight:650}a:focus-visible,summary:focus-visible{outline:3px solid #af7134}
code{font: .86em/1.8 Consolas,monospace;background:#eef3ec;border-radius:3px;padding:2px 4px;display:inline-block;margin:2px 0}footer{background:#e8eee6;padding:15px 0}
#selection table,#ranking>.tablewrap table,#subgroups table{min-width:760px}#addition table{min-width:1060px}
@media(max-width:720px){header div,main,nav div,footer div{width:calc(100% - 24px)}main>section{padding:14px 12px}.tablewrap table{min-width:630px}}@media print{body{background:white}header{background:white;color:#183d2d}header a,header p{color:inherit}nav,footer{display:none}.tablewrap{overflow:visible}main{width:100%}}
"""


def write_report(directory, result):
    from build_homeshop_stage1_eda import table

    directory = Path(directory)
    decisions = result["decisions"]
    headline, detail = decisions_table(decisions, table)
    adopted = sum(r["adopt"] for r in decisions)
    decisions_note = f"총 {len(decisions)}개 예측 목표 중 {adopted}개에서 트리 후보로 기존식을 교체했다." if adopted else (
        f"총 {len(decisions)}개 예측 목표 모두 기존식을 유지했다. 아래 ‘선정 트리’는 기본 입력 비교를 통과해 피처 추가까지 검증한 후보다.")
    etv_profit = next(r for r in decisions if (r["channel"], r["target"]) == ("ETV", "profit"))
    example = ""
    if etv_profit["features"] == "basic" and etv_profit["final_enriched"] < etv_profit["final_basic"]:
        example = (f'<p><strong>ETV 공헌이익.</strong> {LABELS[etv_profit["family"]]}에 피처를 추가하면 개발 평균 오차가 '
                   f'{pct(etv_profit["dev_basic"])}에서 {pct(etv_profit["dev_enriched"])}로 커져 기본 피처를 미리 선택했다. '
                   f'후속 기간에서 추가 피처로 얻은 {pct(etv_profit["final_enriched"])}는 성능 확인용 수치다. 교체 결정에는 미리 선택한 '
                   f'기본안 {pct(etv_profit["final_basic"])}와 기존식 {pct(etv_profit["final_incumbent"])}를 비교했다.</p>')
    fields = []
    for key, title in (("TV", "TV 방송"), ("online", "EC·ETV 중분류 판매일")):
        block = result["inputs"][key]
        fields.append(f'<h3>{title}</h3><p><strong>기본 입력 {len(block["basic"])}개</strong><br>{field_list(block["basic"])}</p>'
                      f'<p><strong>추가 입력 {len(block["added"])}개</strong><br>{field_list(block["added"])}</p>')
    content = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>1단계 판매예측 트리 모델 비교</title><style>{STYLE}</style></head><body>
<header><div><a href="{MAIN}#content-xy-control">← Phase 1 전체 EDA</a><h1>판매수량·공헌이익 트리 모델 비교</h1>
<p>장편 TV 방송과 EC·ETV 온라인 판매에서 LightGBM·CatBoost를 포함한 7개 모델을 같은 피처로 비교하고, 선정 모델의 추가 피처와 기존 예측식을 평가했다.</p></div></header>
<nav aria-label="보고서 목차"><div><a href="#selection">채택 결과</a><a href="#ranking">7개 모델 순위</a><a href="#addition">피처 효과</a>
<a href="#subgroups">채널·중분류 오차</a><a href="#setup">학습 조건</a><a href="#stage2-matched">2단계 모형</a></div></nav>
<main><section id="selection"><h2>최종 채택 모델과 후속 기간 오차</h2>
<p><strong>{decisions_note}</strong></p><p>TV는 40·60분 방송 1회의 전수 총주문상품수량과 공헌이익을, EC·ETV는 중분류·판매일의 완료 주문 표본 순수량과 표본 공헌이익을 예측한다. 5분 재방송은 제외했다.</p>
<p><a href="홈쇼핑_1단계_모델선택과_피처개선.html">모델을 선택하고 피처를 조정한 전체 과정</a> ·
<a href="홈쇼핑_2단계_콘텐츠별_증분과_과거복원.html">콘텐츠별 증분과 과거 기획안 복원</a></p>
{headline}<p>채택식의 정규화 MAE는 낮을수록 좋다. 행별 절대오차를 학습 실적 절댓값의 평균으로 나눈 뒤 중분류 안에서 평균하고, 7개 중분류에 같은 가중치를 준다.
TV는 같은 SKU의 학습 관측이 3회 이상이고 평균이 양수일 때 그 값을 분모로 쓰고, 이력이 부족하면 중분류 기준을 쓴다. 온라인은 채널·중분류별 기준을 쓴다. 총량 편향은 (예측합 − 실적합) ÷ 실적 절댓값의 합이다.</p></section>
<section id="ranking"><h2>같은 기본 입력으로 비교한 7개 모델</h2><p>각 칸은 이전 세 검증기간의 정규화 MAE를 동등하게 평균한 값과 목표 내 순위다. 수량과 공헌이익의 1위를 따로 선정했다.</p>
{rankings(result["periods"], table)}</section>
<section id="addition"><h2>선정 모델에서 추가 피처가 줄인 오차</h2>
<p>기본 입력 1위의 알고리즘과 학습 조건을 고정하고 EDA 피처를 추가했다. 개발 세 기간 평균 오차가 줄어들면 추가 피처를 선택했다. 피처 효과는 같은 알고리즘에서 측정한 추가−기본 차이(%p)다.
채택에는 개발 평균과 별도 교차 기간에서 모두 기존식보다 낮은 오차, 후속 기간에서 후보−기존식 오차 차이의 95% 구간 상한이 0 미만이라는 세 조건을 적용했다.</p>
{detail}{example}<p>각 95% 구간은 같은 평가 행의 후보−기존식 절대오차 차이를 재표집했다. TV는 SKU, 온라인은 같은 판매 주를 묶는다. 검증에 반복 사용한 2026년 8~10월 성능이며 다음 독립 기간의 성능에는 불확실성이 남는다.</p></section>
<section id="subgroups"><h2>판매 채널·상품 중분류별 오차</h2>
<p>전체평균 기준은 이전 학습 방송 전체, 또는 EC·ETV를 합친 학습 중분류·일 전체에서 수량과 이익의 평균값 하나씩만 사용한다. 전체평균 대비 감소율은 (전체평균 기준의 오차 − 채택식 오차) ÷ 전체평균 기준의 오차다.</p>
{subgroup_tables(result, table)}</section>
<section id="setup"><h2>모델 선택과 학습 조건</h2>
<p>같은 대상의 모든 트리에 학습자료로만 적합한 범주 원핫 인코딩, 수치 중앙값 대치와 결측 표시를 적용했다. 목적함수는 수량·공헌이익의 제곱오차 계열이며, 학습 목표를 학습 절댓값 평균으로 한 번 나누고 예측 후 원단위로 되돌렸다. 수량은 0 이상, 이익은 부호를 보존했다. CatBoost에도 같은 숫자 행렬을 제공했다.</p>
<p>단일 결정트리는 최대 깊이 8, 랜덤 포레스트·엑스트라 트리는 96그루와 최대 깊이 12다. 그래디언트 부스팅·히스토그램 부스팅·LightGBM·CatBoost는 140회, 학습률 0.06으로 고정했다. 각 모델은 사전 지정한 설정 한 가지로 평가했다. 학습에는 예측 기준일까지 목표 실적을 21일간 추적한 행만 썼다.</p>
{scope_table(result, table)}
<p>TV에서는 방송 월초와 평가 원점 중 이른 시각을 적용한다. 온라인은 행사 시작일(미등록은 판매일) 직전까지의 방문·행사만 쓰고, 수량·이익 이력은 그때 이미 추적이 완료된 것만 썼다. 학습에 등장한 등록 행사는 같은 평가 창에 걸치지 않는다.</p>
<p>모델 순위는 실제 등록 조건에서의 수량·이익을 기준으로 정했다. 과거에 없던 요율에서의 정확도는 관측된 중간 요율 하나를 학습에서 통째로 빼고 되맞히는 별도 질문이다. <a href="{MAIN}#dose-validation">기존 쿠폰·적립 요율 보간 검증</a></p>
<details><summary>모델에 전달한 피처 전체</summary>{''.join(fields)}<p><a href="{FACTORS}#index">각 피처의 가설·실측 근거·산식</a></p></details>
<p><a href="stage1_tree_comparison.json">모델별 점수와 결정 기록</a> · <a href="stage1_tree_forecasts.parquet">후속 기간 행별 예측과 실측</a> ·
<a href="../../../tools/homeshop_tree_study.py">실험 실행 코드</a> · <a href="../../../tools/homeshop_tree_models.py">모델별 세부 설정</a></p></section>
{render_stage2(table, directory)}
</main><footer><div><a href="{MAIN}#content-design">Phase 1 대조군 정의</a> · <a href="{FACTORS}#index">인자별 EDA</a> · <a href="../../../docs/본선_분석계획.md">분석계획</a></div></footer></body></html>"""
    target = directory / REPORT_NAME
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as out:
        out.write(content)
    Path(out.name).replace(target)
    return target
