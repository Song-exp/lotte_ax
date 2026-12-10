"""Rebuild the standalone Phase 1 model and feature selection report."""

from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import polars as pl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.impute import SimpleImputer

import homeshop_tree_online as online
from build_homeshop_stage1_eda import table
from homeshop_content_online import build_panel
from homeshop_forecast_improvement_report import method
from homeshop_scaled_error import make_scale
from homeshop_tree_models import LABELS, estimator
from homeshop_tree_report import DEV, GOALS, WINDOWS, STYLE, field_list, native, old_model, rankings, scope_table
from homeshop_tree_study import AUDIT, DATA, PERIODS, SOURCE, score


REPORT_NAME = "홈쇼핑_1단계_모델선택과_피처개선.html"
TREE_REPORT = "홈쇼핑_1단계_트리모델_비교.html"
EDA_REPORT = "홈쇼핑_1단계_전환율_EDA.html"
FIELD_REPORT = "홈쇼핑_1단계_인자별_EDA.html"


def experiment_rows(archive, trees):
    """Compare decision records from successive experiments using the same six targets."""
    previous = {(r["channel"], r["target"]): r for r in archive["decisions"]}
    first, features, final = [], [], []
    for r in trees["decisions"]:
        ch, target = r["channel"], r["target"]
        o = previous[ch, target]
        if not np.isclose(r["final_incumbent"], o["nmae"] if o["adopt"] else o["base_nmae"]):
            raise ValueError(f"Inconsistent previous forecast on {ch}/{target}")
        label = f"{ch} {GOALS[target]}"
        prior = o["nmae"] if o["adopt"] else o["base_nmae"]
        first.append([label, method(ch, o["method"]), f'{o["base_nmae"]:.2f}%', f'{o["nmae"]:.2f}%',
                      f'{prior:.2f}%', "후보 채택" if o["adopt"] else "이전 모형 유지"])
        features.append([label, LABELS[r["family"]], f'{r["dev_basic"]:.2f} → {r["dev_enriched"]:.2f}',
                         "추가 피처 포함" if r["features"] == "enriched" else "기본 피처",
                         f'{r["final_basic"]:.2f} → {r["final_enriched"]:.2f}',
                         f'{r["final_enriched"] - r["final_basic"]:+.2f}'])
        diff = r["final_candidate"] - r["final_incumbent"]
        ci = r["interval"]
        failed = [name for name, passed in (
            ("개발 평균", min(r["dev_basic"], r["dev_enriched"]) < r["dev_incumbent"]),
            ("교차 기간", r["audit_candidate"] < r["audit_incumbent"]), ("후속 구간", ci[1] < 0)) if not passed]
        if r["adopt"] != (not failed):
            raise ValueError(f"Inconsistent selection on {ch}/{target}")
        final.append([label, f'{r["audit_candidate"]:.2f} / {r["audit_incumbent"]:.2f}',
                      f'{r["final_candidate"]:.2f} / {r["final_incumbent"]:.2f}',
                      f'{diff:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]',
                      "채택" if r["adopt"] else " · ".join(failed),
                      LABELS[r["family"]] if r["adopt"] else old_model(r),
                      native(r["final_mae"], target)])
    return (
        table(["목표", "이력·변환 후보", "당시 기준식", "후보", "확정 오차", "당시 결정"], first,
              "7개 트리 비교에 앞서 검증한 수량·이익 모형"),
        table(["목표", "기본 입력 1위 모델", "개발 기본 → 추가 (%)", "개발에서 고른 입력",
               "후속 기본 → 추가 (%)", "후속 추가 − 기본 (%p)"], features, "같은 모델의 피처 추가 효과"),
        table(["목표", "교차 후보 / 기존 (%)", "후속 후보 / 기존 (%)", "후속 차이 [95% 구간] (%p)",
               "미충족 기준", "최종 채택 모델", "MAE (개·원)"], final, "채널과 목표별 교체 결정 및 해당 기준"),
    )


def feature_chart(decisions):
    """Plot both sets of genuine holdout predictions with an identical x-axis scale."""
    fig = Figure(figsize=(8.4, 3.5), dpi=145, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fonts = set(font_manager.get_font_names())
    family = next((f for f in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic") if f in fonts), "sans-serif")
    fp = font_manager.FontProperties(family=family)
    base = [r["final_basic"] for r in decisions]
    extra = [r["final_enriched"] for r in decisions]
    positions = np.arange(len(decisions))
    for i in positions:
        ax.plot([base[i], extra[i]], [i, i], color="#aec1b6", lw=3, zorder=1)
    ax.scatter(base, positions, s=48, facecolor="white", edgecolor="#23467b", linewidth=1.7,
               label="기본 피처", zorder=2)
    ax.scatter(extra, positions, s=30, c="#08765b", label="추가 피처 포함", zorder=3)
    ax.set_yticks(positions, [f'{r["channel"]}  {GOALS[r["target"]]}' for r in decisions], fontproperties=fp)
    ax.set_ylim(len(decisions)-.5, -.6)
    ax.set_xlim(0, max(base + extra) + 4)
    ax.set_xlabel("정규화 MAE (%)", fontproperties=fp)
    ax.tick_params(axis="both", length=0, colors="#304740", labelsize=9, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e2e9e5")
    ax.set_axisbelow(True)
    ax.legend(prop=fp, loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    image = BytesIO()
    fig.savefig(image, format="png")
    return "data:image/png;base64," + b64encode(image.getvalue()).decode("ascii")


def paired_folds(trees, archive):
    scores = {(r["channel"], r["target"], r["method"], r["period"], r["features"]): r["macro"]
              for r in trees["periods"]}
    incumbent = {(r["channel"], r["target"], r["method"], r["period"]): r["macro"] for r in archive["periods"]}
    rows = []
    for row in trees["decisions"]:
        ch, y, family = row["channel"], row["target"], row["family"]
        cells = []
        for period in DEV:
            b, e = (scores[ch, y, family, period, kind] for kind in ("basic", "enriched"))
            cells.append(f'{b:.2f} / {e:.2f} / {incumbent[ch, y, row["incumbent"], period]:.2f}')
        rows.append([f"{ch} {GOALS[y]}", *cells])
    return table(["목표", *(WINDOWS[d] for d in DEV)], rows, "개발 기간별 기본·추가·기존 모형 정규화 오차(%)")


def etv_encoding_check(trees):
    """Repeat the ETV quantity ablation, changing only how CatBoost receives categories."""
    panel = online.prepare(build_panel(SOURCE), SOURCE)
    cats, nums = online.fields(enriched=True)
    labels = [pl.col(k).cast(pl.String).fill_null("__missing__").alias(k) for k in cats]
    outcome = online.TARGETS["units"]
    scores = {}
    for period, origin, end in [*PERIODS[:-1], AUDIT, PERIODS[-1]]:
        train, test = online.prepare_fold(panel, origin, end)
        test = test.filter(pl.col("CHANNEL") == "ETV")
        if not train["DATE"].is_sorted():
            raise ValueError("CatBoost requires chronological training data")
        imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        matrices = []
        for frame, transform in [(train, imputer.fit_transform), (test, imputer.transform)]:
            numbers = transform(frame.select(nums).to_numpy()).astype("float32")
            num_frame = pd.DataFrame(numbers, columns=[f"x{i}" for i in range(numbers.shape[1])])
            matrices.append(pd.concat([frame.select(labels).to_pandas(), num_frame], axis=1))
        y = train[outcome].to_numpy()
        scale = np.mean(np.abs(y))
        model = estimator("catboost").fit(matrices[0], y / scale, cat_features=cats)
        predicted = np.maximum(0, model.predict(matrices[1]) * scale)
        normal = make_scale(train, test, "ETV", "units")
        scores[period] = score(test[outcome].to_numpy(), predicted, normal["scale"].to_numpy(),
                               test["MGROUP"].to_numpy())["macro"]
    r = next(r for r in trees["decisions"] if (r["channel"], r["target"]) == ("ETV", "units"))
    if r["family"] != "catboost" or r["features"] != "enriched":
        raise ValueError("The ETV ablation expects the locked CatBoost with additional features")
    return table(["ETV 수량 · 같은 추가 피처", "개발 세 기간 평균", "교차 기간", "후속 기간"], [
        ["CatBoost · 공통 원핫 인코딩", f'{r["dev_enriched"]:.2f}%', f'{r["audit_candidate"]:.2f}%',
         f'{r["final_enriched"]:.2f}%'],
        ["CatBoost · 자체 범주 처리", f'{fmean(scores[t] for t in DEV):.2f}%', f'{scores["audit25"]:.2f}%',
         f'{scores["final"]:.2f}%'],
        ["채택한 규모 보정 부스팅", f'{r["dev_incumbent"]:.2f}%', f'{r["audit_incumbent"]:.2f}%',
         f'{r["final_incumbent"]:.2f}%'],
    ], "ETV 수량의 범주형 피처 전처리 비교")


def baselines(archive):
    scores = {(r["channel"], r["target"]): r for r in archive["low_information"]["scores"] if r["method"] == "pooled_mean"}
    rows = []
    for ch in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        units, profit = scores[ch, "units"], scores[ch, "profit"]
        rows.append([ch, f'{units["n"]:,}', f'{units["nmae"]:.2f}% → {units["retained_nmae"]:.2f}%',
                     f'{units["relative_reduction_pct"]:.1f}%', f'{profit["nmae"]:.2f}% → {profit["retained_nmae"]:.2f}%',
                     f'{profit["relative_reduction_pct"]:.1f}%'])
    return table(["콘텐츠", "평가 건수", "수량 · 전체평균 → 최종", "수량 상대 감소",
                  "이익 · 전체평균 → 최종", "이익 상대 감소"], rows, "최종 성능과 학습 전체평균 대비 감소율")


def write_report(directory=DATA):
    directory = Path(directory)
    trees = json.loads((directory / "stage1_tree_comparison.json").read_text(encoding="utf-8"))
    archive = json.loads((directory / "stage1_forecast_improvement.json").read_text(encoding="utf-8"))
    first, features, final = experiment_rows(archive, trees)
    records = trees["decisions"]
    n_enriched = sum(r["features"] == "enriched" for r in records)
    n_adopted = sum(r["adopt"] for r in records)
    rules = []
    for key, name, reason in [
        ("TV", "TV 방송", "같은 상품이 어떤 간격과 편성에서 다시 팔리는지, 최근 혜택과 판매 흐름이 어땠는지 반영했다. 한도 적용 실효 혜택률은 기획안에 따라 다시 계산한다."),
        ("online", "EC·ETV 중분류 판매일", "최근 유입, 반품 관측이 끝난 수량·이익과 직전 행사 빈도를 이용해 품목별 기초 수요를 표현했다."),
    ]:
        pack = trees["inputs"][key]
        rules.append(f'<h3>{name}</h3><p>{reason}</p><details><summary>기본 피처 {len(pack["basic"])}개와 추가 피처 {len(pack["added"])}개</summary>'
                     f'<p><strong>기본</strong> {field_list(pack["basic"])}</p><p><strong>추가</strong> {field_list(pack["added"])}</p></details>')
    branches = "".join(rules)
    tg = next(r for r in records if r["channel"] == "TV" and r["target"] == "units")
    etv = next(r for r in records if r["channel"] == "ETV" and r["target"] == "profit")
    body = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>1단계 모델 선택과 피처 개선</title><style>{STYLE}
body{{background:#f4f5f1}} header{{background:#173e38}} h1{{letter-spacing:-.045em}} main>section{{border-radius:12px}} 
nav div{{row-gap:.7rem}} .lead{{font-size:1.06rem}} figure{{margin:1.1em 0 1.3em}} figure img{{max-width:100%;width:810px;display:block}} figcaption{{font-size:.9rem;color:#47655c}}
.decision{{padding:13px 17px;border-left:4px solid #21785e;background:#ecf4ee;max-width:100ch}} td{{white-space:normal}} th{{min-width:75px}}
@media print{{details>summary{{display:none}} table{{font-size:9pt}}}} </style></head><body>
<header><div><a href="{TREE_REPORT}">전체 트리 실험 기록</a> · <a href="홈쇼핑_1단계예측과_2단계증분_연결.html">1단계 실적 예측에서 2단계 쿠폰 증분까지</a><h1>1단계 모델 선택과 피처 개선</h1>
<p>이 페이지는 기획 판매예상수량을 시험하기 전의 알고리즘·피처 선정 기록이다. 최종 적용 시 LIVE·ONETV의 수량·공헌이익 모델에 판매예상수량을 추가했고 EC·ETV는 기존 입력을 유지했다. <a href="홈쇼핑_1단계예측과_2단계증분_연결.html">현재 채택식의 성능과 2단계 결과 보기</a></p></div></header>
<nav aria-label="보고서 목차"><div><a href="#early">기존식의 개선 과정</a><a href="#ranking">기본 피처 모델 순위</a><a href="#addition">선정 모델의 피처 효과</a>
<a href="#retained">채택 결정</a><a href="#encoding">전처리 재검증</a><a href="#performance">기준선 대비 성능</a></div></nav>
<main><section id="early"><h2>기존 채택식은 어떻게 만들어졌나</h2>
<p class="lead">같은 알고리즘에 피처를 추가하면 TV 수량의 후속 오차가 <strong>{tg["final_basic"]:.2f}%에서 {tg["final_enriched"]:.2f}%</strong>로 줄었다. 앞선 실험에서 이미 채택한 TV 수량식은 같은 방송에서 {tg["final_incumbent"]:.2f}%였다.
피처를 더한 성과와 기존식을 교체할 때의 성과를 각각 평가했다.</p>
<h3>상품·편성·등록 혜택에 과거 수요 이력을 추가</h3>
<p>TV는 40·60분 방송당 전수 총주문상품수량과 공헌이익, EC·ETV는 채널·중분류·일당 표본 순판매수량과 표본 공헌이익이 목표다. 5분 재방송은 제외했다.
초기 TV 수량 부스팅에 재편성 이력을 넣자 방송당 MAE가 11.818개에서 11.515개로 줄었다. 온라인 수량 릿지에 기획일 이전 방문 이력을 넣자 EC는 3.262개에서 3.063개, ETV는 2.337개에서 2.229개가 됐다. 이는 실제 개수 단위 오차다. <a href="{EDA_REPORT}#sales-x">초기 이력 묶음별 기록</a></p>
<h3>이익의 기초 규모와 품목별 판매 규모를 반영</h3>
<p>TV에서는 과거 유사 편성의 순매출을 더해 이익 정규화 오차를 31.50%에서 30.45%로 낮췄다. 그다음 예상수량과 단위이익을 분해한 부스팅을 비교했다.
온라인에서는 방문·판매 이력을 사용하는 릿지를 기준으로 추세 또는 중분류별 규모 보정을 비교했다. 아래 표는 이 시점의 실험이며, 이후 7개 트리와 겨룬 기존식이 마지막 두 열에서 결정됐다.</p>
{first}<p>원천 목표매출은 지원 결정 전 확정 시각을 검증하기 어려워 진단에만 사용했다. 이력과 목표 변환을 함께 바꾼 모형의 개선폭은 그 구성 전체에 해당한다. <a href="{EDA_REPORT}#candidate-study">기획 시점의 변수 진단</a></p></section>
<section id="ranking"><h2>같은 기본 피처로 7개 트리를 비교</h2>
<p>채널·목표마다 과거 세 검증기간의 정규화 MAE 평균이 가장 낮은 모델을 하나 골랐다. 각 기간은 그 이전에 실적의 21일 추적이 끝난 행으로 다시 학습했다.
TV 2개 목표는 히스토그램 부스팅, EC 2개 목표와 ETV 이익은 그래디언트 부스팅, ETV 수량은 CatBoost가 선정됐다.</p>
{rankings(trees["periods"], table)}
<details><summary>개발·교차·후속 기간과 표본 수</summary>{scope_table(trees, table)}<p>TV 이력은 방송 월초와 해당 평가 기준일 중 이른 날, 온라인은 행사 개시일(미등록은 판매일) 직전에 고정했다. 수량·이익 이력은 해당 시점에 21일 추적이 끝난 기록으로 계산했다. 온라인 두 채널은 학습을 함께 하고 평가를 따로 했다.</p></details>
<p>모든 후보에 학습 자료로 만든 범주 원핫 인코딩, 수치 중앙값 대치와 결측 표시를 적용했다. 단일 트리 최대 깊이는 8, 포레스트·엑스트라 트리는 96그루, 네 부스팅 모델은 학습률 0.06과 반복 140회로 비교했다. 모델별 설정 탐색은 수행 범위에 포함되지 않았다. <a href="../../../tools/homeshop_tree_models.py">고정 학습 설정</a></p></section>
<section id="addition"><h2>선정한 모델을 고정하고 피처를 조정</h2>
<p>TV는 기본 13개에 판매·편성 이력 등 14개를 더했고, 온라인은 기본 10개에 방문·확정 실적·행사 이력 9개를 더했다. 동일한 판매 행·목표·알고리즘·학습 설정으로 피처 묶음만 바꿨다.
{len(records)}개 목표 중 {n_enriched}개는 개발 세 기간 평균 오차가 줄어 추가 피처를 선택했다.</p>
<figure><img src="{feature_chart(records)}" alt="같은 선정 알고리즘의 후속 기간 기본·추가 피처 오차. 수치는 바로 아래 표에 기재.">
<figcaption>2026년 8월 1일~10월 20일의 같은 평가 행을 사용했다. 왼쪽으로 갈수록 예측 오차가 작다.</figcaption></figure>
{features}
<details><summary>개발 세 기간별 기본 입력 / 추가 입력 / 기존식 오차 (%)</summary>{paired_folds(trees, archive)}</details>
<p class="decision">ETV 이익은 개발 평균이 {etv["dev_basic"]:.2f}%에서 {etv["dev_enriched"]:.2f}%로 올라 <strong>기본 피처</strong>를 고정했다.
후속 기간에서 추가안이 {etv["final_enriched"]:.2f}%였다는 점은 다음 독립 기간에서 재검증할 결과다.</p>
{branches}<p>표의 변화는 묶음 단위 효과다. 개별 변수별 기여도는 따로 분해하지 않았다. <a href="{FIELD_REPORT}#index">각 피처의 가설·산식·그래프</a></p></section>
<section id="retained"><h2>사전 선택한 후보를 기존 채택식과 비교</h2>
<p>교체는 세 조건을 모두 충족할 때로 정했다. 개발 평균과 별도 2025년 2~4월 교차 기간에서 후보 오차가 각각 기존식보다 작고,
후속 기간에서 후보−기존식의 쌍별 오차 차이 95% 구간 상한이 0 미만이어야 한다. TV는 SKU별로, 온라인은 판매 주별로 함께 재표집했다.</p>
{final}<p class="decision">교체한 목표는 {n_adopted}개다. EC 이익처럼 후속 기간에서 소폭 앞선 후보도 교차 기간이나 오차 구간 기준을 충족해야 채택한다. 최종 기간은 앞선 비교에서도 사용했으므로 이 결론의 재현성은 새 기간에서 확인할 수 있다.</p></section>
<section id="encoding"><h2>ETV 수량에서 CatBoost 범주 처리도 검증</h2>
<p>ETV 수량은 기본 피처 순위 1위가 CatBoost였다. 그 모델에 추가 피처를 고정한 채 범주 열을 원핫 숫자로 전달하거나 CatBoost가 직접 처리하게 했다.
학습·평가 기간, 수치 열과 결측 대치, 학습 행 순서, 손실함수와 설정은 동일하다. 이 비교는 최초 채택 뒤에 한 민감도 분석이다.</p>
{etv_encoding_check(trees)}<p>후속 기간의 자체 범주 처리 오차는 원핫 입력보다 작아졌고 개발 세 기간 평균은 커졌다. 따라서 ETV 수량은 규모 보정 부스팅을 유지했다.</p></section>
<section id="performance"><h2>판매예상수량 추가 전 채택식의 전체평균 기준선 대비 오차 개선</h2>
<p>학습 전체평균은 TV 방송 전체 또는 EC·ETV의 중분류·판매일 전체에서 학습 수량·이익의 평균 한 값씩만 사용한다. 평가는 2026년 8월 1일~10월 20일이다. TV 통합에는 LIVE와 ONETV가 포함된다.</p>
{baselines(archive)}<p>정규화 MAE는 각 행의 절대오차를 학습기간의 평균 절대실적으로 나눈 뒤 중분류별로 평균하고, 7개 중분류에 동일한 비중을 준 값이다. TV는 같은 SKU 학습 관측이 3회 이상이고 분모가 양수이면 SKU 기준, 이력이 부족하면 중분류 기준을 사용했다. 온라인은 채널·중분류 기준이다. 기준선 대비 상대 감소율은 (기준 오차 − 채택식 오차) ÷ 기준 오차로 계산했다.</p>
<p><a href="stage1_forecast_improvement.json">초기 예측식 결정 기록</a> · <a href="stage1_tree_comparison.json">7개 모델 점수·결정 기록</a> · <a href="stage1_tree_forecasts.parquet">행별 예측과 실적</a> ·
<a href="../../../tools/homeshop_model_flow_report.py">보고서·CatBoost 전처리 비교 재현 코드</a></p></section></main>
<footer><div><a href="홈쇼핑_2단계_콘텐츠별_증분과_과거복원.html">2단계 콘텐츠별 증분과 과거 복원</a> · <a href="{TREE_REPORT}">트리 비교 원기록</a> · <a href="{FIELD_REPORT}">인자별 EDA</a></div></footer></body></html>"""
    target = directory / REPORT_NAME
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as tmp:
        tmp.write(body)
    Path(tmp.name).replace(target)
    return target


if __name__ == "__main__":
    print(write_report())
