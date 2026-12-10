"""Write notebooks/08_causal_model.ipynb (run with jupyter nbconvert --execute)."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
("md", """# 08. 2단 인과 모델과 월별 롤링 검증

예측 = **무행사 기준수요(1단) × (1 + 상황별 혜택 효과(2단))**. 2단 라벨은 06 설계의 행사별 첫 28일 DiD 결과다. 3~11월 각 월을 그 이전에 끝난 행사·창으로만 학습해 예측했다. 수량은 돈을 낸 수량이다(증정으로 받은 수량 제외, 1장). 설계: [인과모델·대시보드 설계](../docs/인과모델_대시보드_설계.md)."""),
("md", "## 1. 전체 데이터 행사 표"),
("py", """from html import escape
from pathlib import Path
import json, sys

root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "promo_types.py").exists())
sys.path.insert(0, str(root))
out = root / "data" / "processed" / "causal_model"
out.mkdir(parents=True, exist_ok=True)

import numpy as np
import polars as pl
from IPython.display import HTML, Markdown, display

from src.causal_experiment import START, estimate
from src.causal_pos_panel import build_pos_panel
from src.proxy_experiments import ARM_NAMES, PROXY_ARMS, build_design, event_attributes
from src.profit import ARM_SHARES, DEFAULT_SHARE, regular_costs
from src.unit_basis import missing_free_units, recorded_free_units
from src.causal_model import (DASHBOARD_ARMS, MIN_ARM_EVENTS, Baseline, Effect, eligible_items, event_table,
                              month_start, pace_rule, residual_quantiles, rolling_validation, scenario_frame, wape_table)

def note(text):
    display(Markdown("**계산 메모**　" + text))

def table(frame, limit=40):
    frame = frame.head(limit)
    def label(x):
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:,.2f}" if np.isfinite(x) else "—"
        return f"{x:,}" if isinstance(x, int) and not isinstance(x, bool) else str(ARM_NAMES.get(x, x))
    head = "".join(f"<th>{escape(str(c))}</th>" for c in frame.columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(label(v))}</td>" for v in row) + "</tr>" for row in frame.iter_rows())
    display(HTML(f'<table style="font-size:12px"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'))

paths, manifest = build_pos_panel(root)
config = json.loads((root / "config/promo_control_categories.json").read_text(encoding="utf-8"))
items, promo, design, _ = build_design(root, paths, config)
rule = {"control_scope": "other_category", "profile_matching": True}
matches, audit = design.matches(arm_set=PROXY_ARMS, **rule)
attrs, _ = event_attributes(design, promo, matches)
full = estimate(design.panel, matches, design.category, n_boot=0)
regular, regular_source = regular_costs(root, promo)
settle = dict(zip(attrs["id"], attrs["settle"]))
free = recorded_free_units(root, promo, matches, settle)
missing = missing_free_units(root, promo, matches, settle)
events = event_table(design, full, attrs, regular, free, missing)
assert events.height == len(full.events)
note("06 대조군 규칙, 전체 데이터(전 점포·전 SKU)로 행사별 첫 28일 실제 판매와 DiD 반사실을 만들었다. 모든 피처는 개시 전에 알 수 있는 값이다.")
note("**수량은 돈을 낸 수량이다.** 사전정산 증정 행사는 증정분이 POS 수량에 들어가고 사후정산 행사는 들어가지 않는다. 영수증에서 사전정산 증정 행사의 증정분(1+1은 2개마다 1개, 2+1은 3개마다 1개)을 구해 뺐다(src/unit_basis.py). 기록 수량은 goods_units에 남겨 이익 계산에 쓴다. 사후정산 증정 행사에서 POS에 없는 증정분은 missing_units에 둔다. 재고 소요는 기록 수량에 이것을 더한 값이다.")
table(events.group_by("arm").agg(행사=pl.len(), SKU=pl.col("item").n_unique(),
                                 실제_28일=pl.col("actual_units").mean(), 반사실_28일=pl.col("cf_units").mean(),
                                 기록_수량_28일=pl.col("goods_units").mean(),
                                 돈_낸_수량_대비_기록=pl.col("goods_units").sum() / pl.col("actual_units").sum(),
                                 돈_낸_수량_대비_재고_소요=(pl.col("goods_units") + pl.col("missing_units")).sum() / pl.col("actual_units").sum()).sort("arm"))"""),
("md", "## 2. 월별 롤링 검증 (3~11월)"),
("py", """sizes, preds = rolling_validation(design, events)
note("각 월 1일 이전에 28일 결과가 모두 끝난 행사·무행사 창만으로 학습했다(코드에서 단언). 12월 개시는 28일 관측이 끝나지 않아 제외했다.")
table(sizes)
overall = wape_table(preds)
note("1단 3개 × 2단 5개 조합의 전 구간 성능이다. 비교 기준선은 '직전 28일 × (1 + 유형 평균)'이다.")
table(overall)
reference = overall.filter(pl.col("baseline_model") == "직전 28일", pl.col("effect_model") == "유형 평균").row(0, named=True)
base_name = overall.row(0, named=True)["baseline_model"]
same_base = overall.filter(pl.col("baseline_model") == base_name)
candidates = same_base.filter(pl.col("wape_units") <= same_base["wape_units"].min() + 1.0)["effect_model"].to_list()
note(f"1단은 롤링 WAPE가 가장 낮은 '{base_name}'을 쓴다. 2단은 최저 WAPE에서 1%p 안의 후보 {candidates} 중 혜택만 바꾼 예측이 DiD 유형별 효과와 가장 덜 어긋나는 모델을 4절에서 고른다(롤링 WAPE는 실제 시행된 혜택만 평가하고, 대안 비교는 평가하지 못하기 때문).")

decision = month_start(12)
final_events = events.filter(pl.col("day") + 28 <= decision)
baseline = Baseline(design, decision)
effect = Effect(final_events)
num = lambda c: pl.col(c).cast(pl.Float64, strict=False)
b5_cost = dict(promo.filter(num("promo_cost") > 0).group_by("item").agg(num("promo_cost").median()).iter_rows())
a7_cost = dict(pl.read_csv(root / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0)
               .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6),
                       cost=pl.col("ST_CPM_AMT").str.replace_all(",", "").cast(pl.Float64, strict=False))
               .filter(pl.col("cost") > 0).group_by("item").agg(pl.col("cost").median()).iter_rows())
costs = {**a7_cost, **b5_cost}
eligible = eligible_items(design, decision)
scen = scenario_frame(design, final_events, eligible, decision, costs, regular)
all_lifts = effect.predict(scen)
did = {a: v for a, v in final_events.group_by("arm").agg(
    (pl.col("actual_units").sum() / pl.col("cf_units").sum() - 1).alias("did")).iter_rows()}
swap = pl.DataFrame([{"effect_model": m, "arm": a, "did_lift_pct": 100 * did[a],
                      "swap_median_lift_pct": float(100 * np.median(all_lifts[m][(scen["arm"] == a).to_numpy(), 0]))}
                     for m in candidates for a in DASHBOARD_ARMS]).with_columns(
    gap_pp=(pl.col("swap_median_lift_pct") - pl.col("did_lift_pct")).abs())
distortion = swap.group_by("effect_model").agg(mean_gap_pp=pl.col("gap_pp").mean()).sort("mean_gap_pp")
effect_name = distortion["effect_model"][0]
best = same_base.filter(pl.col("effect_model") == effect_name).row(0, named=True)
chosen = preds.filter(pl.col("baseline_model") == base_name, pl.col("effect_model") == effect_name)
note("후보별로 12월 1일 기준 전 상품에 혜택을 바꿔 넣었을 때의 중앙 증가율과, 학습 행사의 DiD 유형별 증가율(실제 합 ÷ 반사실 합 − 1)의 차이다.")
table(swap.sort("effect_model", "arm"), 30)
table(distortion)
note(f"선택 조합: {base_name} × {effect_name} — 롤링 수량 WAPE {best['wape_units']:.1f}% (기준선 {reference['wape_units']:.1f}%), 유형별 효과와의 평균 차이 {distortion['mean_gap_pp'][0]:.1f}%p.")
by_month = (wape_table(preds.filter(((pl.col("baseline_model") == best["baseline_model"]) & (pl.col("effect_model") == best["effect_model"]))
                                    | ((pl.col("baseline_model") == "직전 28일") & (pl.col("effect_model") == "유형 평균"))), by=["month"])
            .with_columns(model=pl.col("baseline_model") + " × " + pl.col("effect_model")).sort("month", "model"))
table(by_month.select("month", "model", "events", "wape_units", "wape_revenue", "effect_mae"), 30)
by_arm = wape_table(chosen, by=["arm"]).sort("arm")
note("선택 조합의 유형별 성능.")
table(by_arm.select("arm", "events", "wape_units", "wape_revenue", "effect_mae"))"""),
("md", "## 3. 예측구간"),
("py", """coverage = []
for m in range(4, 12):
    q = residual_quantiles(chosen.filter(pl.col("month") < m))
    t = chosen.filter(pl.col("month") == m)
    lo, hi = t["pred_units"] * np.exp(q[10]), t["pred_units"] * np.exp(q[90])
    coverage.append({"month": m, "events": t.height,
                     "p10_p90_coverage_pct": float(100 * ((t["actual_units"] >= lo) & (t["actual_units"] <= hi)).mean())})
coverage = pl.DataFrame(coverage)
quantiles = residual_quantiles(chosen)
note("각 월의 구간은 그 이전 월 롤링 잔차로만 만들었다. 대시보드 구간은 전 구간 잔차 분위수를 쓴다.")
table(coverage)
table(pl.DataFrame([{"분위": f"P{k}", "로그 잔차": v, "배수": float(np.exp(v))} for k, v in quantiles.items()]))"""),
("md", "## 4. 최종 모델과 12월 1일 기준 대안 예측"),
("py", """base = baseline.predict((i, decision) for i in eligible)[base_name]
base_of = {int(i): base[k] for k, i in enumerate(eligible)}
lift = all_lifts[effect_name]
bu = np.array([base_of[i][0] for i in scen["i"]])
br = np.array([base_of[i][1] for i in scen["i"]])
large_arms = set(final_events.select("large", "arm").unique().iter_rows())
# Recorded quantity per paid unit, by benefit: what profit multiplies the cost by (free units a pre-settled event records).
goods_per_paid = {a: float(v) for a, v in final_events.group_by("arm").agg(
    pl.col("goods_units").sum() / pl.col("actual_units").sum()).iter_rows()}
# Units that leave the shelf per paid unit (recorded + free units a post-settled event does not record): stock.
stock_per_paid = {a: float(v) for a, v in final_events.group_by("arm").agg(
    (pl.col("goods_units") + pl.col("missing_units")).sum() / pl.col("actual_units").sum()).iter_rows()}
scen = scen.with_columns(
    base_units=bu, base_revenue=br, units=bu * (1 + lift[:, 0]), revenue=br * (1 + lift[:, 1]),
    goods_units=bu * (1 + lift[:, 0]) * np.array([goods_per_paid.get(a, 1.0) for a in scen["arm"]]),
    units_p10=bu * (1 + lift[:, 0]) * np.exp(quantiles[10]), units_p80=bu * (1 + lift[:, 0]) * np.exp(quantiles[80]),
    units_p90=bu * (1 + lift[:, 0]) * np.exp(quantiles[90]),
    cost_source=pl.col("item").map_elements(lambda x: regular_source.get(x, "미상"), pl.String),
    arm_events=pl.col("arm").replace_strict(effect.arm_n, default=0),
    same_large=pl.struct("large", "arm").map_elements(lambda s: (s["large"], s["arm"]) in large_arms, pl.Boolean),
).with_columns(support=pl.when(pl.col("arm_events") < MIN_ARM_EVENTS).then(pl.lit("근거 부족"))
               .when(~pl.col("same_large")).then(pl.lit("대분류 사례 없음")).otherwise(pl.lit("모델 예측")))
note(f"12월 1일 직전 28일 기준으로 사전 조건을 충족한 상품 {len(eligible):,}개 × 혜택 {len(DASHBOARD_ARMS)}개를 예측했다. 결제할인 추가는 기존 혜택 위에 얹는 유형이라 대안 목록에서 뺐다.")
table(scen.group_by("arm").agg(상품=pl.len(), 평균_증가율=((pl.col("units") / pl.col("base_units")) - 1).mean() * 100,
                               근거=pl.col("support").mode().first()).sort("arm"))
note("이익 계산의 단위 원가는 평소 원가다. A7 원가나 사후정산 등록의 원가가 있는 상품은 기록된 최고 원가를 쓰고, 사전정산 등록만 있는 상품은 정상가 × 같은 중분류의 원가율로 채운다(src/profit.py). 모델 피처 cost_ratio는 종전대로 B5 행사원가 중앙값을 쓴다.")
table(scen.group_by("cost_source").agg(행=pl.len()))
pace, pace_validation = pace_rule(design, events, chosen, stock_per_paid)
note("**행사를 시작한 뒤 물량 다시 잡기.** 개시 뒤 1·3·7일 동안 나간 수량(증정분 포함)으로 28일 재고 소요를 다시 잡는 규칙이다. 재예측 = √(사전 예측 × 초기 판매 속도 예측)이고 물량은 그 값에 잔차의 P80 배수를 곱한다. 속도 예측은 나간 수량 ÷ 그 유형의 (k일 ÷ 28일) 판매 비율 중앙값이다. 아래는 3~9월 롤링 예측으로 비율과 배수를 정하고 10~11월 행사에 적용한 검증이다(과잉·부족은 실제 재고 소요 대비 %). 대시보드에 넣는 규칙은 3~11월 전체로 다시 맞춘다.")
table(pace_validation)"""),
("md", "## 5. 저장"),
("py", """history = chosen.join(events.select("id", "item", "day", "category", "cf_units"), on="id")
meta = {"best": {k: best[k] for k in ("baseline_model", "effect_model", "wape_units", "wape_revenue")},
        "reference": {k: reference[k] for k in ("wape_units", "wape_revenue")},
        "candidates": candidates, "swap_gap_pp": dict(distortion.iter_rows()),
        "quantiles": quantiles, "arm_events": effect.arm_n, "decision_day": str(START + __import__("datetime").timedelta(days=decision)),
        "eligible_items": int(len(eligible)), "rolling_events": int(chosen.height),
        # supplier_share: the single fallback, kept for readers that take one number (agent/payload.py, tests/parity_js.mjs)
        "supplier_shares": ARM_SHARES, "supplier_share_default": DEFAULT_SHARE, "supplier_share": DEFAULT_SHARE,
        # units are paid units; profit multiplies the cost by units × goods_per_paid[benefit]
        # stock needs units × stock_per_paid[benefit]: the free units of post-settled gifts are not in the POS
        "unit_basis": "paid", "goods_per_paid": goods_per_paid, "stock_per_paid": stock_per_paid,
        # stock re-set from the first k days of a running event (stock units; src/causal_model.py pace_rule)
        "pace_rule": pace}
outputs = {"events": events, "rolling_preds": preds, "rolling_wape": overall, "rolling_by_month": by_month,
           "rolling_by_arm": by_arm, "coverage": coverage, "scenario": scen, "history": history,
           "pace_validation": pace_validation}
for name, frame in outputs.items():
    frame.write_parquet(out / f"{name}.parquet")
(out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
table(pl.DataFrame([{"table": k, "rows": v.height} for k, v in outputs.items()]))"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (lotte .venv)", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    nb["cells"] = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in CELLS]
    nbf.write(nb, ROOT / "notebooks/08_causal_model.ipynb")


if __name__ == "__main__":
    main()
