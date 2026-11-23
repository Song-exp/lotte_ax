"""Write notebooks/07_homeshop_proxy_experiments.ipynb (cells only; run with jupyter nbconvert --execute)."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
("md", """# 07. 홈쇼핑 대응 실험

홈쇼핑 MD 페인포인트를 세븐일레븐 전체 POS·B5·A7·B3로 바꿔 실험한다. 설계: [홈쇼핑 대응실험 설계](../docs/홈쇼핑_대응실험_설계.md). 대조군 규칙과 추정은 06과 같고, 실험별 유형·축·결과 패널만 바꾼다. 하위 축 결과는 **탐색**이다."""),
("md", "## 1. 전체 데이터와 실험 세팅"),
("py", """from html import escape
from datetime import timedelta
from pathlib import Path
import json, os, sys

root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "promo_types.py").exists())
sys.path.insert(0, str(root))
out = root / "data" / "processed" / "proxy_experiments"
out.mkdir(parents=True, exist_ok=True)

import numpy as np
import polars as pl
from IPython.display import HTML, Markdown, display

from src.causal_experiment import (MAIN_ARMS, START, TRAIN_STOP, HOLDOUT_STOP, estimate, grouped_indices,
                                   read_daily, summarize)
from src.causal_experiment_checks import pretrend_tests, sample_flow
from src.causal_pos_panel import build_pos_panel
from src.pos_extended_panel import build_extended_panel
from src.proxy_experiments import (ARM_NAMES, PROXY_ARMS, build_design, category_total_panel, day_mask_panel,
                                   event_attributes, zero_fill)
from src.proxy_estimates import (axis_groups, category_groups, error_decomposition, event_forecasts,
                                 horizon_experiment, influence_summary, interval_experiment, new_item_experiment, online_share,
                                 pace_experiment, paid_units_summary, profit_summary, ratio_summary)
from src.profit import SHARES, regular_costs
from src.unit_basis import recorded_free_units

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
ext_paths, ext = build_extended_panel(root)
config = json.loads((root / "config/promo_control_categories.json").read_text(encoding="utf-8"))
items, promo, design, promo_audit = build_design(root, paths, config)
panel = design.panel
codes = items["item"].to_list()
rule = {"control_scope": "other_category", "profile_matching": True}
matches, audit = design.matches(arm_set=PROXY_ARMS, **rule)
attrs, rival_cuts = event_attributes(design, promo, matches)
raw = manifest["raw"]
assert np.allclose(np.nansum(panel.values, axis=(0, 1)), [raw["units"], raw["revenue"]], atol=.1)
for r in matches:
    assert (design.large_category[r["controls"]] == design.large_category[r["i"]]).all()
    assert (design.category[r["controls"]] != design.category[r["i"]]).all()
note("POS 전 행·전 점포(1월 정보 부족 점포 포함)·전 SKU를 썼다. 분석 패널 합계는 원본 순수량·순매출과 같다.")
table(pl.DataFrame([{"POS 행": raw["rows"], "점포": raw["stores"], "SKU": items.height,
                     "B3 연결 POS 행": sum(q["online_rows"] for q in ext["quarterly"]), "사용 행사": len(matches)}]))
note("행사마다 처음 걸린 제외 사유를 한 번만 기록했다.")
table(audit.group_by("arm", "reason").len().pivot(on="reason", index="arm", values="len").fill_null(0).sort("arm"), 20)"""),
("md", "## 2. 새 혜택 유형 (E1 콤보증정 · E2 기타 N+M · E3 구독)"),
("py", """full = estimate(panel, matches, design.category)
whole = summarize(full, grouped_indices(full.events), period_names=["first_28"], arm_set=PROXY_ARMS)
pre = pretrend_tests(full).select("arm", "outcome", "joint_pretrend_p")
def flag(frame):
    return (frame.join(pre, on=["arm", "outcome"], how="left")
            .with_columns(ci_excludes_zero=(pl.col("low") > 0) | (pl.col("high") < 0))
            .with_columns(recommendation_ready=(pl.col("supported") & pl.col("ci_excludes_zero")
                                                & (pl.col("joint_pretrend_p") >= .05)).fill_null(False)))
whole = flag(whole)
note("06과 같은 대조군 규칙으로 전체 데이터에서 다시 추정했다. 새 유형은 06에서 제외됐던 등록을 별도 유형으로 분류한 것이다. 추천 근거는 지원 기준 충족, 95% 구간이 0을 벗어남, 사전추세 p≥0.05일 때만 붙인다.")
table(whole.select("arm", "outcome", "events", "treated_skus", "control_skus", "baseline", "effect", "low", "high",
                   "lift_pct", "joint_pretrend_p", "recommendation_ready").sort("outcome", "arm"))
free = recorded_free_units(root, promo, matches, dict(zip(attrs["id"], attrs["settle"])))
paid_units = paid_units_summary(full, free, grouped_indices(full.events)).filter(pl.col("axis") == "전체")
note("**돈 낸 수량 기준.** 위 표의 수량은 POS에 기록된 수량이다. 사전정산 증정 행사는 증정분이 수량에 들어가고(1+1은 2개가 반값씩 찍힌다) 사후정산 행사는 들어가지 않아 두 기준이 섞여 있다. 사전정산 증정 행사의 증정분을 영수증에서 구해 뺀 값이 돈 낸 수량이다. 반사실은 그대로다. 08의 수량 라벨과 홈쇼핑 전이 대응표는 이 기준을 쓴다.")
table(paid_units.select("arm", "events", "free_units", "recorded_lift_pct", "effect", "low", "high", "lift_pct",
                        "lift_low_pct", "lift_high_pct").sort("lift_pct", descending=True))
influence = influence_summary(full)
note("**소수 상품에 대한 민감도.** 유형마다 상품을 하나씩 빼고 수량 증가율을 다시 계산했다. 한 상품을 뺐을 때 증가율이 5분의 1 넘게 바뀌면 '소수 상품에 민감'으로 표시한다. top5_share_pct는 증분이 큰 상품 다섯 개가 유형 증분에서 차지하는 몫이다. 대시보드와 근거 카드는 이 표시를 함께 보여 준다.")
table(influence.sort("max_relative_change_pct", descending=True))"""),
("md", "## 3. 행사 조건과 시기 축 (E3 · E5 · E11 · E12 · R2)"),
("py", """axis_specs = [("E3", "sub", "조건 유형", ["disc_cond"]),
              ("E5", "settle", "정산방식(기술)", ["gift_2p1", "gift_1p1", "disc_cond"]),
              ("E11", "rival_band", "경쟁 행사 강도", None),
              ("E12", "festival", "명절 포함", None),
              ("R2", "order_band", "2025년 행사 차수", None)]
axis_tables = []
for key, column, label, arms in axis_specs:
    t = summarize(full, axis_groups(full, attrs, column, label, arms=arms), period_names=["first_28"], arm_set=PROXY_ARMS)
    axis_tables.append(flag(t).with_columns(pl.lit(key).alias("experiment")))
axes = pl.concat(axis_tables)
note(f"축은 개시 시점에 알 수 있는 값이다. 경쟁 강도 경계는 같은 중분류 동시 행사 SKU {rival_cuts[0]:.0f}·{rival_cuts[1]:.0f}개다. 정산방식은 행사 설계와 함께 정해져 원인 해석을 하지 않는다.")
for key in ("E3", "E5", "E11", "E12", "R2"):
    table(axes.filter(pl.col("experiment") == key, pl.col("outcome") == "units", pl.col("supported"))
          .select("arm", "axis", "context", "events", "treated_skus", "effect", "low", "high", "lift_pct").sort("arm", "context"))"""),
("md", "## 4. 평소 원가 기준 증분 이익 (E4)"),
("py", """regular, regular_source = regular_costs(root, promo)
profit = pl.concat([
    *(profit_summary(full, attrs, grouped_indices(full.events), regular, share).with_columns(pl.lit("E4").alias("experiment"))
      for share in SHARES),
    profit_summary(full, attrs, axis_groups(full, attrs, "settle", "정산방식(기술)",
                                            arms=["gift_2p1", "gift_1p1", "disc_cond"]), regular).with_columns(pl.lit("E4").alias("experiment")),
])
note("증분 매출총이익 = 증분 순매출 − 증분 순판매수량 × 평소 원가 + 협력사 분담률 × 혜택액. 평소 원가는 A7 원가나 사후정산 등록의 원가가 있는 상품은 기록된 최고 원가이고, 사전정산 등록만 있는 상품은 기록된 원가가 이미 인하된 값이라 정상가 × 같은 중분류의 원가율로 채운다. 혜택액은 정상가로 환산한 할인·무료 증정분이다. 협력사 분담률은 사전정산 행사에서 잰 유형별 값(config/supplier_shares.json)을 기본으로 쓰고, 일괄 0%·50%를 함께 냈다.")
table(pl.DataFrame({"cost_source": [regular_source.get(r["item"], "미상") for r in full.events], "arm": [r["arm"] for r in full.events]})
      .group_by("cost_source").agg(events=pl.len()).sort("events", descending=True))
profit_whole = profit.filter(pl.col("axis") == "전체")
table(profit_whole.pivot(on="share_basis", index=["arm", "events", "revenue_effect", "benefit_value", "median_cost", "median_promo_cost"],
                  values="gross_profit_effect").sort("arm"))
note("유형별 분담률에서의 증분 매출총이익과 95% 구간이다.")
table(profit_whole.filter(pl.col("share_basis") == "유형별").select("arm", "events", "supplier_share", "units_effect", "revenue_effect",
                                                                 "gross_profit_effect", "low", "high").sort("gross_profit_effect", descending=True))
table(profit.filter(pl.col("axis") != "전체").select("arm", "context", "events", "supplier_share", "revenue_effect", "benefit_value", "gross_profit_effect", "low", "high"))"""),
("md", "## 5. 같은 행사를 다른 결과로 보기 (E6 · E7 · E8 · E9 · E10 · R3)"),
("py", """weekend = np.array([(START + timedelta(days=d)).weekday() >= 5 for d in range(panel.values.shape[1])])
panel_results = []
def run(key, label, p, groups=None, n_boot=199):
    eff = estimate(p, matches, design.category, n_boot=n_boot)
    g = groups(eff) if groups else {(a, label, "전체"): ids for (a, _, _), ids in grouped_indices(eff.events).items()}
    panel_results.append(flag(summarize(eff, g, period_names=["first_28"], arm_set=PROXY_ARMS))
                         .with_columns(pl.lit(key).alias("experiment")))
    return eff

run("E7", "주말 판매", day_mask_panel(panel, weekend))
run("E7", "주중 판매", day_mask_panel(panel, ~weekend))
for slot, hours in enumerate(["06–10시", "11–15시", "16–21시", "22–05시"]):
    run("E8", f"중분류 × {hours}", read_daily(paths, items, slot=slot), lambda e, h=hours: category_groups(e, f"중분류 × {h}"))
receipts = run("E9", "구매 영수증 수", read_daily(ext_paths, items, columns=("receipts", "revenue")))
basket = run("E10", "동반 상품 매출", read_daily(ext_paths, items, columns=("basket_other_revenue", "revenue")))
run("R3", "같은 중분류 다른 상품 판매", category_total_panel(panel, design.category))
effects_panels = pl.concat(panel_results)
per_receipt = ratio_summary(basket, receipts, grouped_indices(basket.events))
online = online_share(matches, zero_fill(read_daily(ext_paths, items, where=pl.col("online")), panel), panel)
note("결과만 바꾸고 실험군·대조군·가중치는 같다. 주말·주중은 나머지 요일을 0으로 둔 패널이다. E9·E10의 첫 열은 영수증 수·동반 매출이며 둘째 열(매출)은 참고용이다.")
for key in ("E7", "E9", "E10", "R3"):
    table(effects_panels.filter(pl.col("experiment") == key, pl.col("outcome") == "units")
          .select("arm", "axis", "events", "baseline", "effect", "low", "high", "lift_pct").sort("axis", "arm"))
note("E10b: 행사 상품이 든 영수증 1장당 다른 상품 매출. 실제/반사실 비율이라 점추정만 낸다.")
table(per_receipt)
note("E6(기술): B3로 연결된 온라인 주문 비중. 온라인 판매가 전체의 0.2%라 SKU 단위 효과 대신 합산 비중 변화만 본다.")
table(online)
note("E8: 중분류 × 시간대 증분 비율(지원 기준 충족 셀, 수량).")
table(effects_panels.filter(pl.col("experiment") == "E8", pl.col("outcome") == "units", pl.col("supported"))
      .select("arm", "axis", "context", "events", "lift_pct", "low", "high").sort("lift_pct", descending=True), 25)"""),
("md", "## 6. 판매 전·진행 중 예측 (P2 · P3 · P4 · R1)"),
("py", """horizon, models = horizon_experiment(design)
note("10~11월 무행사 창의 28일 판매를 개시 0·7·14·21일 전 정보로 예측했다. 각 시점 모형은 9월 이전 창으로만 학습했다.")
table(horizon.sort("outcome", "model", "horizon"))

train_matches, _ = design.matches(cutoff=TRAIN_STOP, arm_set=PROXY_ARMS, **rule)
train_effects = estimate(panel, train_matches, design.category, n_boot=0)
train_table = summarize(train_effects, grouped_indices(train_effects.events), period_names=["first_28"], arm_set=PROXY_ARMS)
train_events = [r for r in train_matches if r["arm"] in MAIN_ARMS]
test_events = [r for r in matches if TRAIN_STOP <= r["day"] < HOLDOUT_STOP and r["arm"] in MAIN_ARMS]
_, train_pred, train_actual = event_forecasts(design, models[0], train_table, train_events)
test_base, test_pred, test_actual = event_forecasts(design, models[0], train_table, test_events)
interval, quantiles = interval_experiment(train_pred[:, 0], train_actual[:, 0], test_pred[:, 0], test_actual[:, 0])
note(f"개시 전 예측 = 무행사 예측모형 × (1 + 학습 행사 유형 평균 증가율). 9월 이전 행사 {len(train_events)}건의 로그 잔차 분위수로 10~11월 행사 {len(test_events)}건의 구간을 만들었다.")
table(interval)
pace = pace_experiment(design, train_events, test_events, test_pred[:, 0])
note("개시 후 k일 누적 판매 ÷ 학습 행사의 (k일/28일) 판매 비율 중앙값. 유형별 학습 행사가 20건 미만이면 전체 중앙값을 쓴다.")
table(pace)
position = {r["id"]: k for k, r in enumerate(full.events)}
keep = [k for k, r in enumerate(test_events) if r["id"] in position]
cf = np.array([full.counterfactual[position[test_events[k]["id"]], 4:8].sum(axis=0) for k in keep])
decomposition = error_decomposition(test_base[keep], test_pred[keep], test_actual[keep], cf)
note("예측 오차 = (무행사 예측 − DiD 반사실) + (예측 증가분 − 실현 DiD 효과). 두 부분 합의 절대값이 전체 WAPE다.")
table(decomposition)"""),
("md", "## 7. 신상품 첫 28일 기준수요 (P1)"),
("py", """new_items, launch, goal, new_frame = new_item_experiment(design, root, codes)
note("A7에 등록되고 2~10월에 POS 첫 판매가 있는 신상품이다. 2~8월 출시로 학습하고 9~10월 출시로 평가했다.")
table(new_items)
note("출시 ±7일 안의 출시 행사 여부별 첫 28일 판매와 최대 판매 점포 수(기술).")
table(launch)
note("A7 목표 도입률과 실제 첫 28일 최대 판매 점포 수의 순위상관.")
table(goal)"""),
("md", "## 8. 저장"),
("py", """effect_rows = pl.concat([whole.with_columns(pl.lit("E1–E3").alias("experiment")), axes, effects_panels], how="diagonal_relaxed")
outputs = {"effects": effect_rows, "paid_units": paid_units, "influence": influence, "profit": profit, "per_receipt": per_receipt, "online_share": online,
           "horizon": horizon, "interval": interval, "pace": pace, "decomposition": decomposition,
           "new_items": new_items, "new_item_launch": launch, "event_attributes": attrs,
           "eligibility_flow": sample_flow(audit)}
for name, frame in outputs.items():
    frame.write_parquet(out / f"{name}.parquet")
note("실험별 결과를 저장했다. 아래는 결과 행 수다.")
table(pl.DataFrame([{"table": k, "rows": v.height} for k, v in outputs.items()]))"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (lotte .venv)", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    nb["cells"] = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in CELLS]
    nbf.write(nb, ROOT / "notebooks/07_homeshop_proxy_experiments.ipynb")


if __name__ == "__main__":
    main()
