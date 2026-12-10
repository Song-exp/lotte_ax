"use strict";

// Product × situation comparison screen. Shares helpers declared in app.js (element, table, badge, ...).
const model = window.MODEL_DATA;
const armNames = {
  none: "무행사", disc_uncond: "단품할인", disc_cond: "조건부할인", gift_1p1: "1+1", gift_2p1: "2+1",
  gift_combo: "콤보증정", gift_nm: "기타 N+M", pay: "결제할인 추가", subscription: "구독행사",
};
const supportLabels = [["모델 예측", "good"], ["대분류 사례 없음", "warn"], ["근거 부족", "warn"]];
const view = { item: null, plan: "none" };
const percent = value => value == null || !Number.isFinite(value) ? "—" : signedDecimal.format(value) + "%";
const won = value => amount(value, "revenue");
const wonSigned = value => amount(value, "revenue", true);

function numberInput(id) {
  const value = Number(byId(id).value);
  return byId(id).value === "" || !Number.isFinite(value) ? null : value;
}

function supplierShare(arm) {
  // Empty input: the benefit's own share, measured on pre-settled events (config/supplier_shares.json).
  // A typed value applies to every benefit.
  const value = numberInput("supplier-share");
  if (value != null) return Math.min(Math.max(value, 0), 100) / 100;
  return model.meta.supplier_shares?.[arm] ?? model.meta.supplier_share_default ?? 0;
}

function defaultShare() {
  // The single fallback share (%), for benefits without a measured share and for callers that need one number
  // (tests/parity_js.mjs prefills the form with it).
  return Math.round(100 * (model.meta.supplier_share ?? model.meta.supplier_share_default ?? 0));
}

function shareText() {
  const value = numberInput("supplier-share");
  if (value != null) return "모든 혜택에 입력값 " + decimal.format(Math.min(Math.max(value, 0), 100)) + "%";
  return "유형별 기본값(" + model.arms.map(arm => armNames[arm] + " " + decimal.format(100 * supplierShare(arm)) + "%").join(", ") + ")";
}

function unitPrice(item) {
  return item.price ?? (item.base[0] > 0 ? item.base[1] / item.base[0] : null);
}

function options(item) {
  // Row per alternative: units, revenue, P10, P80, P90, support code.
  const rows = [{ arm: "none", units: item.base[0], revenue: item.base[1], p10: null, p80: item.base[0], p90: null, support: null, inRange: true }];
  model.arms.forEach((arm, k) => {
    const [units, revenue, p10, p80, p90, support] = item.arms[k];
    // inRange: comparable past cases exist (propensity ≥ 2%, decision_checks A3); otherwise the value is an extrapolation.
    rows.push({ arm, units, revenue, p10, p80, p90, support, inRange: Boolean(item.range?.[k]) });
  });
  // Profit = revenue − regular unit cost × units + supplier share × benefit value (src/profit.py).
  const cost = numberInput("unit-cost");
  const price = unitPrice(item);
  const baseProfit = cost == null ? null : item.base[1] - item.base[0] * cost;
  for (const row of rows) {
    const share = row.arm === "none" ? 0 : supplierShare(row.arm);
    // Units are paid units. Cost and benefit use the recorded quantity = paid units × goods per paid unit of the
    // benefit (the free units a pre-settled gift records are goods the retailer buys; 08 meta.goods_per_paid).
    const goods = row.arm === "none" ? row.units : row.units * (model.meta.goods_per_paid?.[row.arm] ?? 1);
    row.benefit = row.arm === "none" ? 0 : price == null ? null : Math.max(goods * price - row.revenue, 0);
    row.profit = cost == null ? null : row.revenue - goods * cost + share * (row.benefit ?? 0);
    row.gain = row.profit == null ? null : row.profit - baseProfit;
    row.lift = item.base[0] > 0 ? 100 * (row.units / item.base[0] - 1) : null;
    // Stock a benefit takes at P80: paid units × units leaving the shelf per paid unit (free units included,
    // also those a post-settled gift does not record in the POS; 08 meta.stock_per_paid).
    row.stockNeed = row.p80 == null ? null
      : row.p80 * (row.arm === "none" ? 1 : model.meta.stock_per_paid?.[row.arm] ?? 1);
    const marginUnit = row.profit == null || !(row.units > 0) ? null : row.profit / row.units;   // profit per paid unit
    row.breakeven = marginUnit == null || marginUnit <= 0 || item.base[0] <= 0 || row.arm === "none"
      ? null : 100 * (baseProfit / (marginUnit * item.base[0]) - 1);
  }
  return rows;
}

function renderBaseline(item) {
  byId("baseline-detail").textContent = [item.name, item.large + " / " + item.category,
    "기준일 " + model.meta.decision_day, "기준수요 " + model.meta.best.baseline_model].join(" · ");
  const values = [
    ["무행사 예상 판매", amount(item.base[0], "units")],
    ["무행사 예상 매출", won(item.base[1])],
    ["직전 4주 판매(주별)", item.weeks.map(w => number.format(w)).join(" · ")],
  ];
  byId("baseline-kpis").replaceChildren(...values.map(([label, value]) => {
    const card = element("div", null, "kpi");
    card.append(element("div", label, "kpi-label"), element("strong", value));
    return card;
  }));
}

function renderOptions(item, rows) {
  const current = rows.find(row => row.arm === view.plan);
  byId("options-detail").textContent = "현재안 " + armNames[view.plan] + " · 첫 28일 예상 · 효과 모델 " + model.meta.best.effect_model;
  const chartRows = rows.filter(row => row.arm !== "none");
  const values = chartRows.flatMap(row => [row.units - item.base[0], (row.p10 ?? row.units) - item.base[0], (row.p90 ?? row.units) - item.base[0]]);
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const span = max - min || 1;
  const left = value => String(100 * (value - min) / span) + "%";
  byId("options-chart").replaceChildren(...chartRows.map(row => {
    const line = element("div", null, "chart-row");
    const plot = element("div", null, "chart-plot");
    plot.setAttribute("aria-hidden", "true");
    const gain = row.units - item.base[0];
    const zero = element("div", null, "chart-zero");
    zero.style.left = left(0);
    const bar = element("div", null, gain < 0 ? "chart-bar negative" : "chart-bar");
    bar.style.left = left(Math.min(gain, 0));
    bar.style.width = String(100 * Math.abs(gain) / span) + "%";
    const range = element("div", null, "chart-range");
    range.style.left = left(row.p10 - item.base[0]);
    range.style.width = String(100 * (row.p90 - row.p10) / span) + "%";
    plot.append(zero, bar, range);
    line.append(element("div", armNames[row.arm], "chart-label"), plot, element("div", amount(gain, "units", true), "chart-value"));
    return line;
  }));
  table("options-table", ["혜택", "예상 판매", "P10–P90", "예상 매출", "증분 매출총이익", "현재안 대비 판매", "현재안 대비 예상 이익 차이", "근거", "비교 범위"],
    rows.map(row => [
      armNames[row.arm] + (row.arm === view.plan ? " (현재안)" : ""), amount(row.units, "units"),
      row.p10 == null ? "—" : number.format(row.p10) + " ~ " + number.format(row.p90),
      won(row.revenue), row.gain == null ? "원가 입력 필요" : wonSigned(row.gain),
      amount(row.units - current.units, "units", true),
      row.gain == null || current.gain == null ? "—" : wonSigned(row.gain - current.gain),
      row.support == null ? badge("기준", null) : supportBadge(row),
      row.arm === "none" ? "—" : row.inRange ? badge("범위 안", "good") : badge("참고(외삽)", "warn"),
    ]), [1, 2, 3, 4, 5, 6]);
  byId("options-note").textContent = rankingNote(item, rows) + " 예상 판매는 돈을 낸 수량입니다(증정분 제외)."
    + " 증분 매출총이익 = 증분 매출 − 증분 수량(증정분 포함) × 평소 원가 + 협력사 분담률 × 혜택액."
    + " 원가 출처: " + (item.cost != null ? item.costSource : "미상 → 정상가의 70%로 가정")
    + ". 협력사 분담률: " + shareText() + ". 유형별 기본값은 사전정산 행사에서 잰 값(원가 인하액 ÷ 혜택액)이고, 사후정산 보전액은 자료에 없습니다."
    + " 구간은 롤링 검증 잔차의 P10·P90입니다. 금액은 현재안 대비 예상 차이이며 이익 개선을 보장하지 않습니다."
    + sensitivityNote(model.arms);
}

function supportBadge(row) {
  // "소수 상품에 민감": one item moves this benefit's overall lift by more than a fifth (07 influence check).
  const [label, tone] = supportLabels[row.support];
  return model.influence?.[row.arm]?.sensitive ? badge(label + " · 소수 상품에 민감", "warn") : badge(label, tone);
}

function sensitivityNote(arms) {
  const few = arms.filter(arm => model.influence?.[arm]?.sensitive);
  if (!few.length) return "";
  return " " + few.map(arm => armNames[arm] + "(상위 5개 상품이 증분의 " + decimal.format(model.influence[arm].top5_share_pct) + "%)").join(", ")
    + "의 유형 평균 효과는 소수 상품에 민감합니다.";
}

function rankingNote(item, rows) {
  // Rank only benefits with comparable past cases; say "uncertain" when the A1 gap interval covers 0.
  const ranked = rows.filter(row => row.arm !== "none" && row.gain != null && row.support === 0 && row.inRange)
    .sort((a, b) => b.gain - a.gain);
  const outside = rows.filter(row => row.arm !== "none" && !row.inRange).map(row => armNames[row.arm]);
  const tail = outside.length ? " 비교 사례가 없어 순위에서 뺀 혜택(참고): " + outside.join(", ") + "." : "";
  if (!ranked.length) return "비교 가능 범위 안의 근거 있는 대안이 없습니다. 각 혜택 값은 참고로만 보세요." + tail;
  if (ranked.length === 1) return "비교 가능 범위 안 대안이 " + armNames[ranked[0].arm] + " 하나뿐이라 대안 비교 근거가 없습니다." + tail;
  const [top, next] = ranked;
  let text = "비교 가능 범위 안 1순위 " + armNames[top.arm] + " (" + wonSigned(top.gain) + "), 2순위 " + armNames[next.arm]
    + ", 차이 " + wonSigned(top.gain - next.gain) + ".";
  const d = item.decision;  // [best, second, P(best), gap low, gap high, candidates] at the default unit cost and share
  if (d && d[0] === top.arm && d[1] === next.arm && numberInput("unit-cost") === item.cost
      && numberInput("supplier-share") == null) {
    text += " 재학습 100회 중 1순위 유지 " + decimal.format(100 * d[2]) + "%, 1·2순위 차이 95% 구간 " + wonSigned(d[3]) + " ~ " + wonSigned(d[4])
      + (d[3] <= 0 ? " → 차이 불확실, 두 안을 함께 검토하세요." : ".")
      + " (모델 재학습 기준입니다. 계층적 축소로 계산하면 1순위가 달라지는 상품이 있습니다.)";
  } else {
    text += " (안정성 수치는 기본 원가·기본 분담률로 계산한 순위에만 있어 표시하지 않습니다.)";
  }
  return text + tail;
}

function renderLimits(item, rows) {
  const stock = numberInput("stock");
  const budget = numberInput("budget");
  table("limits-table", ["혜택", "P80 재고 소요", "재고 부족량", "정상가 환산 혜택액", "예산 초과액", "예상 증가율", "손익분기 증가율", "판정"],
    rows.filter(row => row.arm !== "none").map(row => {
      const short = stock == null || row.stockNeed == null ? null : Math.max(row.stockNeed - stock, 0);
      const over = budget == null || row.benefit == null ? null : Math.max(row.benefit - budget, 0);
      const flags = [];
      if (short > 0) flags.push("재고");
      if (over > 0) flags.push("예산");
      if (row.breakeven == null || row.lift < row.breakeven) flags.push("손익");
      return [armNames[row.arm], amount(row.stockNeed, "units"), short == null ? "—" : amount(short, "units"),
        row.benefit == null ? "—" : won(row.benefit), over == null ? "—" : won(over), percent(row.lift),
        row.breakeven == null ? "이익 불가" : percent(row.breakeven),
        flags.length ? badge(flags.join("·") + " 미충족", "warn") : badge("충족", "good")];
    }), [1, 2, 3, 4, 5, 6]);
}

function renderPace(item, rows) {
  // Stock re-set of the running benefit (현재안) from what went out in its first k days, in stock units (free units
  // included). blend = √(pre-onset forecast × pace forecast), stock = blend × P80 multiple (meta.pace_rule, 08).
  const rule = model.meta.pace_rule;
  const day = byId("pace-day").value;
  const sold = numberInput("pace-sold");
  const stock = numberInput("stock");
  const row = rows.find(r => r.arm === view.plan);
  const check = rule?.validation;
  const tail = !check?.["0"] || !check?.[day] ? ""
    : " 10~11월 행사 " + number.format(check[day].events) + "건 검증에서 과잉은 실제 소요의 " + decimal.format(check["0"].over_pct) + "% → "
      + decimal.format(check[day].over_pct) + "%, 부족이 난 행사는 " + decimal.format(check["0"].short_events_pct) + "% → "
      + decimal.format(check[day].short_events_pct) + "%였습니다.";
  if (!rule || sold == null || view.plan === "none" || !(row?.units > 0)) {
    byId("pace-table").replaceChildren();
    byId("pace-note").textContent = !rule ? "" : "행사를 시작한 뒤에는 현재안을 그 혜택으로 두고 개시 뒤 " + rule.days.join("·")
      + "일 동안 나간 수량(증정분 포함)을 넣으면 28일 재고 소요를 다시 잡습니다." + tail;
    return;
  }
  const perPaid = model.meta.stock_per_paid?.[row.arm] ?? 1;
  const share = rule.share[day][row.arm] ?? rule.share[day].pooled;
  const pre = row.units * perPaid;
  const pace = sold / share;
  const blend = Math.sqrt(pre * pace);
  const lines = [["개시 전 예측", pre, row.stockNeed],
    [day + "일 판매 속도만", pace, null],
    [day + "일 뒤 다시 잡은 값(사전 예측 × 속도의 기하평균)", blend * rule.multiple[day]["50"], blend * rule.multiple[day]["80"]]];
  table("pace-table", [armNames[row.arm] + " (현재안)", "28일 재고 소요", "P80", "재고 부족량"],
    lines.map(([label, middle, p80]) => [label, amount(middle, "units"), p80 == null ? "—" : amount(p80, "units"),
      p80 == null || stock == null ? "—" : amount(Math.max(p80 - stock, 0), "units")]), [1, 2, 3]);
  byId("pace-note").textContent = "개시 뒤 " + day + "일 동안 " + number.format(sold) + "개가 나갔습니다. 이 유형은 28일 수량의 "
    + decimal.format(100 * share) + "%(중앙)가 이때까지 나갑니다. 속도만으로 잡으면 낮게 나오는 경향이 있어 사전 예측과 평균합니다." + tail;
}

function renderBasis(item) {
  const history = model.history[item.id] ?? [];
  byId("basis-detail").textContent = "이 상품의 2025년 분석 행사 " + history.length + "건 · 예측은 그 달 이전 데이터만 쓴 롤링 예측";
  table("basis-table", ["개시일", "혜택", "실제 판매", "DiD 무행사 추정", "실제 효과", "롤링 예측", "예측 오차"],
    history.map(([start, arm, actual, cf, pred]) => [start, armNames[arm] ?? arm, amount(actual, "units"), amount(cf, "units"),
      amount(actual - cf, "units", true), amount(pred, "units"),
      actual > 0 ? signedDecimal.format(100 * (pred / actual - 1)) + "%" : "—"]), [2, 3, 4, 5, 6]);
  const arms = model.validation.byArm.filter(row => model.arms.includes(row.arm));
  byId("basis-note").textContent = "유형별 롤링 WAPE: " + arms.map(row => armNames[row.arm] + " " + decimal.format(row.wape_units) + "%").join(" · ")
    + ". 같은 상품 행사가 없으면 같은 중분류·대분류 행사로 학습한 모델 값입니다.";
}

function renderCompare() {
  const item = model.items.find(row => row.id === byId("item-select").value);
  if (!item) return;
  if (view.item !== item.id) {
    view.item = item.id;
    const price = unitPrice(item);
    byId("unit-cost").value = item.cost ?? (price ? Math.round(price * .7) : "");
    byId("stock").value = Math.round(item.base[0] * 1.3);
    byId("budget").value = price ? Math.round(item.base[1] * .15) : "";
  }
  view.plan = byId("current-plan").value;
  const rows = options(item);
  renderBaseline(item);
  renderOptions(item, rows);
  renderLimits(item, rows);
  renderPace(item, rows);
  renderBasis(item);
}

function renderItemOptions() {
  const category = byId("item-category").value;
  const query = byId("item-search").value.trim();
  const matches = model.items.filter(item => (category === "전체" || item.category === category)
    && (!query || item.name.includes(query))).sort((a, b) => b.base[0] - a.base[0]).slice(0, 300);
  setOptions(byId("item-select"), matches.map(item => [item.id, item.name + " · " + item.category]), view.item);
  renderCompare();
}

function renderModel() {
  const meta = model.meta;
  const values = [
    ["선택 모델", meta.best.baseline_model + " × " + meta.best.effect_model],
    ["롤링 판매수량 WAPE", decimal.format(meta.best.wape_units) + "% (기준선 " + decimal.format(meta.reference.wape_units) + "%)"],
    ["롤링 검증 행사", number.format(meta.rolling_events) + "건 · 3~11월"],
  ];
  byId("model-kpis").replaceChildren(...values.map(([label, value]) => {
    const card = element("div", null, "kpi");
    card.append(element("div", label, "kpi-label"), element("strong", value));
    return card;
  }));
  const months = [...new Set(model.validation.byMonth.map(row => row.month))];
  const coverage = new Map(model.validation.coverage.map(row => [row.month, row.p10_p90_coverage_pct]));
  const pick = (month, chosen) => model.validation.byMonth.find(row => row.month === month
    && (chosen ? !row.model.endsWith("유형 평균") : row.model.endsWith("유형 평균")));
  table("model-month", ["개시 월", "행사", "선택 모델", "기준선", "P10–P90 포함률"],
    months.map(month => [month + "월", number.format(pick(month, true).events), decimal.format(pick(month, true).wape_units) + "%",
      decimal.format(pick(month, false).wape_units) + "%", coverage.has(month) ? decimal.format(coverage.get(month)) + "%" : "—"]), [1, 2, 3, 4]);
  const swap = Object.fromEntries(model.arms.map((arm, k) => {
    const lifts = model.items.map(item => item.base[0] > 0 ? 100 * (item.arms[k][0] / item.base[0] - 1) : null)
      .filter(v => v != null).sort((a, b) => a - b);
    return [arm, lifts[Math.floor(lifts.length / 2)]];
  }));
  table("model-arm", ["혜택", "학습 행사", "롤링 WAPE", "DiD 증가율", "대안 예측 중앙 증가율"],
    model.validation.byArm.map(row => [armNames[row.arm] ?? row.arm, number.format(meta.arm_events[row.arm] ?? 0),
      decimal.format(row.wape_units) + "%", percent(model.didLift[row.arm]?.[0]), percent(swap[row.arm])]), [1, 2, 3, 4]);
  byId("model-note").textContent = "후보 " + meta.candidates.join(", ") + " 가운데 롤링 WAPE가 최저치에서 1%p 안이고 혜택만 바꾼 예측이 DiD 유형별 효과와 가장 가까운 모델을 골랐습니다(평균 차이 "
    + decimal.format(meta.swap_gap_pp[meta.best.effect_model]) + "%p). 11월은 빼빼로데이 등 시기 효과로 모든 모델의 오차가 큽니다.";
}

function setMode(mode) {
  byId("store-view").hidden = mode !== "store";
  byId("store-controls").hidden = mode !== "store";
  byId("home-view").hidden = mode !== "home";
  byId("home-controls").hidden = mode !== "home";
  byId("compare-source").textContent = mode === "store" ? "2025 POS 실측 기반 모델" : "사용자 입력 가정";
  byId("compare-source").classList.toggle("scenario-label", mode === "home");
}

function initCompare() {
  if (!model?.items?.length) {
    byId("store-view").replaceChildren(element("p", "모델 예측을 불러오지 못했습니다.", "notice"));
    return;
  }
  const categories = [...new Set(model.items.map(item => item.category))].sort((a, b) => a.localeCompare(b, "ko"));
  setOptions(byId("item-category"), [["전체", "전체 중분류"], ...categories.map(c => [c, c])], "전체");
  setOptions(byId("current-plan"), [["none", "무행사"], ...model.arms.map(arm => [arm, armNames[arm]])], "none");
  byId("supplier-share").value = "";
  byId("item-category").addEventListener("change", renderItemOptions);
  byId("item-search").addEventListener("input", renderItemOptions);
  for (const id of ["item-select", "current-plan", "pace-day", "stock", "budget", "unit-cost", "supplier-share", "pace-sold"]) {
    byId(id).addEventListener(id.endsWith("select") || id === "current-plan" || id === "pace-day" ? "change" : "input", renderCompare);
  }
  for (const radio of document.querySelectorAll('input[name="mode"]')) {
    radio.addEventListener("change", event => setMode(event.target.value));
  }
  byId("home-sensitivity").textContent = sensitivityNote(["pay", "gift_combo"]);
  // Home-shopping defaults come from the mapped convenience-store DiD lifts (still labelled as assumptions).
  const form = byId("scenario-form");
  const card = model.didLift.pay?.[0];
  const gift = model.didLift.gift_combo?.[0];
  if (card != null && gift != null) {
    for (const [name, value] of [["cardLift", card], ["giftLift", gift], ["combinedLift", card + gift]]) {
      const input = form.elements[name];
      input.defaultValue = input.value = String(Math.round(value * 10) / 10);
    }
    renderScenario();
  }
  // Open on the best-selling item that has past events, so the evidence section is not empty.
  const first = [...model.items].sort((a, b) => b.base[0] - a.base[0]).find(item => model.history[item.id]?.length);
  if (first) view.item = first.id;
  renderItemOptions();
  view.item = null;
  renderCompare();
  renderModel();
  setMode("store");
}

initCompare();
