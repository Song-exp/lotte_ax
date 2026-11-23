"use strict";

const data = window.PROMO_DATA;
const arms = [
  ["gift_1p1", "1+1"],
  ["gift_2p1", "2+1"],
  ["disc_uncond", "단품할인"],
  ["disc_cond", "조건부할인"],
  ["pay", "결제할인 추가"],
];
const dimensions = [
  "전체", "중분류", "기준 판매 규모", "중분류 × 기준 판매", "정상가",
  "공휴일", "등록 할인율", "기저 행사", "점포 규모", "시간대", "점포 규모 × 시간대",
];
const labels = new Map(arms);
const state = { axis: "전체", context: "전체", outcome: "units", detailArm: null };
const byId = id => document.getElementById(id);
const number = new Intl.NumberFormat("ko-KR", { maximumFractionDigits: 0 });
const decimal = new Intl.NumberFormat("ko-KR", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const signed = new Intl.NumberFormat("ko-KR", { maximumFractionDigits: 0, signDisplay: "exceptZero" });
const signedDecimal = new Intl.NumberFormat("ko-KR", {
  maximumFractionDigits: 1, minimumFractionDigits: 1, signDisplay: "exceptZero",
});

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== null && text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function amount(value, outcome, showSign = false) {
  if (value === null || value === undefined) return "—";
  if (outcome === "revenue") {
    return (showSign ? signedDecimal : decimal).format(value / 10_000) + "만 원";
  }
  return (showSign ? signed : number).format(value) + "개";
}

function table(target, headers, rows, numeric = []) {
  const output = element("table");
  const header = output.createTHead().insertRow();
  headers.forEach((label, index) => {
    const th = element("th", label, numeric.includes(index) ? "numeric" : null);
    th.scope = "col";
    header.append(th);
  });
  const body = output.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((value, index) => {
      const cell = tr.insertCell();
      if (numeric.includes(index)) cell.className = "numeric";
      cell.append(value instanceof Node ? value : String(value ?? "—"));
    });
  }
  byId(target).replaceChildren(output);
}

function setOptions(select, values, preferred) {
  select.replaceChildren(...values.map(([value, label]) => {
    const option = element("option", label);
    option.value = value;
    return option;
  }));
  if (values.some(([value]) => value === preferred)) select.value = preferred;
}

function badge(label, type) {
  return element("span", label, ["status", type].filter(Boolean).join(" "));
}

function diagnostic(row) {
  if (!row) return badge("추정 없음");
  if (!row.supported) return badge("표본 부족", "warn");
  // 07 influence check: one item moves this benefit's overall lift by more than a fifth.
  const few = row.axis === "전체" && data.influence?.[row.arm]?.sensitive ? " · 소수 상품에 민감" : "";
  if (row.recommendation_ready) return badge("진단 통과" + few, few ? "warn" : "good");
  return badge((row.diagnosis === "진단 미완료" ? "진단 미완료" : "보류 · " + row.diagnosis) + few, "warn");
}

function metricLabel(value) {
  return value === "units" ? "순판매수량" : "순매출";
}

function getEffect(arm, outcome) {
  return data.effects.find(row => row.axis === state.axis && row.context === state.context
    && row.outcome === outcome && row.arm === arm);
}

function switchView(view, focus = true) {
  for (const name of ["compare", "model", "effects", "evidence", "proxy"]) {
    byId(name).hidden = name !== view;
    const button = document.querySelector('[data-view="' + name + '"]');
    if (name === view) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  if (view === "evidence") renderDiagnostics();
  if (focus) {
    byId(view + "-title").focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
}

function overview() {
  const supported = arms.filter(([arm]) => ["units", "revenue"].every(outcome =>
    data.effects.find(row => row.axis === "전체" && row.arm === arm && row.outcome === outcome)?.recommendation_ready
  )).length;
  const values = [
    ["전체 분석 행사", number.format(data.summary.events) + "건"],
    ["분석 점포", number.format(data.summary.stores) + "개"],
    ["수량·매출 진단 통과", supported + " / " + arms.length + " 유형"],
  ];
  byId("overview").replaceChildren(...values.map(([label, value]) => {
    const card = element("div", null, "kpi");
    card.append(element("div", label, "kpi-label"), element("strong", value));
    return card;
  }));
}

function renderContexts() {
  const select = byId("effect-context");
  const contexts = [...new Set(data.effects.filter(row => row.axis === state.axis).map(row => row.context))];
  const rank = ["낮음", "중간", "높음", "미상"];
  contexts.sort((a, b) => {
    if (rank.includes(a) && rank.includes(b)) return rank.indexOf(a) - rank.indexOf(b);
    return a.localeCompare(b, "ko");
  });
  setOptions(select, contexts.map(context => [context, context === "off" ? "기존 행사 없음" : labels.get(context) ?? context]), state.context);
  select.disabled = contexts.length < 2;
  state.context = select.value;
}

function renderChart(matched) {
  const chart = byId("effect-chart");
  if (!matched.length) {
    chart.replaceChildren(element("p", "이 조건의 추정치는 표본 기준을 충족하지 못했습니다."));
    return;
  }
  const min = Math.min(0, ...matched.map(row => Math.min(row.low ?? row.effect, row.effect)));
  const max = Math.max(0, ...matched.map(row => Math.max(row.high ?? row.effect, row.effect)));
  const span = max - min || 1;
  const left = value => String(100 * (value - min) / span) + "%";
  chart.replaceChildren(...matched.map(row => {
    const line = element("div", null, "chart-row");
    const plot = element("div", null, "chart-plot");
    plot.setAttribute("aria-hidden", "true");
    const zero = element("div", null, "chart-zero");
    zero.style.left = left(0);
    const bar = element("div", null, row.effect < 0 ? "chart-bar negative" : "chart-bar");
    bar.style.left = left(Math.min(row.effect, 0));
    bar.style.width = String(100 * Math.abs(row.effect) / span) + "%";
    plot.append(zero, bar);
    if (row.low != null && row.high != null) {
      const range = element("div", null, "chart-range");
      range.style.left = left(row.low);
      range.style.width = String(100 * (row.high - row.low) / span) + "%";
      plot.append(range);
    }
    line.append(element("div", labels.get(row.arm), "chart-label"), plot,
      element("div", amount(row.effect, state.outcome, true), "chart-value"));
    return line;
  }));
}

function renderEffects() {
  const rows = arms.map(([arm, name]) => [arm, name, getEffect(arm, state.outcome)]);
  const matched = rows.map(([, , row]) => row).filter(row => row?.supported);
  byId("effect-chart-detail").textContent = [
    state.axis === "전체" ? "전체 행사" : byId("effect-context").selectedOptions[0]?.textContent,
    metricLabel(state.outcome), "행사당 평균",
  ].join(" · ");
  renderChart(matched);
  table("effect-table", ["혜택", "무행사 추정", "관측 판매", "증분", "95% 신뢰구간", "행사 수", "진단", "근거"],
    rows.map(([arm, name, row]) => {
      const details = element("button", "보기", "text-button");
      details.type = "button";
      details.setAttribute("aria-label", name + " 대조군과 진단 보기");
      details.addEventListener("click", () => {
        state.detailArm = arm;
        const caseIndex = data.examples.findIndex(example => example.arm === arm);
        if (caseIndex >= 0) {
          byId("case-select").value = String(caseIndex);
          renderCase();
        }
        switchView("evidence");
      });
      return [
        name, amount(row?.baseline, state.outcome), amount(row?.actual, state.outcome),
        amount(row?.effect, state.outcome, true),
        row?.low != null && row?.high != null
          ? amount(row.low, state.outcome, true) + " ~ " + amount(row.high, state.outcome, true) : "—",
        row ? number.format(row.events) + "건" : "—", diagnostic(row), details,
      ];
    }), [1, 2, 3, 4, 5]);
}

function renderDiagnostics() {
  const subset = state.detailArm ? arms.filter(([arm]) => arm === state.detailArm) : arms;
  byId("evidence-selection").textContent = (state.detailArm ? labels.get(state.detailArm) + " · " : "")
    + (state.axis === "전체" ? "전체 행사" : state.axis + " · " + state.context) + " · 진단은 유형 전체 기준";
  table("diagnosis-table", ["혜택", "지표", "행사 수", "대조 SKU", "사전 추세 p값", "가짜 행사일 검사", "적용 상태"],
    subset.flatMap(([arm, name]) => ["units", "revenue"].map(outcome => {
      const row = getEffect(arm, outcome);
      return [
        name, metricLabel(outcome), row ? number.format(row.events) : "—",
        row ? number.format(row.control_skus) : "—",
        row?.joint_pretrend_p != null ? row.joint_pretrend_p.toFixed(3) : "—",
        row?.placebo_detected == null ? "미실시" : row.placebo_detected ? "효과 검출" : "미검출",
        diagnostic(row),
      ];
    })), [2, 3, 4]);
}

function renderCase() {
  const r = data.examples[Number(byId("case-select").value)];
  byId("case-detail").textContent = [r.start, labels.get(r.arm), r.major + " / " + r.category,
    "전체 대조 상품 " + r.count + "개"].join(" · ");
  const summary = [["무행사 추정 수량", amount(r.baseline[0], "units")],
    ["관측 수량", amount(r.actual[0], "units")], ["증분 수량", amount(r.effect[0], "units", true)],
    ["증분 순매출", amount(r.effect[1], "revenue", true)]];
  byId("case-summary").replaceChildren(...summary.map(([label, value]) => {
    const box = element("div");
    box.append(element("span", label), element("strong", value));
    return box;
  }));
  table("case-table", ["가중치 상위 대조 상품", "대분류", "중분류", "가중치"],
    r.controls.map(control => [control.name, r.major, control.category, decimal.format(100 * control.weight) + "%"]), [3]);
}

function renderValidation() {
  const sensitivityRows = data.sensitivity.filter(row => row.outcome === "units");
  const specs = ["주 대조군", "기존 범주 제외", "같은 중분류"];
  table("sensitivity-table", ["혜택", "공통 행사", "같은 대분류·다른 중분류", "기존 범주 제외", "같은 중분류"],
    arms.filter(([arm]) => sensitivityRows.some(row => row.arm === arm)).map(([arm, name]) => {
      const rows = sensitivityRows.filter(row => row.arm === arm);
      return [name, number.format(rows[0].events) + "건",
        ...specs.map(spec => amount(rows.find(row => row.spec === spec)?.effect, "units", true))];
    }), [1, 2, 3, 4]);
  const percent = (outcome, model) => {
    const row = data.holdout.find(r => r.outcome === outcome && r.model === model);
    return row ? decimal.format(row.wape_pct) + "%" : "—";
  };
  byId("holdout-detail").textContent = data.summary.holdout + "건 · WAPE가 낮을수록 예측 오차가 작습니다.";
  table("holdout-table", ["모델", "순판매수량 오차율", "순매출 오차율"],
    ["무행사만", "유형 평균", "상황별"].map(model => [model, percent("units", model), percent("revenue", model)]), [1, 2]);
}

function evaluateScenario(input) {
  const variants = [
    ["무행사", 0, false, false], ["카드 할인", input.cardLift, true, false],
    ["사은품", input.giftLift, false, true], ["동시 제공", input.combinedLift, true, true],
  ];
  const baselineProfit = input.baseline * (input.price - input.cost);
  return variants.map(([name, lift, card, gift]) => {
    const orders = Math.round(input.baseline * (1 + lift / 100));
    const gross = orders * input.price;
    const cardCost = card ? gross * input.cardRate * input.cardUse * input.cardShare / 1_000_000 : 0;
    const giftCost = gift ? orders * input.giftCost : 0;
    const benefitCost = cardCost + giftCost;
    const revenue = gross - cardCost;
    const profit = revenue - orders * input.cost - giftCost;
    const margin = revenue > 0 ? 100 * profit / revenue : null;
    const blockers = [];
    if (orders > input.stock) blockers.push("재고");
    if (benefitCost > input.budget) blockers.push("예산");
    if (margin === null || margin < input.minimum) blockers.push("이익률");
    return { name, orders, gross, benefitCost, delta: profit - baselineProfit, margin, blockers };
  });
}

function renderScenario() {
  const form = byId("scenario-form");
  const summary = byId("scenario-summary");
  if (!form.checkValidity()) {
    summary.replaceChildren(element("h2", "조건을 확인해 주세요"),
      element("p", "모든 입력값을 허용 범위 안에서 입력하면 대안별 손익이 표시됩니다."));
    byId("scenario-table").replaceChildren();
    return;
  }
  const input = Object.fromEntries([...new FormData(form)].map(([name, value]) => [name, Number(value)]));
  const rows = evaluateScenario(input);
  const ranked = rows.filter(row => !row.blockers.length).sort((a, b) => b.delta - a.delta);
  const top = ranked[0];
  const next = ranked[1];
  const gap = top && next ? top.delta - next.delta : null;
  const compared = gap === null ? "" : gap === 0 ? " · " + next.name + "과 이익 동일"
    : " · 차선안 " + next.name + "보다 " + amount(gap, "revenue") + " 높음";
  summary.replaceChildren(element("div", "제약을 충족한 대안", "kpi-label"),
    element("h2", top ? top.name + " · " + amount(top.delta, "revenue", true) : "실행 가능한 대안 없음"),
    element("p", top
      ? "가정상 증분 공헌이익" + compared
      : "재고·예산·최소 공헌이익률 조건을 확인하세요."));
  table("scenario-table", ["혜택", "순주문", "주문액", "회사 부담 혜택 비용", "증분 공헌이익", "공헌이익률", "제약"],
    rows.map(row => [row.name, number.format(row.orders) + "건", amount(row.gross, "revenue"),
      amount(row.benefitCost, "revenue"), amount(row.delta, "revenue", true),
      row.margin === null ? "—" : decimal.format(row.margin) + "%",
      row.blockers.length ? badge(row.blockers.join("·") + " 미충족", "warn") : badge("충족", "good")]), [1, 2, 3, 4, 5]);
}

function renderProxy() {
  const stage = byId("proxy-stage").value;
  const cards = (data.proxy ?? []).filter(card => stage === "전체" || card.stage === stage);
  byId("proxy-cards").replaceChildren(...cards.map(card => {
    const box = element("article", null, "card proxy-card");
    const head = element("header", null, "card-header");
    const title = element("div");
    title.append(element("h2", card.id + " · " + card.pain),
      element("p", card.stage + " · 편의점 실험: " + card.proxy));
    head.append(title, badge(card.evidence, card.evidence === "기술" || card.evidence.includes("차이 없음") ? "warn" : null));
    const id = "proxy-table-" + card.id;
    const scroll = element("div", null, "table-scroll");
    scroll.id = id;
    box.append(head, element("p", card.headline, "proxy-headline"), scroll,
      element("p", (card.note ? card.note + " " : "") + "본선 교체: " + card.swap.join(", "), "card-note"));
    return box;
  }));
  for (const card of cards) {
    table("proxy-table-" + card.id, card.head, card.rows, card.head.map((_, i) => i).filter(i => i > 0));
  }
}

function init() {
  if (!data?.effects?.length) {
    byId("overview").replaceChildren(element("p", "분석 결과를 불러오지 못했습니다.", "notice"));
    return;
  }
  for (const button of document.querySelectorAll("[data-view]")) {
    button.addEventListener("click", () => {
      state.detailArm = null;
      switchView(button.dataset.view);
    });
  }
  setOptions(byId("effect-axis"), dimensions.map(axis => [axis, axis === "전체" ? "전체 행사" : axis]), "전체");
  byId("effect-axis").addEventListener("change", event => {
    state.axis = event.target.value;
    state.context = "";
    renderContexts();
    renderEffects();
  });
  byId("effect-context").addEventListener("change", event => {
    state.context = event.target.value;
    renderEffects();
  });
  for (const radio of document.querySelectorAll('input[name="metric"]')) {
    radio.addEventListener("change", event => {
      state.outcome = event.target.value;
      renderEffects();
    });
  }
  setOptions(byId("case-select"), data.examples.map((row, i) => [String(i), row.name]), "0");
  byId("case-select").addEventListener("change", renderCase);
  const form = byId("scenario-form");
  form.addEventListener("input", renderScenario);
  form.addEventListener("reset", event => {
    event.preventDefault();
    for (const input of form.querySelectorAll("input")) input.value = input.defaultValue;
    renderScenario();
  });
  form.addEventListener("submit", event => event.preventDefault());
  const stages = ["전체", ...new Set((data.proxy ?? []).map(card => card.stage))];
  setOptions(byId("proxy-stage"), stages.map(s => [s, s === "전체" ? "전체 단계" : s]), "전체");
  byId("proxy-stage").addEventListener("change", renderProxy);
  renderProxy();
  overview();
  renderContexts();
  renderEffects();
  renderDiagnostics();
  renderCase();
  renderValidation();
  renderScenario();
}

init();
