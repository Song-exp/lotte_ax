"use strict";

// Promotion planner for one broadcast. Numbers come from window.PROMO_MODEL (tools/build_promo_model.py):
// orders = viewers x no-promo order rate x benefit multipliers; money ratios are observed shares of net sales.
const byId = id => document.getElementById(id);
const fixture = JSON.parse(byId("broadcast-fixture").textContent);
const model = window.PROMO_MODEL;
const formatCount = value => Math.round(value).toLocaleString("ko-KR");
const manwon = value => (value < 0 ? "−" : "") + formatCount(Math.abs(value) / 10000) + "만 원";
const signed = value => (value > 0 ? "+" : value < 0 ? "" : "±") + manwon(value);
const OBSERVED = { DC: [5, 7, 10, 12, 15], PT: [3, 5, 7] };
const LIMIT = { DC: 15, PT: 7 };
const plan = { dc: 0, pt: 0, gift: false, giftFace: 0, card: "", cardRate: 0, viewers: model.defaults.viewers, goal: 0, ad: 0, criterion: "goal" };

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function metrics(id, values) {
  byId(id).replaceChildren(...values.map(([label, value, note]) => {
    const metric = element("div");
    metric.append(element("span", label), element("strong", value));
    if (note) metric.append(element("small", note));
    return metric;
  }));
}

const levelOf = (type, rate) => model.levels.find(l => l.type === type && l.rate_pct === rate);
const NONE = levelOf("none", 0);

// Benefit level at any rate: observed rates as is, rates in between by straight line between the two neighbours.
function level(type, rate) {
  if (!rate) return { ...NONE, observed: true };
  const exact = levelOf(type, rate);
  if (exact) return { ...exact, observed: true };
  const points = [0, ...OBSERVED[type]];
  const hi = points.find(p => p > rate), lo = points.filter(p => p < rate).at(-1);
  const a = lo ? levelOf(type, lo) : NONE, b = levelOf(type, hi), t = (rate - lo) / (hi - lo);
  const mix = {};
  for (const key of ["order_mult", "fee_ratio", "points_ratio", "coupon_ratio", "installment_ratio"]) mix[key] = a[key] + (b[key] - a[key]) * t;
  return { ...mix, gift_ratio: 0, observed: false, between: [lo, hi] };
}

function evaluate(p) {
  const parts = [];
  if (p.dc) parts.push(level("DC", p.dc));
  if (p.pt) parts.push(level("PT", p.pt));
  if (p.gift) {
    const anchor = levelOf("GF", 0);
    const weight = p.giftFace / model.gift_face.median_krw;
    parts.push({ ...anchor, order_mult:1 + weight * (anchor.order_mult - 1), gift_ratio:weight * anchor.gift_ratio,
      observed:false });
  }
  const card = p.cardRate > 0 && model.cards.find(c => c.name === p.card);
  const lift = parts.reduce((sum, part) => sum + part.order_mult - 1, 0);   // stacked benefits: lifts add up (assumption)
  // Historical order multipliers are pooled across this issuer's observed rates.
  // Between zero and the lowest rate we gradually apply the pooled response.
  const cardMult = card ? 1 + (card.order_mult - 1) * Math.min(1, p.cardRate / card.rates[0]) : 1;
  const orders = p.viewers * model.base.orders_per_viewer * (1 + lift) * cardMult;
  const gross = orders * fixture.price;
  const couponRatio = parts.reduce((sum, part) => sum + part.coupon_ratio, 0);
  const sales = gross / (1 + couponRatio);
  const ratio = key => parts.reduce((sum, part) => sum + part[key], 0);
  const fee = sales * NONE.fee_ratio;
  const promo = sales * (ratio("points_ratio") + ratio("gift_ratio") + (card ? card.ours_per_pct * p.cardRate : 0)) + p.ad;
  const profit = fee - sales * NONE.installment_ratio - promo;
  return { orders, sales, discount: gross - sales, fee, promo, profit, goalRate: 100 * sales / p.goal,
    estimated: parts.some(part => !part.observed) || (card && !card.rates.includes(p.cardRate)) || parts.length + Boolean(card) > 1 };
}

function describe(p) {
  const names = [];
  if (p.dc) names.push("즉시할인 " + p.dc + "%");
  if (p.pt) names.push("구매 적립 " + p.pt + "%");
  if (p.gift) names.push("구매 사은품 " + formatCount(p.giftFace) + "원 상당");
  if (p.card) names.push(p.card + " 청구할인 " + p.cardRate + "%");
  return names.length ? names.join(" + ") : "등록 혜택 없음";
}

function verdict(result, base) {
  const gain = result.profit - base.profit;
  if (plan.criterion === "profit") return gain > 0 ? ["진행", "good"] : ["보류", "bad"];
  if (result.goalRate >= 100) return gain > 0 ? ["진행", "good"] : ["재검토", "warn"];
  return ["보류", "bad"];
}

function candidates() {
  const list = [];
  const cardOptions = [{ name:"", rates:[0] }, ...model.cards.map(c => ({
    name:c.name, rates:c.name === plan.card ? [...new Set([...c.rates, plan.cardRate])] : c.rates
  }))];
  for (const dc of new Set([0, ...OBSERVED.DC, plan.dc])) for (const pt of new Set([0, ...OBSERVED.PT, plan.pt])) for (const gift of [false, true]) {
    for (const { name: card, rates } of cardOptions) for (const cardRate of rates) {
      const p = { ...plan, dc, pt, gift, giftFace:gift ? plan.giftFace || model.gift_face.median_krw : 0, card, cardRate };
      list.push({ p, r: evaluate(p) });
    }
  }
  return list;
}

function best(list, base) {
  const byProfit = (a, b) => b.r.profit - a.r.profit;
  if (plan.criterion === "profit") return list.sort(byProfit);
  const reach = list.filter(c => c.r.goalRate >= 100 && c.r.profit > base.profit).sort(byProfit);
  const rest = list.filter(c => !reach.includes(c)).sort((a, b) => b.r.goalRate - a.r.goalRate || byProfit(a, b));
  return [...reach, ...rest];
}

function cell(row, text, className) {
  const node = row.insertCell();
  node.textContent = text;
  if (className) node.className = className;
}

function render() {
  if (window.simulatorBinding?.active()) return;
  const base = evaluate({ ...plan, dc: 0, pt: 0, gift: false, card: "" });
  const current = evaluate(plan);
  const ranked = best(candidates(), base);
  const seen = new Set();
  const top = ranked.filter(c => { const key = describe(c.p); return !seen.has(key) && seen.add(key); }).slice(0, 3);
  const active = Boolean(plan.dc || plan.pt || plan.gift || plan.card);
  const [word] = verdict(current, base);
  const use = word === "진행";
  const gain = current.profit - base.profit;
  const goalMiss = plan.criterion === "goal" && current.goalRate < 100;
  byId("head-verdict").textContent = !active ? "기본안" : use ? "진행 권장" : "미적용 권장";
  byId("head-verdict").className = "verdict " + (!active ? "model" : use ? "good" : "bad");
  byId("head-message").textContent = !active ? "현재 적용할 프로모션이 없습니다." :
    use ? "이 조합으로 진행하세요." : "이 조합은 적용하지 마세요.";
  byId("head-facts").textContent = !active ? "기본안의 공헌이익 " + formatCount(base.profit) + "원 · 판매수량 " +
    base.orders.toLocaleString("ko-KR",{maximumFractionDigits:2}) + "개 (추정)" :
    "등록 혜택 미적용 대비 공헌이익 " + gain.toLocaleString("ko-KR",{maximumFractionDigits:0,signDisplay:"exceptZero"}) +
    "원 · 판매수량 " + (current.orders-base.orders).toLocaleString("ko-KR",{maximumFractionDigits:2,signDisplay:"exceptZero"}) +
    "개 (추정)";
  byId("head-goal").textContent = plan.criterion === "goal" ? "목표 매출 " + manwon(plan.goal) + " · 예상 달성률 " +
    current.goalRate.toFixed(1) + "%" + (goalMiss ? " · 목표 미달" : " · 목표 달성") : describe(plan);

  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  ["안", "예상 매출액 (순주문)", "특약 판매 수수료", "판촉비", "광고비", "공헌이익 (증감)", "목표 달성률", "판정"].forEach(text => head.append(element("th", text)));
  const body = table.createTBody();
  const basePlan = { ...plan, dc: 0, pt: 0, gift: false, card: "" };
  const shown = new Set([describe(basePlan), describe(plan)]);
  const alternatives = top.flatMap((c, i) => shown.has(describe(c.p)) ? [] : [["비교 후보 " + (i + 1), c.p, c.r]]);
  const rows = [
    [describe(basePlan) === describe(plan) ? "기본안 · 현재 선택" : "기본안", basePlan, base],
    ...(describe(basePlan) === describe(plan) ? [] : [["제안안 · 현재 선택", plan, current]]),
    ...alternatives,
  ];
  for (const [label, p, r] of rows) {
    const row = body.insertRow();
    if (label.includes("현재 선택")) row.className = "current";
    const name = row.insertCell();
    name.append(element("b", label), element("small", describe(p) + (r.estimated ? " · 추정" : "")));
    cell(row, manwon(r.sales) + " (" + formatCount(r.orders) + "건)");
    cell(row, manwon(r.fee));
    cell(row, manwon(r.promo - p.ad));
    cell(row, manwon(p.ad));
    cell(row, manwon(r.profit) + " (" + signed(r.profit - base.profit) + ")", r.profit - base.profit >= 0 ? "up" : "down");
    cell(row, r.goalRate.toFixed(0) + "%");
    if (p === basePlan) cell(row, "비교 기준");
    else {
      const [w, t] = verdict(r, base);
      row.insertCell().append(element("span", w, "verdict " + t));
    }
  }
  byId("plan-table").replaceChildren(table);

  metrics("plan-metrics", [["현재 선택 예상 매출액", manwon(current.sales) + " (" + formatCount(current.orders) + "건)"],
    ["공헌이익 · 기본안 대비", manwon(current.profit) + " (" + signed(current.profit - base.profit) + ")"],
    ["목표 달성률", current.goalRate.toFixed(0) + "%"]]);
  const notes = [];
  const headlineBenefit = fixture.price * (plan.dc + plan.pt + (plan.card ? plan.cardRate : 0)) / 100 + (plan.gift ? plan.giftFace : 0);
  byId("free-benefit-summary").textContent = "상품 1개당 명목 혜택 " + formatCount(headlineBenefit) + "원 · 판매가의 " +
    (headlineBenefit * 100 / fixture.price).toFixed(1) + "% (쿠폰·적립·카드 요율과 사은품 표시가 합계)";
  for (const [type, rate] of [["DC", plan.dc], ["PT", plan.pt]]) {
    const l = level(type, rate);
    if (rate && !l.observed) notes.push((type === "DC" ? "즉시할인 " : "구매 적립 ") + rate + "%는 실적이 없어 " + l.between[0] + "%와 " + l.between[1] + "% 실적 사이로 추정했습니다.");
  }
  if (plan.gift) notes.push("사은품 주문 반응과 판촉비율은 사은품 방송 전체의 평균을 표시가 중앙값에 두고 입력 금액에 비례시킨 가정입니다. 지급 원가는 원래 관측한 사은품 비용률을 사용합니다.");
  if (plan.card) notes.push("카드 주문 반응에는 카드사별 평균을, 당사 부담액에는 입력 요율을 적용했습니다. 최저 관측 요율 아래는 0% 기준과 보간합니다.");
  if ((plan.dc > 0) + (plan.pt > 0) + plan.gift + Boolean(plan.card) > 1) notes.push("중복 혜택의 주문 반응은 개별 효과를 조합해 추정했습니다.");
  byId("plan-note").textContent = notes.join(" ");
  byId("plan-note").hidden = !notes.length;

}

function syncCardRates() {
  const card = model.cards.find(c => c.name === byId("card-select").value);
  const range = byId("card-rate");
  range.max = card.rates.at(-1);
  range.value = Math.min(plan.cardRate, Number(range.max));
  plan.cardRate = Number(range.value);
  byId("card-ticks").replaceChildren(...card.rates.map(rate => new Option(rate + "%", rate)));
  byId("card-rate-note").textContent = card.name + " 결제 표본에서 확인한 요율 " + card.rates.join(" · ") + "%";
  byId("card-value").textContent = plan.card ? plan.cardRate + "%" + (card.rates.includes(plan.cardRate) ? "" : " · 추정") : "끔";
}

function bindPlanner() {
  function selectOnly(key) {
    for (const other of ["dc","pt","gift","card"]) {
      const input = byId(other + "-on");
      if (other !== key && input.checked) input.click();
    }
  }
  const goalDefault = Math.round(model.defaults.goal_multiple * model.defaults.viewers * model.base.orders_per_viewer * fixture.price / 10000) * 10000;
  plan.goal = goalDefault;
  byId("goal-input").value = goalDefault / 10000;
  byId("viewers-input").value = plan.viewers;
  byId("card-select").append(...model.cards.map(c => { const o = element("option", c.name); o.value = c.name; return o; }));
  syncCardRates();
  const sliders = [["dc", "DC"], ["pt", "PT"]];
  for (const [key, type] of sliders) {
    const input = byId(key + "-range");
    input.max = LIMIT[type];
    byId(key + "-ticks").replaceChildren(...OBSERVED[type].map(r => { const o = element("option"); o.value = r; return o; }));
    input.oninput = () => {
      if (Number(input.value) > 0) selectOnly(key);
      plan[key] = Number(input.value);
      byId(key + "-on").checked = plan[key] > 0;
      byId(key + "-value").textContent = plan[key] ? plan[key] + "%" + (OBSERVED[type].includes(plan[key]) ? "" : " · 추정") : "끔";
      render();
    };
    byId(key + "-on").onchange = event => { input.value = event.target.checked ? OBSERVED[type][Math.floor(OBSERVED[type].length / 2)] : 0; input.oninput(); };
  }
  const giftRange = byId("gift-range");
  giftRange.max = model.gift_face.max_krw;
  byId("gift-face-note").textContent = "표시가 기준 · 사은품 방송 " + levelOf("GF", 0).n +
    "회의 중앙값 " + formatCount(model.gift_face.median_krw) + "원";
  giftRange.oninput = () => {
    if (Number(giftRange.value) > 0) selectOnly("gift");
    plan.giftFace = Number(giftRange.value);
    plan.gift = plan.giftFace > 0;
    byId("gift-on").checked = plan.gift;
    byId("gift-value").textContent = plan.gift ? formatCount(plan.giftFace) + "원 · 판매가의 " +
      (100 * plan.giftFace / fixture.price).toFixed(1) + "%" : "끔";
    render();
  };
  byId("gift-on").onchange = event => { giftRange.value = event.target.checked ? model.gift_face.median_krw : 0; giftRange.oninput(); };
  const cardRate = byId("card-rate");
  cardRate.oninput = () => {
    if (Number(cardRate.value) > 0) selectOnly("card");
    plan.cardRate = Number(cardRate.value);
    plan.card = plan.cardRate ? byId("card-select").value : "";
    byId("card-on").checked = Boolean(plan.card);
    syncCardRates();
    render();
  };
  byId("card-on").onchange = event => {
    const card = model.cards.find(c => c.name === byId("card-select").value);
    cardRate.value = event.target.checked ? card.rates[0] : 0;
    cardRate.oninput();
  };
  byId("card-select").onchange = event => {
    if (byId("card-on").checked) plan.card = event.target.value;
    syncCardRates();
    render();
  };
  byId("goal-input").oninput = event => {
    if (window.simulatorBinding?.active()) return;
    plan.goal = Math.max(1, Number(event.target.value)) * 10000;
    render();
  };
  byId("viewers-input").oninput = event => { plan.viewers = Math.max(1, Number(event.target.value)); render(); };
  byId("ad-input").oninput = event => { plan.ad = Math.max(0, Number(event.target.value)) * 10000; render(); };
  for (const radio of document.querySelectorAll("input[name=criterion]")) radio.onchange = () => { plan.criterion = radio.value; render(); };
}

function broadcastReply(question) {
  const base = evaluate({ ...plan, dc: 0, pt: 0, gift: false, card: "" });
  const current = evaluate(plan);
  if (/추천|최적|뭐|어떤|해야|말아야|결론/.test(question)) return byId("head-message").textContent + ". " + byId("head-facts").textContent + ".";
  return "현재 구성(" + describe(plan) + ")의 예상 매출액은 " + manwon(current.sales) + "(" + formatCount(current.orders) + "건), 판촉비 " + manwon(current.promo) +
    ", 공헌이익 " + manwon(current.profit) + "(기본안 대비 " + signed(current.profit - base.profit) + "), 목표 달성률 " + current.goalRate.toFixed(0) + "%입니다.";
}

bindPlanner();
render();
