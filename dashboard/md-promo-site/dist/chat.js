"use strict";

// Chat panel for the comparison screen. With no agent server it runs as a demo: questions are read by keyword rules,
// numbers come from the dashboard's own calculation (compare.js `options`, app.js `evaluateScenario`), and the answer
// is the fixed template the agent falls back to. Shares helpers declared in app.js and compare.js.

// --- demo engine (no DOM; tests/chat_engine.mjs runs this part) ---
const chatArms = [["gift_1p1", /1\s*\+\s*1/], ["gift_2p1", /2\s*\+\s*1/], ["disc_uncond", /단품\s*할인/], ["disc_cond", /조건부\s*할인/],
  ["gift_combo", /콤보/], ["gift_nm", /N\s*\+\s*M/i], ["none", /무행사/]];
const chatUnsupported = [
  [/쇼호스트|시간대|방송\s*회차|몇\s*시/, "방송 시간대, 쇼호스트, 방송 회차에 따른 차이는 지원하지 않습니다. 필요한 데이터: 본선 회차 데이터."],
  [/할부|무이자|개월치|경쟁\s*채널|카드사\s*요일/, "무이자 할부, 구성 개월치, 경쟁 채널 혜택, 카드사 요일 할인의 효과는 지원하지 않습니다. 필요한 데이터: 본선 데이터."],
  [/MD.*(보다|대비)|이익.*(늘|보장)/, "추천안이 현재 MD 운영보다 이익을 늘린다고는 답할 수 없습니다. 비교 가능 범위 안에서 모델의 선택은 MD의 선택과 구분되지 않았습니다."],
  [/여러\s*상품|전체\s*예산\s*배분|포트폴리오/, "여러 상품에 걸친 예산 배분 최적화는 지원하지 않습니다. 상품 하나의 대안 비교만 합니다."],
];
const chatFields = [  // [form field, pattern before the number, percent?]
  ["stock", /재고/, false], ["budget", /예산/, false], ["unitCost", /원가/, false], ["sharePct", /분담/, true],
];
const chatHomeFields = [  // the gift cost comes before the product cost so that "사은품 원가" is not read as the product cost
  ["giftCost", /사은품\s*(?:원가|비용)?/, false], ["cardRate", /카드\s*할인율?/, true], ["cardUse", /적용률/, true],
  ["cardShare", /부담률/, true], ["minimum", /공헌이익률|마진/, true], ["baseline", /기준\s*(?:순)?주문|주문\s*기준/, false],
  ["price", /판매가|가격/, false], ["cost", /원가/, false], ["stock", /재고/, false], ["budget", /예산/, false],
];
const chatStop = /^(혜택|뭐로|뭘로|할까|하면|어때|비교|해줘|알려줘|추천|다음|이번|상품|행사|프로모션|어떤|무엇|으로|이면|라면|하고|그리고|현재안|중에|뭐가|나아|좋아|바꾸면|바꿔|보여줘|이거|이건|왜|근거)$/;

function chatNumber(text) {
  // "2천", "50만", "1.5만", "3,200" -> number
  const match = /(\d[\d,]*(?:\.\d+)?)\s*(천만|백만|십만|억|만|천)?/.exec(text);
  if (!match) return null;
  const scale = { 천: 1e3, 만: 1e4, 십만: 1e5, 백만: 1e6, 천만: 1e7, 억: 1e8 }[match[2]] ?? 1;
  return Number(match[1].replace(/,/g, "")) * scale;
}

function chatParse(text, mode) {
  const out = { text, intent: "compare", patch: {}, clear: [], plan: null, itemQuery: null, mode: null, unsupported: null };
  const rule = chatUnsupported.find(([pattern]) => pattern.test(text));
  if (rule) return { ...out, intent: "unsupported", unsupported: rule[1] };
  if (/홈쇼핑|카드\s*할인|사은품|동시\s*제공/.test(text)) out.mode = "home";
  else if (/편의점/.test(text)) out.mode = "store";
  const home = (out.mode ?? mode) === "home";
  let rest = text;
  for (const [field, label, percent] of home ? chatHomeFields : chatFields) {
    const pattern = new RegExp("(?:" + label.source + ")[^\\d]{0,8}(\\d[\\d,]*(?:\\.\\d+)?\\s*(?:천만|백만|십만|억|만|천)?)\\s*(%|퍼센트|원|개|건)?");
    const match = pattern.exec(rest);
    const cleared = new RegExp("(?:" + label.source + ")[^\\d]{0,6}(?:빼|없애|지워|제외)").test(rest);
    if (cleared) out.clear.push(field);
    // An amount field followed by a percent sign ("재고 30%") is not a value for it.
    else if (match && (percent || !/%|퍼센트/.test(match[2] ?? ""))) out.patch[field] = chatNumber(match[1]);
    if (match) rest = rest.replace(match[0], " ");
  }
  const current = /현재안[은는이가]?\s*([^\s,]+)/.exec(text);
  if (current) out.plan = chatArms.find(([, pattern]) => pattern.test(current[1]))?.[0] ?? null;
  if (/몇\s*(번|회|차례)|구분하려|시험|테스트|실험/.test(text)) out.intent = "test_plan";
  else if (/왜|근거|이유|과거\s*행사/.test(text)) out.intent = "evidence";
  else if (Object.keys(out.patch).length || out.clear.length || out.plan) out.intent = "change";
  if (/^\s*\d{6}\s*$/.test(text)) out.itemQuery = text.trim();       // a product code on its own
  else if (!home) {
    const words = rest.replace(/현재안[은는이가]?\s*[^\s,]+/, " ").replace(/[?.,!~"'()]/g, " ").split(/\s+/)
      .map(word => word.replace(/(은|는|이|가|을|를|의|도|에|로|으로|이면|면|이랑|랑|하고)$/, ""))
      .filter(word => word.length >= 2 && !chatStop.test(word) && !/^\d/.test(word) && !chatArms.some(([, pattern]) => pattern.test(word)));
    if (words.length) out.itemQuery = words.join(" ");
  }
  return out;
}

function chatFind(items, query, text = "") {
  const exact = items.find(item => item.id === query.trim());
  if (exact) return [exact];
  // A full product name typed out wins over partial matches; the longest such name is the one meant.
  const squeezed = text.replace(/\s+/g, "");
  const named = items.filter(item => squeezed.includes(item.name.replace(/\s+/g, ""))).sort((a, b) => b.name.length - a.name.length);
  if (named.length) return [named[0]];
  const tokens = query.toLowerCase().split(/\s+/).filter(Boolean);
  return items.filter(item => tokens.every(token => item.name.replace(/\s+/g, "").toLowerCase().includes(token)))
    .sort((a, b) => b.base[0] - a.base[0]);
}

function chatJudge(item, rows, limits, defaults) {
  // Same rules as agent/verify.py `judge`; tests/test_agent_chat.py compares the two on every item.
  const badges = {};
  const excluded = {};
  for (const row of rows) {
    if (row.arm === "none") continue;
    const why = [];
    if (row.support !== 0) why.push(["모델 예측", "대분류 사례 없음", "근거 부족"][row.support]);
    if (!row.inRange) why.push("참고(외삽)");
    if (row.gain == null) why.push("원가 없음");
    const flags = [];
    if (limits.stock != null && (row.stockNeed ?? row.p80) > limits.stock) flags.push("재고");   // free units use stock too
    if (limits.budget != null && row.benefit != null && row.benefit > limits.budget) flags.push("예산");
    if (flags.length) why.push("제약 위반(" + flags.join("·") + ")");
    const below = row.breakeven == null || row.lift == null || row.lift < row.breakeven;
    badges[row.arm] = below ? [...why, "손익분기 미달"] : [...why];
    if (model.influence?.[row.arm]?.sensitive) badges[row.arm].push("소수 상품에 민감");   // shown, not excluded
    if (why.length) excluded[row.arm] = why;
  }
  const by = Object.fromEntries(rows.map(row => [row.arm, row]));
  const ranked = Object.keys(badges).filter(arm => !excluded[arm]).sort((a, b) => by[b].gain - by[a].gain);
  const [best = null, second = null] = ranked;
  const d = item.decision;
  let certainty;
  let stable = null;
  if (!second) certainty = "비교 근거 없음";
  else if (!d || !defaults || d[0] !== best || d[1] !== second) certainty = "판정 불가";
  else {
    certainty = d[3] <= 0 ? "차이 불확실" : "차이 확실";
    stable = { pBest: 100 * d[2], low: d[3], high: d[4] };
  }
  return { ranked, best, second, gap: second ? by[best].gain - by[second].gain : null, certainty, stable, badges, excluded,
    reason: !second ? (best ? "비교 가능한 혜택이 하나뿐이라 기준수요와 해당 혜택 효과만 제공합니다." : "비교 가능 범위 안에 근거 있는 대안이 없습니다.")
      : !d ? "이 상품에는 순위 안정성 수치가 없습니다."
      : !defaults ? "안정성 수치는 기본 원가·기본 분담률로만 계산돼 있습니다."
      : certainty === "판정 불가" ? "지금의 1·2순위가 안정성 수치를 계산한 순위와 달라 그 수치를 쓰지 않습니다." : "",
    belowNoPromo: Boolean(best) && by[best].gain < 0 };
}

function chatRounds(liftA, liftB) {
  // 본선_분석계획 4장: same-item rounds per benefit, two-sided 5%, power 80%.
  const delta = Math.abs(Math.log((1 + liftA / 100) / (1 + liftB / 100)));
  return delta === 0 ? null : Math.ceil(2 * ((1.96 + 0.84) * 0.267 / delta) ** 2);
}
// --- end of demo engine ---

const chat = { limits: { stock: null, budget: null }, server: false, conversation: null, sentItem: null, dirty: new Set(), view: "home", feature: null };

// --- server mode: the agent reads the question; this page only sends, renders and mirrors the condition ---
function chatScreen() {
  // Only what the user changed on the screen is sent; values the dashboard prefills are not conditions (설계 5.4).
  const screen = {};
  const constraints = {};
  const profit = {};
  const item = byId("item-select").value;
  if (item && item !== chat.sentItem) {
    screen.item_id = item;
    Object.assign(constraints, { stock: null, budget: null });      // these belong to the previous product
    profit.unit_cost = null;
  }
  if (chat.dirty.has("current-plan")) screen.current_plan = byId("current-plan").value;
  if (chat.dirty.has("stock")) constraints.stock = numberInput("stock");
  if (chat.dirty.has("budget")) constraints.budget = numberInput("budget");
  if (chat.dirty.has("unit-cost")) profit.unit_cost = numberInput("unit-cost");
  if (chat.dirty.has("supplier-share")) profit.supplier_share = numberInput("supplier-share") == null ? null : numberInput("supplier-share") / 100;
  if (Object.keys(constraints).length) screen.constraints = constraints;
  if (Object.keys(profit).length) screen.profit_inputs = profit;
  chat.dirty.clear();
  return screen;
}

function chatApply(condition) {
  // Mirror the confirmed condition on the screen: the product, the current plan, and the values the user gave.
  const item = model.items.find(row => row.id === condition.item_id);
  if (item && byId("item-select").value !== item.id) {
    byId("item-category").value = "전체";
    byId("item-search").value = item.name;
    renderItemOptions();
    chatSetInput("item-select", item.id);
  }
  chat.sentItem = condition.item_id;
  if (byId("current-plan").value !== condition.current_plan) chatSetInput("current-plan", condition.current_plan);
  const share = condition.profit_inputs.supplier_share;
  for (const [id, value] of [["stock", condition.constraints.stock], ["budget", condition.constraints.budget],
    ["unit-cost", condition.profit_inputs.unit_cost], ["supplier-share", share == null ? null : Math.round(1000 * share) / 10]]) {
    if (value != null && numberInput(id) !== value) chatSetInput(id, value);
  }
  if (share == null && numberInput("supplier-share") != null) chatSetInput("supplier-share", "");
}

// --- screen parts ---
const chatIconPaths = {
  mark: '<path d="M3 5a2 2 0 0 1 2-2h7.2a2 2 0 0 1 1.4.6l7.8 7.8a2 2 0 0 1 0 2.8l-7.2 7.2a2 2 0 0 1-2.8 0L3.6 13.6A2 2 0 0 1 3 12.2z"/><circle cx="8" cy="8" r="1.8" fill="#fff"/><path d="m16 10.5-5.5 5.5" stroke="#fff" stroke-width="2" stroke-linecap="round"/>',
  back: '<path d="M15 5l-7 7 7 7"/>',
  more: '<circle cx="5" cy="12" r="1" fill="currentColor"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="19" cy="12" r="1" fill="currentColor"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  send: '<path d="M21 3 10 14M21 3l-7 18-4-7-7-4z"/>',
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  compare: '<path d="M3 21h18M6 21v-8M12 21V4M18 21v-12"/>',
  sliders: '<path d="M3 7h11M20 7h1M3 17h3M12 17h9"/><circle cx="17" cy="7" r="2.6"/><circle cx="9" cy="17" r="2.6"/>',
  evidence: '<path d="M11 21H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h8l5 5v3M8 9h3M8 13h3"/><circle cx="16.5" cy="16.5" r="3.2"/><path d="m19 19 2 2"/>',
  tv: '<rect x="3" y="7" width="18" height="13" rx="2.5"/><path d="m8 3 4 4 4-4"/>',
  flask: '<path d="M9 3h6M10 3v6l-5.2 8.8A2.1 2.1 0 0 0 6.6 21h10.8a2.1 2.1 0 0 0 1.8-3.2L14 9V3M7.5 15h9"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
};
const broadcastDemo = Boolean(document.getElementById("broadcast-fixture"));
const chatFeatures = broadcastDemo ? [
  { id: "uplift", icon: "compare", name: "선택한 지원안의 손익", note: "쿠폰·적립·사은품 비교" },
] : [
  { id: "compare", icon: "compare", name: "혜택 비교하기", note: "1+1·2+1·할인 중 유리한 안 찾기" },
  { id: "limits", icon: "sliders", name: "재고·예산 바꿔 보기" },
  { id: "evidence", icon: "evidence", name: "추천 근거 확인하기" },
  { id: "home", icon: "tv", name: "홈쇼핑 손익 계산하기" },
  { id: "test", icon: "flask", name: "시험 규모 알아보기" },
];
const chatBold = /[12]순위는 (?:단품할인|조건부할인|1\+1|2\+1|콤보증정|기타 N\+M|카드 할인|사은품|동시 제공|무행사)|[+-]?[\d,]+(?:\.\d+)?만 원|[\d,]+회차|차이가 불확실합니다|0 밖입니다/g;

function chatIcon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("chat-icon");
  svg.innerHTML = chatIconPaths[name];
  return svg;
}

function chatMark() {
  const mark = element("span", null, "chat-mark");
  mark.append(chatIcon("mark"));
  return mark;
}

function chatIconButton(icon, label, onClick, className) {
  const button = element("button", null, className);
  button.type = "button";
  button.setAttribute("aria-label", label);
  button.append(chatIcon(icon));
  button.addEventListener("click", onClick);
  return button;
}

function chatRich(text) {
  // Text nodes only: answers are never parsed as HTML.
  const nodes = [];
  let at = 0;
  for (const match of text.matchAll(chatBold)) {
    if (match.index > at) nodes.push(document.createTextNode(text.slice(at, match.index)));
    nodes.push(element("strong", match[0]));
    at = match.index + match[0].length;
  }
  if (at < text.length) nodes.push(document.createTextNode(text.slice(at)));
  return nodes;
}

function chatLead(text) {
  const line = element("p", null, "chat-conclusion");
  line.append(...chatRich(text));
  return line;
}

function chatChips(asks, before) {
  const picks = element("div", null, "chat-chips");
  for (const [label, question] of asks) {
    const button = element("button", label);
    button.type = "button";
    button.addEventListener("click", () => {
      before?.();
      chatAsk(question ?? label);
    });
    picks.append(button);
  }
  return picks;
}

function chatTag(label) {
  return element("span", label, "chat-tag" + (/손익분기|소수 상품|가정/.test(label) ? " soft" : ""));
}

function chatNameCell(name, badges = [], current = false) {
  const cell = element("div", null, "chat-name");
  cell.append(element("strong", name));
  if (current) cell.append(element("span", "현재안", "chat-tag now"));
  cell.append(...badges.map(chatTag));
  return cell;
}

function chatNotes(lines) {
  const box = element("ul", null, "chat-notes");
  box.append(...lines.map(line => element("li", line)));
  return box;
}

function chatVerdict(summary) {
  // The call at a glance: top two benefits, how sure the order is, and the gap's interval drawn against zero.
  if (!summary?.best) return null;
  const card = element("div", null, "chat-verdict");
  const top = element("div", null, "chat-verdict-top");
  const tone = { "차이 확실": " good", "차이 불확실": " warn" }[summary.certainty] ?? "";
  top.append(element("span", "무행사 대비 예상 증분 이익"), element("span", summary.certainty, "chat-pill" + tone));
  card.append(top);
  [[1, summary.best, summary.best_gain, "first"], [2, summary.second, summary.second_gain, "second"]].forEach(([place, name, gain, kind]) => {
    if (!name) return;
    const row = element("div", null, "chat-place " + kind);
    row.append(element("span", String(place), "chat-rank" + (place === 1 ? " top" : "")), element("b", name), element("em", gain));
    card.append(row);
  });
  if (summary.second) {
    const gap = element("div", null, "chat-gap");
    const line = element("div");
    line.append(element("span", "1·2순위 차이"), element("strong", summary.gap));
    gap.append(line);
    if (summary.range) {
      const [low, point, high] = summary.range;
      const min = Math.min(0, low, point);
      const max = Math.max(0, high, point);
      const at = value => String(100 * (value - min) / (max - min || 1)) + "%";
      const bar = element("div", null, "chat-range");
      bar.setAttribute("role", "img");
      bar.setAttribute("aria-label", "차이의 95% 구간 " + summary.low + " ~ " + summary.high);
      const band = element("i");
      band.style.left = at(low);
      band.style.width = String(100 * (high - low) / (max - min || 1)) + "%";
      const dot = element("b");
      dot.style.left = at(point);
      const zero = element("u");
      zero.style.left = at(0);
      bar.append(band, zero, dot);
      const ends = element("div", null, "chat-ends");
      ends.append(element("span", summary.low), element("span", "95% 구간"), element("span", summary.high));
      gap.append(bar, ends);
    }
    card.append(gap);
  }
  return card;
}

function chatBenefits(rows) {
  // Ranked benefits and the no-promotion baseline up front; benefits kept out of the ranking fold away as reference.
  const showVs = rows.some(row => row.current && row.arm !== "none");
  const headers = ["순위", "혜택", "예상 판매", "증분 이익", ...(showVs ? ["현재안 대비"] : [])];
  const numeric = showVs ? [2, 3, 4] : [2, 3];
  const line = row => [row.rank == null ? "—" : element("span", String(row.rank), "chat-rank" + (row.rank === 1 ? " top" : "")),
    chatNameCell(row.name, row.badges, row.current), row.units, row.gain, ...(showVs ? [row.vs] : [])];
  const ranked = rows.filter(row => row.rank != null).sort((a, b) => a.rank - b.rank);
  const base = rows.filter(row => row.arm === "none");
  const others = rows.filter(row => row.rank == null && row.arm !== "none");
  const nodes = [element("h4", "혜택별 예상 결과 (첫 28일)", "chat-h"), chatTable(headers, [...ranked, ...base].map(line), numeric)];
  if (others.length) {
    const more = element("details", null, "chat-more");
    more.open = others.some(row => row.current);
    more.append(element("summary", "순위에서 뺀 혜택 " + others.length + "개 (참고)"), chatTable(headers, others.map(line), numeric));
    nodes.push(more);
  }
  return nodes;
}

function chatHomeTable(rows) {
  return [element("h4", "혜택별 가정 손익", "chat-h"), chatTable(["혜택", "순주문", "증분 공헌이익", "이익률"],
    rows.map(row => [chatNameCell(row.name, row.badges), row.orders, row.delta, row.margin]), [1, 2, 3])];
}

function chatFollow() {
  const item = chatCurrent();
  const asks = [["왜 그런지 근거는?"], ["분담률 30%로 바꾸면?"]];
  if (item) asks.splice(1, 0, ["재고 " + number.format(Math.round(item.base[0] * 2)) + "개면?"]);
  const picks = chatChips(asks);
  picks.classList.add("chat-follow");
  return picks;
}

function chatFeedback(turn) {
  // Whether the answer helped is kept with the turn; unhelpful ones seed the next evaluation set.
  const ask = element("div", null, "chat-chips");
  for (const [label, helpful] of [["도움이 됐어요", true], ["아니에요", false]]) {
    const button = element("button", label);
    button.type = "button";
    button.addEventListener("click", async () => {
      const done = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ turn_id: turn, helpful }) }).then(response => response.ok).catch(() => false);
      ask.replaceChildren(element("span", done ? "기록했습니다." : "기록하지 못했습니다.", "chat-meta"));
    });
    ask.append(button);
  }
  return ask;
}

function chatRender(reply) {
  if (reply.error || reply.type === "error") return chatSay("bot", element("p", reply.error ?? reply.text));
  if (reply.type === "clarify") {
    const asks = (reply.candidates ?? []).map(item => [item.name, item.id]);
    return chatSay("bot", element("p", reply.text), asks.length ? chatChips(asks) : null);
  }
  const answer = reply.answer;
  const parts = [reply.title ? element("p", reply.title, "chat-meta") : null, chatLead(answer.conclusion),
    ...answer.reasons.map(text => element("p", text)), chatVerdict(answer.summary)];
  for (const quote of answer.quotes ?? []) {
    // A method question is answered with document sections quoted as written, and how the review says to read them now.
    parts.push(element("p", quote.doc + " · " + quote.heading, "chat-meta"), element("div", quote.text + (quote.truncated ? " …" : ""), "chat-quote"));
    for (const fix of quote.corrections) parts.push(element("p", "검토 뒤 고쳐 읽기: " + fix.now, "chat-fix"));
  }
  if (answer.table.length && "orders" in answer.table[0]) {
    parts.push(...chatHomeTable(answer.table.map(row => ({ name: row.name, orders: row.orders, delta: row.delta, margin: row.margin, badges: row.badges }))));
  } else if (answer.table.length) {
    parts.push(...chatBenefits(answer.table.map(row => ({ arm: row.arm, name: row.name, rank: row.rank, current: row.current,
      units: row.units, gain: row.gain, vs: row.vs_current, badges: row.badges }))));
  }
  if (answer.evidence) {
    // An evidence question also gets this product's past events and the diagnosis of the top benefits.
    if (answer.evidence.history.length) {
      parts.push(element("h4", "이 상품의 과거 행사", "chat-h"), chatTable(["개시일", "혜택", "실제 판매", "실제 효과", "예측 오차"],
        answer.evidence.history.map(row => [row.start, row.name, row.units, row.effect, row.pred_error]), [2, 3, 4]),
      element("p", "실제 효과 = 실제 판매 − 무행사 추정", "chat-meta"));
    } else parts.push(element("p", answer.evidence.note));
    for (const line of answer.evidence.diagnosis) parts.push(element("p", line, "chat-meta"));
  }
  if (answer.caveats.length) parts.push(chatNotes([...answer.caveats, "데이터 " + reply.data_version]));
  if (reply.turn_id != null) parts.push(chatFeedback(reply.turn_id));
  if (answer.summary && !reply.title) parts.push(chatFollow());
  return chatSay("bot", ...parts);
}

async function chatServer(text) {
  const waiting = element("div", null, "chat-msg chat-bot");
  waiting.setAttribute("role", "status");
  waiting.setAttribute("aria-label", "답을 만들고 있습니다");
  const dots = element("span", null, "chat-dots");
  dots.append(element("i"), element("i"), element("i"));
  waiting.append(chatMark(), dots);
  byId("chat-log").append(waiting);
  chatDown();
  try {
    const response = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: chat.conversation, message: text, screen: chatScreen() }) });
    const reply = await response.json();
    waiting.remove();
    if (reply.conversation_id) chat.conversation = reply.conversation_id;
    const bubble = chatRender(reply);
    for (const extra of reply.more ?? []) chatRender({ type: "answer", answer: extra.answer, title: extra.item, data_version: reply.data_version });
    if (reply.more?.length) chatScrollTo(bubble.previousElementSibling ?? bubble);
    if (reply.condition) chatApply(reply.condition);
    if (reply.wording === "pending" && bubble) {
      // The table is already on screen; the LLM wording replaces the template sentence when it arrives.
      const later = await fetch("/api/wording", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ turn_id: reply.turn_id }) }).then(response => response.ok ? response.json() : null).catch(() => null);
      const line = bubble.querySelector(".chat-conclusion");
      if (later?.wording && line) {
        line.replaceChildren(...chatRich(later.wording.conclusion));
        line.after(...later.wording.reasons.map(reason => element("p", reason)));
      }
    }
  } catch (error) {
    waiting.remove();
    chatSay("bot", element("p", "서버에 닿지 못했습니다. 잠시 뒤 다시 시도해 주세요."));
  }
}

function chatScrollTo(node) {
  const log = byId("chat-log");
  log.scrollTop = node.offsetTop - 8;
  chatDown();
}

function chatDown() {
  const log = byId("chat-log");
  byId("chat-down").hidden = chat.view !== "talk" || log.scrollHeight - log.scrollTop - log.clientHeight < 90;
}

function chatSay(role, ...nodes) {
  const bubble = element("div", null, "chat-msg chat-" + role);
  if (role === "bot") bubble.append(chatMark());
  bubble.append(...nodes.flat().filter(Boolean));
  byId("chat-log").append(bubble);
  // An answer opens at the question it replies to, so a long table is read from its start.
  const before = bubble.previousElementSibling;
  chatScrollTo(role === "bot" && before?.classList.contains("chat-user") ? before : bubble);
  return bubble;
}

function chatTable(headers, rows, numeric) {
  const holder = element("div", null, "table-scroll chat-table");
  holder.id = "chat-table-" + (chat.tables = (chat.tables ?? 0) + 1);
  byId("chat-log").append(holder);
  table(holder.id, headers, rows, numeric);
  holder.remove();
  holder.removeAttribute("id");
  return holder;
}

function chatSetInput(id, value) {
  byId(id).value = value ?? "";
  byId(id).dispatchEvent(new Event(id.endsWith("select") || id === "current-plan" ? "change" : "input"));
}

function chatCurrent() {
  return model.items.find(row => row.id === byId("item-select").value) ?? null;
}

function chatStore(parsed) {
  // Leftover words count as a product name only when they match one, or when the question is a plain comparison.
  const found = parsed.itemQuery ? chatFind(model.items, parsed.itemQuery, parsed.text) : [];
  if (parsed.itemQuery && (found.length || parsed.intent === "compare")) {
    if (!found.length) {
      return chatSay("bot", element("p", "\"" + parsed.itemQuery + "\"와(과) 이름이 맞는 상품을 대시보드 범위(" + model.meta.decision_day + " 기준 "
        + number.format(model.items.length) + "개)에서 찾지 못했습니다. 이름 일부나 상품 코드로 다시 찾아 주세요. 이름이 맞다면 신상품이거나 직전 28일 판매·사전 조건을 충족하지 못해 기준수요 근거가 없는 상품입니다."));
    }
    if (found.length > 1) {
      return chatSay("bot", element("p", "어느 상품인가요? (" + found.length + "개 중 판매가 많은 순)"),
        chatChips(found.slice(0, 6).map(item => [item.name, item.id])));
    }
    byId("item-category").value = "전체";
    byId("item-search").value = found[0].name;      // the product list shows 300 rows at most; search so this one is in it
    renderItemOptions();
    chatSetInput("item-select", found[0].id);
    chat.limits = { stock: null, budget: null };
  }
  const item = chatCurrent();
  if (!item) return chatSay("bot", element("p", "어떤 상품을 볼까요? 상품 이름이나 코드를 알려 주세요."));
  if (parsed.plan) chatSetInput("current-plan", parsed.plan);
  for (const [field, id] of [["unitCost", "unit-cost"], ["sharePct", "supplier-share"], ["stock", "stock"], ["budget", "budget"]]) {
    if (parsed.patch[field] != null) chatSetInput(id, parsed.patch[field]);
  }
  // Only what the user said in the chat is a constraint; the values the screen prefills are not sent (설계 5.4).
  for (const field of ["stock", "budget"]) {
    if (parsed.patch[field] != null) chat.limits[field] = parsed.patch[field];
    if (parsed.clear.includes(field)) chat.limits[field] = null;
  }
  if (parsed.clear.includes("sharePct")) chatSetInput("supplier-share", "");
  const rows = options(item);
  // Stability numbers hold for the payload cost and an empty share input (each benefit's own default share).
  const defaults = numberInput("unit-cost") === item.cost && numberInput("supplier-share") == null;
  const verdict = chatJudge(item, rows, chat.limits, defaults);
  const by = Object.fromEntries(rows.map(row => [row.arm, row]));
  const lines = [];
  if (verdict.second) {
    lines.push("비교 가능 범위 안 1순위는 " + armNames[verdict.best] + ", 2순위는 " + armNames[verdict.second] + "이고 예상 이익 차이는 " + wonSigned(verdict.gap) + "입니다.");
    if (verdict.stable) {
      lines.push("이 차이의 95% 구간은 " + wonSigned(verdict.stable.low) + " ~ " + wonSigned(verdict.stable.high)
        + (verdict.certainty === "차이 불확실" ? "로 0을 포함해 차이가 불확실합니다. 두 안을 함께 검토하세요." : "로 0 밖입니다(모델 재학습 기준)."));
    } else lines.push(verdict.reason);
    const rounds = chatRounds(by[verdict.best].lift, by[verdict.second].lift);
    if (rounds && (verdict.certainty === "차이 불확실" || parsed.intent === "test_plan")) {
      lines.push("두 안을 구분하려면 혜택당 " + number.format(rounds) + "회차의 시험이 필요합니다(편의점 잡음 수준을 쓴 가정).");
    }
  } else if (verdict.best) {
    lines.push("비교 가능 범위 안의 대안은 " + armNames[verdict.best] + " 하나이고, 무행사 대비 예상 이익 차이는 " + wonSigned(by[verdict.best].gain) + "입니다. " + verdict.reason);
  } else lines.push(verdict.reason + " 각 혜택 값은 참고로만 보세요.");
  if (verdict.belowNoPromo) lines.push("1순위 대안도 무행사보다 예상 이익이 낮습니다.");
  const current = by[byId("current-plan").value];
  const rank = Object.fromEntries(verdict.ranked.map((arm, index) => [arm, index + 1]));
  const summary = { certainty: verdict.certainty, best: verdict.best && armNames[verdict.best], second: verdict.second && armNames[verdict.second],
    best_gain: verdict.best && wonSigned(by[verdict.best].gain), second_gain: verdict.second && wonSigned(by[verdict.second].gain),
    gap: verdict.second && wonSigned(verdict.gap), low: verdict.stable && wonSigned(verdict.stable.low), high: verdict.stable && wonSigned(verdict.stable.high),
    range: verdict.stable ? [verdict.stable.low, verdict.gap, verdict.stable.high] : null };
  const assumed = item.cost == null && unitPrice(item) ? Math.round(unitPrice(item) * .7) : null;
  const notes = ["원가 출처: " + (numberInput("unit-cost") === item.cost ? item.costSource : numberInput("unit-cost") === assumed ? "가정(정상가의 70%)" : "사용자 입력"),
    "협력사 분담률(가정): " + shareText(),
    ...(model.meta.unit_basis === "paid" ? ["예상 판매는 돈을 낸 수량입니다(증정분 제외)"] : []),
    chat.limits.stock == null && chat.limits.budget == null ? "제약 미입력" : "제약: " + [chat.limits.stock != null ? "재고 " + amount(chat.limits.stock, "units") : null,
      chat.limits.budget != null ? "예산 " + won(chat.limits.budget) : null].filter(Boolean).join(", "),
    "금액은 예상 차이이며 이익 개선을 보장하지 않습니다."];
  const parts = [element("p", item.name + " · 기준일 " + model.meta.decision_day, "chat-meta"), chatLead(lines.join(" ")), chatVerdict(summary),
    ...chatBenefits(rows.map(row => ({ arm: row.arm, name: armNames[row.arm], rank: rank[row.arm] ?? null, current: row === current,
      units: amount(row.units, "units"), gain: row.gain == null ? "—" : wonSigned(row.gain),
      vs: row.gain == null || current.gain == null ? "—" : wonSigned(row.gain - current.gain), badges: verdict.badges[row.arm] ?? [] })))];
  if (parsed.intent === "evidence") {
    const history = model.history[item.id] ?? [];
    if (history.length) {
      parts.push(element("h4", "이 상품의 과거 행사", "chat-h"), chatTable(["개시일", "혜택", "실제 판매", "실제 효과", "예측 오차"],
        history.map(([start, arm, actual, cf, pred]) => [start, armNames[arm] ?? arm, amount(actual, "units"), amount(actual - cf, "units", true),
          actual > 0 ? percent(100 * (pred / actual - 1)) : "—"]), [2, 3, 4]),
      element("p", "실제 효과 = 실제 판매 − 무행사 추정. 대조 내용은 화면 ④ 근거에 있습니다.", "chat-meta"));
    } else parts.push(element("p", "이 상품의 2025년 분석 행사가 없어, 같은 중분류·대분류 행사로 학습한 모델 값입니다. 화면 ④ 근거를 참고해 주세요."));
  }
  parts.push(chatNotes(notes), chatFollow());
  chatSay("bot", ...parts);
}

function chatHome(parsed) {
  const form = byId("scenario-form");
  for (const [field, value] of Object.entries(parsed.patch)) {
    if (form.elements[field]) form.elements[field].value = value;
  }
  renderScenario();
  if (!form.checkValidity()) return chatSay("bot", element("p", "입력값이 허용 범위를 벗어났습니다. 화면의 조건 입력을 확인해 주세요."));
  const input = Object.fromEntries([...new FormData(form)].map(([name, value]) => [name, Number(value)]));
  const rows = evaluateScenario(input);
  const ranked = rows.filter(row => !row.blockers.length).sort((a, b) => b.delta - a.delta);
  const text = !ranked.length ? "재고·예산·최소 공헌이익률을 모두 충족하는 대안이 없습니다."
    : "제약을 충족한 대안 중 1순위는 " + ranked[0].name + "이고 증분 공헌이익은 " + amount(ranked[0].delta, "revenue", true) + "입니다."
      + (ranked[1] ? " 차선안 " + ranked[1].name + "과의 차이는 " + amount(ranked[0].delta - ranked[1].delta, "revenue", true) + "입니다." : "");
  chatSay("bot", element("p", "홈쇼핑 가정 모드 · 기준 순주문 " + number.format(input.baseline) + "건 · 판매가 " + number.format(input.price) + "원", "chat-meta"),
    chatLead(text), ...chatHomeTable(rows.map(row => ({ name: row.name, orders: number.format(row.orders) + "건", delta: amount(row.delta, "revenue", true),
      margin: row.margin === null ? "—" : decimal.format(row.margin) + "%", badges: row.blockers.length ? [row.blockers.join("·") + " 미충족"] : [] }))),
    chatNotes(["모든 숫자는 입력 가정으로 계산한 값입니다.", "증가율 상태: 편의점 가정(카드 " + input.cardLift + "%, 사은품 " + input.giftLift + "%, 동시 " + input.combinedLift + "%)", "반품은 반영하지 않습니다."]));
}

function chatAsk(text) {
  if (!text.trim()) return;
  if (window.livePlanning?.active()) return window.livePlanning.ask(text);
  chatShow("talk");
  byId("chat-log").querySelectorAll(".chat-follow").forEach(node => node.remove());
  chatSay("user", element("p", text));
  if (broadcastDemo) return chatSay("bot", element("p", "방송 시연 가정", "chat-meta"), chatLead(broadcastReply(text)));
  if (chat.server) return chatServer(text);
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const parsed = chatParse(text, mode);
  if (parsed.intent === "unsupported") return chatSay("bot", element("p", parsed.unsupported));
  if (parsed.mode && parsed.mode !== mode) chatMode(parsed.mode);
  switchView("compare", false);
  ((parsed.mode ?? mode) === "home" ? chatHome : chatStore)(parsed);
}

// --- home, functions sheet, panel ---
function chatMode(mode) {
  const radio = document.querySelector('input[name="mode"][value="' + mode + '"]');
  if (!radio.checked) {
    radio.checked = true;
    setMode(mode);
  }
  switchView("compare", false);
}

function chatGuide(id) {
  const item = chatCurrent();
  const name = item?.name ?? "지금 보는 상품";
  if (id === "compare") {
    const top = [...model.items].filter(row => row.decision).sort((a, b) => b.base[0] - a.base[0]).slice(0, 3);
    const picks = [...new Map([item, ...top].filter(Boolean).map(row => [row.id, row])).values()].slice(0, 4);
    return ["어떤 상품의 혜택을 비교할까요? 상품 이름을 입력하거나 아래에서 고르세요.", picks.map(row => [row.name, row.name + " 혜택 뭐로 할까?"])];
  }
  if (id === "limits") {
    const budget = item ? Math.max(1, Math.round(item.base[1] * .15 / 10000)) : 50;
    const asks = [["재고 " + number.format(Math.round((item?.base[0] ?? 1000) * 2)) + "개면?"], ["예산 " + number.format(budget) + "만 원이면?"], ["분담률 30%로 바꾸면?"]];
    if (item?.cost) asks.push(["원가 " + number.format(Math.round(item.cost * 1.1 / 10) * 10) + "원이면?"]);
    return [name + "에 조건을 넣어 볼게요. 바꾼 값은 왼쪽 화면에도 반영됩니다.", asks];
  }
  if (id === "evidence") return [name + "의 추천 근거를 볼게요.", [["왜 그런지 근거는?"], ["이 상품 과거 행사는 어땠어?"]]];
  if (id === "home") {
    return ["카드 할인, 사은품, 동시 제공의 손익을 가정값으로 계산해요. 기준 주문, 판매가, 원가, 할인율을 말해 주세요.",
      [["홈쇼핑 카드 할인이랑 사은품 중 뭐가 나아?"], ["홈쇼핑 카드 할인율 7%, 사은품 원가 5천원이면?"], ["홈쇼핑 기준 주문 2천 건, 판매가 5만 원, 원가 3만 원"]]];
  }
  return ["1·2순위 차이가 불확실할 때 두 안을 구분하는 데 필요한 시험 회차를 계산해요.", [["몇 번 시험해야 구분돼?"]]];
}

function chatStart(id) {
  chat.feature = id;
  chatSheet(false);
  if (broadcastDemo) return chatAsk(chatFeatures.find(feature => feature.id === id).name);
  chatMode(id === "home" ? "home" : "store");
  chatShow("talk");
  byId("chat-log").querySelectorAll(".chat-follow").forEach(node => node.remove());
  const [text, asks] = chatGuide(id);
  const picks = chatChips(asks);
  picks.classList.add("chat-follow");
  chatSay("bot", element("p", text), picks);
}

function chatRenderHome() {
  const item = broadcastDemo ? { name: fixture.product } : chatCurrent();
  byId("chat-now-name").textContent = item?.name ?? "상품을 먼저 골라 주세요";
  byId("chat-now-go").disabled = !item;
  byId("chat-resume").hidden = !byId("chat-log").children.length;
}

function chatShow(view) {
  if (window.livePlanning?.active()) view = "talk";
  chat.view = view;
  byId("chat-home").hidden = view !== "home";
  byId("chat-log").hidden = view !== "talk";
  byId("chat-title").hidden = view !== "talk";
  if (view === "home") chatRenderHome();
  chatDown();
}

function chatReset() {
  byId("chat-log").replaceChildren();
  chat.conversation = null;
  chat.limits = { stock: null, budget: null };
  chat.feature = null;
  chatSheet(false);
  chatShow("home");
}

function chatSheet(open) {
  const scrim = byId("chat-scrim");
  scrim.hidden = !open;
  if (!open) return;
  const sheet = element("div", null, "chat-sheet");
  sheet.setAttribute("role", "dialog");
  sheet.setAttribute("aria-modal", "true");
  sheet.setAttribute("aria-label", "프로모션 AI 기능");
  sheet.append(element("div", null, "chat-grip"), element("h3", "프로모션 AI"));
  const inUse = chat.view === "talk" ? chat.feature ?? "compare" : null;
  const addRow = (icon, name, label, disabled, onClick) => {
    const row = element("div", null, "chat-sheet-row");
    const tile = element("span", null, "chat-tile");
    tile.append(chatIcon(icon));
    const button = element("button", label);
    button.type = "button";
    button.disabled = disabled;
    button.setAttribute("aria-label", name + " " + label);
    button.addEventListener("click", onClick);
    row.append(tile, element("span", name), button);
    sheet.append(row);
  };
  for (const feature of chatFeatures) {
    addRow(feature.icon, feature.name, feature.id === inUse ? "사용중" : "대화하기", feature.id === inUse, () => chatStart(feature.id));
  }
  addRow("plus", "새 대화 시작", "시작", !byId("chat-log").children.length, chatReset);
  const rules = element("ul");
  const notes = broadcastDemo ? ["혜택별 수치는 시연 가정입니다.", "확정한 회차와 현재 화면의 예상 반응을 기준으로 계산합니다."] : [
    "숫자는 분석 결과에서 계산하고, AI는 질문을 읽고 설명만 합니다.",
    chat.server ? "같은 질문도 대화 문맥에 따라 문장이 달라질 수 있습니다."
      : "지금은 데모입니다. 서버와 AI 없이 규칙으로 질문을 읽어, 문장을 바꾸면 못 알아들을 수 있습니다.",
    "금액은 예상 차이이며 이익 개선을 보장하지 않습니다.",
    "입력창에는 개인정보를 입력하지 마세요." + (chat.server ? " 질문 문장은 AI 공급자에게 전달됩니다." : ""),
    "기준일 " + model.meta.decision_day + " · 상품 " + number.format(model.items.length) + "개",
  ];
  rules.append(...notes.map(line => element("li", line)));
  sheet.append(rules);
  scrim.replaceChildren(sheet);
  sheet.querySelector("button:not(:disabled)")?.focus();
}

function chatOpen(open) {
  byId("chat-panel").hidden = !open;
  byId("chat-toggle").hidden = open;
  document.body.classList.toggle("chat-open", open);
  if (!open) return chatSheet(false);
  chatShow(chat.view ?? "home");
  if (matchMedia("(min-width: 641px)").matches) byId("chat-input").focus();
}

function initChat() {
  const toggle = element("button", null, "chat-toggle");
  toggle.id = "chat-toggle";
  toggle.type = "button";
  const toggleLabel = element("span", "프로모션 AI (데모)");
  toggle.append(chatMark(), toggleLabel);
  toggle.addEventListener("click", () => chatOpen(true));

  const panel = element("section", null, "chat-panel");
  panel.id = "chat-panel";
  panel.hidden = true;
  panel.setAttribute("aria-label", "프로모션 AI");

  const top = element("header", null, "chat-top");
  const heading = element("div", null, "chat-heading");
  const title = element("span", "프로모션 AI");
  title.id = "chat-title";
  const demo = element("span", "데모", "chat-demo");
  heading.append(title, demo);
  top.append(chatIconButton("back", "뒤로", () => (chat.view === "talk" ? chatShow("home") : chatOpen(false))), heading,
    chatIconButton("more", "기능 더 보기", () => chatSheet(true)), chatIconButton("close", "닫기", () => chatOpen(false)));

  const home = element("div", null, "chat-home");
  home.id = "chat-home";
  const brand = element("div", null, "chat-brand");
  brand.append(chatMark(), element("span", "프로모션 AI"));
  const menu = element("div", null, "chat-menu");
  chatFeatures.forEach((feature, index) => {
    const button = element("button", null, index === 0 ? "lead" : null);
    button.type = "button";
    button.append(chatIcon(feature.icon), element("span", feature.name));
    if (feature.note) button.append(element("small", feature.note));
    button.addEventListener("click", () => chatStart(feature.id));
    menu.append(button);
  });
  const resume = element("button", "진행 중인 대화로 돌아가기", "chat-resume");
  resume.id = "chat-resume";
  resume.type = "button";
  resume.addEventListener("click", () => chatShow("talk"));
  const now = element("div", null, "chat-now");
  const nowText = element("div");
  const nowName = element("strong");
  nowName.id = "chat-now-name";
  nowText.append(element("span", "지금 보는 상품"), nowName);
  const nowGo = element("button", "비교하기");
  nowGo.id = "chat-now-go";
  nowGo.type = "button";
  nowGo.addEventListener("click", () => {
    if (broadcastDemo) return chatStart("uplift");
    chat.feature = "compare";
    chatMode("store");
    chatAsk(chatCurrent().name + " 혜택 뭐로 할까?");
  });
  now.append(nowText, nowGo);
  home.append(brand, element("h2", broadcastDemo ? "이 방송에서 무엇을 비교할까요?" : "어떤 혜택을 검토할까요?"), menu, resume, element("div", null, "chat-home-gap"), now);

  const log = element("div");
  log.id = "chat-log";
  log.hidden = true;
  log.setAttribute("aria-live", "polite");
  log.addEventListener("scroll", chatDown, { passive: true });
  const down = chatIconButton("down", "맨 아래로", () => { log.scrollTop = log.scrollHeight; }, "chat-down");
  down.id = "chat-down";
  down.hidden = true;
  const stage = element("div", null, "chat-stage");
  stage.append(home, log, down);

  const form = element("form", null, "chat-form");
  const input = element("input");
  input.id = "chat-input";
  input.placeholder = broadcastDemo ? "쿠폰·적립·사은품의 손익을 물어보세요" : "상품이나 혜택을 물어보세요";
  input.autocomplete = "off";
  input.setAttribute("aria-label", "질문 입력");
  const send = element("button");
  send.setAttribute("aria-label", "보내기");
  send.append(chatIcon("send"));
  form.append(input, send);
  input.addEventListener("input", () => form.classList.toggle("ready", Boolean(input.value.trim())));
  form.addEventListener("submit", event => {
    event.preventDefault();
    chatAsk(input.value);
    input.value = "";
    form.classList.remove("ready");
  });

  const scrim = element("div", null, "chat-scrim");
  scrim.id = "chat-scrim";
  scrim.hidden = true;
  scrim.addEventListener("click", event => { if (event.target === scrim) chatSheet(false); });
  panel.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    if (!scrim.hidden) chatSheet(false);
    else if (!window.livePlanning?.isSearch()) chatOpen(false);
  });

  panel.append(top, stage, form, scrim);
  document.body.append(panel, toggle);
  chatShow("home");
  if (broadcastDemo) {
    if (matchMedia("(min-width: 1180px)").matches) {
      panel.hidden = false;
      toggle.hidden = true;
      document.body.classList.add("chat-open");
    }
    return;
  }
  byId("item-select").addEventListener("change", () => { if (chat.view === "home") chatRenderHome(); });
  for (const id of ["current-plan", "stock", "budget", "unit-cost", "supplier-share"]) {
    const mark = event => { if (event.isTrusted) chat.dirty.add(id); };      // typed by the user, not set by this script
    byId(id).addEventListener("input", mark);
    byId(id).addEventListener("change", mark);
  }
  // With an agent server that has an LLM, questions go to it; otherwise the panel stays in demo mode.
  fetch("/api/meta").then(response => response.ok ? response.json() : null).then(meta => {
    if (!meta?.llm) return;
    chat.server = true;
    toggleLabel.textContent = "프로모션 AI";
    demo.hidden = true;
  }).catch(() => {});
}

if (broadcastDemo || window.MODEL_DATA?.items?.length) initChat();
