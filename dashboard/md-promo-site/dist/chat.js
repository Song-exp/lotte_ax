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

const chat = { limits: { stock: null, budget: null }, server: false, conversation: null, sentItem: null, dirty: new Set() };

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

function chatRender(reply) {
  if (reply.error || reply.type === "error") return chatSay("bot", element("p", reply.error ?? reply.text));
  if (reply.type === "clarify") {
    const picks = element("div", null, "chat-chips");
    for (const item of reply.candidates ?? []) {
      const button = element("button", item.name);
      button.type = "button";
      button.addEventListener("click", () => chatAsk(item.id));
      picks.append(button);
    }
    return chatSay("bot", element("p", reply.text), picks);
  }
  const answer = reply.answer;
  const parts = [element("p", answer.conclusion, "chat-conclusion"), ...answer.reasons.map(text => element("p", text))];
  if (reply.title) parts.unshift(element("p", reply.title, "chat-meta"));
  for (const quote of answer.quotes ?? []) {
    // A method question is answered with document sections quoted as written, and how the review says to read them now.
    parts.push(element("p", quote.doc + " · " + quote.heading, "chat-meta"), element("div", quote.text + (quote.truncated ? " …" : ""), "chat-quote"));
    for (const fix of quote.corrections) parts.push(element("p", "검토 뒤 고쳐 읽기: " + fix.now, "chat-fix"));
  }
  const marks = row => {
    const holder = element("span");
    holder.append(...row.badges.map(label => badge(label, label === "가정" ? null : "warn")));
    if (!row.badges.length && row.arm !== "none") holder.append(badge("범위 안", "good"));
    return holder;
  };
  if (answer.table.length && "orders" in answer.table[0]) {
    parts.push(chatTable(["혜택", "순주문", "증분 공헌이익", "공헌이익률", "표시"],
      answer.table.map(row => [row.name, row.orders, row.delta, row.margin, marks(row)]), [1, 2, 3]));
  } else if (answer.table.length) {
    parts.push(chatTable(["혜택", "순위", "예상 판매", "증분 이익", "현재안 대비", "표시"],
      answer.table.map(row => [row.name + (row.current ? " (현재안)" : ""), row.rank ?? "—", row.units, row.gain, row.vs_current, marks(row)]), [1, 2, 3, 4]));
  }
  if (answer.evidence) {
    // An evidence question also gets this product's past events and the diagnosis of the top benefits.
    if (answer.evidence.history.length) {
      parts.push(element("p", "이 상품의 과거 분석 행사 (실제 효과 = 실제 판매 − 무행사 추정)", "chat-meta"),
        chatTable(["개시일", "혜택", "실제 판매", "실제 효과", "예측 오차"],
          answer.evidence.history.map(row => [row.start, row.name, row.units, row.effect, row.pred_error]), [2, 3, 4]));
    } else parts.push(element("p", answer.evidence.note));
    for (const line of answer.evidence.diagnosis) parts.push(element("p", line, "chat-meta"));
  }
  parts.push(element("p", [...answer.caveats, "데이터 " + reply.data_version].join(" · "), "chat-notes"));
  if (reply.turn_id != null) {
    // Whether the answer helped is kept with the turn; unhelpful ones seed the next evaluation set.
    const ask = element("div", null, "chat-chips");
    for (const [label, helpful] of [["도움이 됐어요", true], ["아니에요", false]]) {
      const button = element("button", label);
      button.type = "button";
      button.addEventListener("click", async () => {
        const done = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ turn_id: reply.turn_id, helpful }) }).then(response => response.ok).catch(() => false);
        ask.replaceChildren(element("span", done ? "기록했습니다." : "기록하지 못했습니다.", "chat-meta"));
      });
      ask.append(button);
    }
    parts.push(ask);
  }
  return chatSay("bot", ...parts);
}

async function chatServer(text) {
  const waiting = element("div", "답을 만들고 있습니다…", "chat-msg chat-bot chat-meta");
  byId("chat-log").append(waiting);
  try {
    const response = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: chat.conversation, message: text, screen: chatScreen() }) });
    const reply = await response.json();
    waiting.remove();
    if (reply.conversation_id) chat.conversation = reply.conversation_id;
    const bubble = chatRender(reply);
    for (const extra of reply.more ?? []) chatRender({ type: "answer", answer: extra.answer, title: extra.item, data_version: reply.data_version });
    if (reply.condition) chatApply(reply.condition);
    if (reply.wording === "pending" && bubble) {
      // The table is already on screen; the LLM wording replaces the template sentence when it arrives.
      const later = await fetch("/api/wording", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ turn_id: reply.turn_id }) }).then(response => response.ok ? response.json() : null).catch(() => null);
      const line = bubble.querySelector(".chat-conclusion");
      if (later?.wording && line) {
        line.textContent = later.wording.conclusion;
        line.after(...later.wording.reasons.map(text => element("p", text)));
      }
    }
  } catch (error) {
    waiting.remove();
    chatSay("bot", element("p", "서버에 닿지 못했습니다. 잠시 뒤 다시 시도해 주세요."));
  }
}

function chatSay(role, ...nodes) {
  const bubble = element("div", null, "chat-msg chat-" + role);
  bubble.append(...nodes);
  byId("chat-log").append(bubble);
  bubble.scrollIntoView({ block: "end" });
  return bubble;
}

function chatTable(headers, rows, numeric) {
  const holder = element("div", null, "table-scroll chat-table");
  holder.id = "chat-table-" + byId("chat-log").children.length;
  byId("chat-log").append(holder);
  table(holder.id, headers, rows, numeric);
  holder.remove();
  return holder;
}

function chatSetInput(id, value) {
  byId(id).value = value ?? "";
  byId(id).dispatchEvent(new Event(id.endsWith("select") || id === "current-plan" ? "change" : "input"));
}

function chatStore(parsed) {
  // Leftover words count as a product name only when they match one, or when the question is a plain comparison.
  const found = parsed.itemQuery ? chatFind(model.items, parsed.itemQuery, parsed.text) : [];
  if (parsed.itemQuery && (found.length || parsed.intent === "compare")) {
    if (!found.length) {
      return chatSay("bot", element("p", "\"" + parsed.itemQuery + "\"은(는) 대시보드 범위(" + model.meta.decision_day + " 기준 "
        + number.format(model.items.length) + "개)에서 찾지 못했습니다. 신상품이거나 직전 28일 판매·사전 조건을 충족하지 못한 상품일 수 있어, 기준수요 근거가 없습니다."));
    }
    if (found.length > 1) {
      const picks = element("div", null, "chat-chips");
      for (const item of found.slice(0, 6)) {
        const button = element("button", item.name);
        button.type = "button";
        button.addEventListener("click", () => chatAsk(item.id));
        picks.append(button);
      }
      return chatSay("bot", element("p", "어느 상품인가요? (" + found.length + "개 중 판매가 많은 순)"), picks);
    }
    byId("item-category").value = "전체";
    byId("item-search").value = found[0].name;      // the product list shows 300 rows at most; search so this one is in it
    renderItemOptions();
    chatSetInput("item-select", found[0].id);
    chat.limits = { stock: null, budget: null };
  }
  const item = model.items.find(row => row.id === byId("item-select").value);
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
  const rows = options(item);
  if (parsed.clear.includes("sharePct")) chatSetInput("supplier-share", "");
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
  const answer = chatTable(["혜택", "순위", "예상 판매", "증분 이익", "현재안 대비", "표시"], rows.map(row => {
    const marks = element("span");
    marks.append(...(verdict.badges[row.arm] ?? []).map(label => badge(label, "warn")));
    if (row.arm !== "none" && !(verdict.badges[row.arm] ?? []).length) marks.append(badge("범위 안", "good"));
    return [armNames[row.arm] + (row === current ? " (현재안)" : ""), rank[row.arm] ?? "—", amount(row.units, "units"),
      row.gain == null ? "—" : wonSigned(row.gain), row.gain == null || current.gain == null ? "—" : wonSigned(row.gain - current.gain), marks];
  }), [1, 2, 3, 4]);
  const assumed = item.cost == null && unitPrice(item) ? Math.round(unitPrice(item) * .7) : null;
  const notes = ["원가 출처: " + (numberInput("unit-cost") === item.cost ? item.costSource : numberInput("unit-cost") === assumed ? "가정(정상가의 70%)" : "사용자 입력"),
    "협력사 분담률(가정): " + shareText(),
    ...(model.meta.unit_basis === "paid" ? ["예상 판매는 돈을 낸 수량입니다(증정분 제외)"] : []),
    chat.limits.stock == null && chat.limits.budget == null ? "제약 미입력" : "제약: " + [chat.limits.stock != null ? "재고 " + amount(chat.limits.stock, "units") : null,
      chat.limits.budget != null ? "예산 " + won(chat.limits.budget) : null].filter(Boolean).join(", "),
    "금액은 예상 차이이며 이익 개선을 보장하지 않습니다."];
  const parts = [element("p", item.name + " · 기준일 " + model.meta.decision_day, "chat-meta"), element("p", lines.join(" ")), answer];
  if (parsed.intent === "evidence") {
    const history = model.history[item.id] ?? [];
    parts.push(element("p", history.length
      ? "이 상품의 2025년 분석 행사 " + history.length + "건: " + history.map(([start, arm, actual, cf]) => start + " " + (armNames[arm] ?? arm) + " " + amount(actual - cf, "units", true)).join(", ") + " (실제 − DiD 무행사 추정). 화면 ④ 근거에 대조 내용이 있습니다."
      : "이 상품의 2025년 분석 행사가 없어, 같은 중분류·대분류 행사로 학습한 모델 값입니다. 화면 ④ 근거를 참고해 주세요."));
  }
  parts.push(element("p", notes.join(" · "), "chat-notes"));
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
  const answer = chatTable(["혜택", "순주문", "증분 공헌이익", "공헌이익률", "제약"], rows.map(row => [row.name, number.format(row.orders) + "건",
    amount(row.delta, "revenue", true), row.margin === null ? "—" : decimal.format(row.margin) + "%",
    row.blockers.length ? badge(row.blockers.join("·") + " 미충족", "warn") : badge("충족", "good")]), [1, 2, 3]);
  chatSay("bot", element("p", "홈쇼핑 가정 모드 · 기준 순주문 " + number.format(input.baseline) + "건 · 판매가 " + number.format(input.price) + "원", "chat-meta"),
    element("p", text), answer,
    element("p", "모든 숫자는 입력 가정으로 계산한 값입니다 · 증가율 상태: 편의점 가정(카드 " + input.cardLift + "%, 사은품 " + input.giftLift + "%, 동시 " + input.combinedLift + "%) · 반품은 반영하지 않습니다.", "chat-notes"));
}

function chatAsk(text) {
  if (!text.trim()) return;
  chatSay("user", element("p", text));
  if (chat.server) return chatServer(text);
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const parsed = chatParse(text, mode);
  if (parsed.intent === "unsupported") return chatSay("bot", element("p", parsed.unsupported));
  if (parsed.mode && parsed.mode !== mode) {
    document.querySelector('input[name="mode"][value="' + parsed.mode + '"]').checked = true;
    setMode(parsed.mode);
  }
  switchView("compare", false);
  ((parsed.mode ?? mode) === "home" ? chatHome : chatStore)(parsed);
}

function initChat() {
  const style = element("style", `
    .chat-toggle{position:fixed;right:20px;bottom:20px;z-index:30;padding:12px 18px;border:0;border-radius:999px;background:var(--accent);color:#fff;font:inherit;font-weight:700;cursor:pointer;box-shadow:0 6px 18px #1e325033}
    .chat-panel{position:fixed;right:20px;bottom:76px;z-index:30;width:min(460px,calc(100vw - 32px));height:min(640px,calc(100vh - 110px));display:flex;flex-direction:column;background:var(--surface);border:1px solid var(--line);border-radius:14px;box-shadow:0 12px 32px #1e325033;overflow:hidden}
    .chat-panel[hidden]{display:none}
    .chat-head{padding:12px 16px;background:var(--nav);color:#fff}.chat-head strong{display:block}.chat-head span{font-size:12px;opacity:.8}
    #chat-log{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px;background:var(--canvas)}
    .chat-msg{max-width:100%;padding:10px 12px;border-radius:12px;font-size:14px;line-height:1.55}.chat-msg p{margin:0 0 6px}.chat-msg p:last-child{margin:0}
    .chat-user{align-self:flex-end;background:var(--accent);color:#fff}.chat-bot{align-self:stretch;background:var(--surface);border:1px solid var(--line)}
    .chat-meta{font-size:12px;color:var(--muted)}.chat-notes{font-size:12px;color:var(--muted);border-top:1px solid var(--line);padding-top:6px}
    .chat-table{margin:6px 0;font-size:12px}.chat-table th,.chat-table td{padding:5px 6px;white-space:nowrap}
    .chat-quote{white-space:pre-wrap;font-size:12px;border-left:3px solid var(--line);padding:4px 0 4px 10px;margin:4px 0;max-height:220px;overflow:auto}
    .chat-fix{font-size:12px;color:var(--warn);background:var(--warn-soft);padding:4px 8px;border-radius:6px}
    .chat-chips{display:flex;flex-wrap:wrap;gap:6px;padding:8px 14px;border-top:1px solid var(--line)}.chat-msg .chat-chips{padding:6px 0 0;border:0}
    .chat-chips button{padding:5px 10px;border:1px solid var(--line);border-radius:999px;background:var(--surface);color:var(--ink);font:inherit;font-size:12px;cursor:pointer}
    .chat-form{display:flex;gap:8px;padding:10px 14px;border-top:1px solid var(--line)}.chat-form input{flex:1;min-width:0;padding:9px 10px;border:1px solid var(--line);border-radius:8px;font:inherit}
    .chat-form button{padding:9px 14px;border:0;border-radius:8px;background:var(--data);color:#fff;font:inherit;font-weight:700;cursor:pointer}`);
  document.head.append(style);
  const toggle = element("button", "프로모션 챗봇 (데모)", "chat-toggle");
  toggle.type = "button";
  const panel = element("section", null, "chat-panel");
  panel.hidden = true;
  panel.setAttribute("aria-label", "프로모션 비교 챗봇");
  const head = element("div", null, "chat-head");
  head.append(element("strong", "프로모션 비교 챗봇"), element("span", "데모 · 서버와 LLM 없이 규칙으로 질문을 읽고, 화면과 같은 계산식으로 답합니다"));
  const log = element("div");
  log.id = "chat-log";
  log.setAttribute("aria-live", "polite");
  const chips = element("div", null, "chat-chips");
  const top = [...model.items].filter(item => item.decision).sort((a, b) => b.base[0] - a.base[0])[0] ?? model.items[0];
  for (const text of [top.name + " 혜택 뭐로 할까?", "재고 " + number.format(Math.round(top.base[0] * 2)) + "개면?", "왜 그런지 근거는?", "몇 번 시험해야 구분돼?",
    "분담률 30%로 바꾸면?", "홈쇼핑 카드 할인율 7%, 사은품 원가 5천원이면?", "쇼호스트 바꾸면?"]) {
    const button = element("button", text);
    button.type = "button";
    button.addEventListener("click", () => chatAsk(text));
    chips.append(button);
  }
  const form = element("form", null, "chat-form");
  const input = element("input");
  input.placeholder = "예: 상품 이름 + 혜택 뭐로 할까?";
  input.setAttribute("aria-label", "질문 입력");
  const send = element("button", "보내기");
  form.append(input, send);
  form.addEventListener("submit", event => {
    event.preventDefault();
    chatAsk(input.value);
    input.value = "";
  });
  panel.append(head, log, chips, form);
  toggle.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    if (!panel.hidden) input.focus();
  });
  document.body.append(panel, toggle);
  for (const id of ["current-plan", "stock", "budget", "unit-cost", "supplier-share"]) {
    const mark = event => { if (event.isTrusted) chat.dirty.add(id); };      // typed by the user, not set by this script
    byId(id).addEventListener("input", mark);
    byId(id).addEventListener("change", mark);
  }
  // With an agent server that has an LLM, questions go to it; otherwise the panel stays in demo mode.
  fetch("/api/meta").then(response => response.ok ? response.json() : null).then(meta => {
    if (!meta?.llm) return;
    chat.server = true;
    toggle.textContent = "프로모션 챗봇";
    head.lastChild.textContent = "에이전트 연결됨 · 숫자는 화면과 같은 분석 결과에서 나옵니다";
  }).catch(() => {});
  chatSay("bot", element("p", "상품 하나의 혜택 대안을 비교합니다. 아래 예시를 누르거나 직접 물어보세요. 답의 숫자는 왼쪽 화면과 같은 계산이고, 채팅에서 바꾼 조건은 화면 입력칸에도 반영됩니다."));
}

if (window.MODEL_DATA?.items?.length) initChat();
