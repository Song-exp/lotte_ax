"use strict";

(() => {
  const at = id => document.getElementById(id);
  const mode = at("planning-mode");
  const panel = at("chat-panel");
  const log = at("chat-log");
  const endpoint = "/api/demo/";
  const isSearch = () => mode.value === "live";
  const active = () => isSearch() || current !== null;
  const localFile = location.protocol === "file:";
  let current = null, openingSelection = false;
  let sliderTimer;
  let request, chatRequest, animation, legacy, retryAction;
  let savedNodes = [];
  const history = [];
  const quickActions = ["live-browse","live-explain","live-other","live-manual"];

  async function api(path, body, signal) {
    let response;
    try {
      response = await fetch(endpoint + path, {
        method: body ? "POST" : "GET", credentials: "same-origin", cache: "no-store", signal,
        headers: body ? {"Content-Type": "application/json"} : {},
        body: body ? JSON.stringify(body) : undefined
      });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new Error("모델 서버에 연결할 수 없습니다. 서버 주소와 연결 상태를 확인해 주세요.");
    }
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      throw new Error(typeof data?.error === "string" ? data.error :
        "모델 API를 사용할 수 없습니다. 예측 서버에서 대시보드를 열어 주세요. (HTTP " + response.status + ")");
    }
    return data;
  }

  function planCard(plan, select) {
    const button = element("button", null, "live-plan-card");
    button.type = "button";
    button.dataset.broadcastId = String(plan.broadcast_id);
    const date = plan.starts_at?.slice(0, 10);
    const goal = plan.target_net_sales_krw;
    button.append(
      element("span", [plan.channel, plan.category_name, date].filter(Boolean).join(" · "), "live-card-meta"),
      element("strong", plan.product, "live-card-title"),
      element("span", "방송 " + plan.broadcast_id, "live-card-meta"),
      element("span", "매출 목표 " + (goal == null ? "—" : goal.toLocaleString("ko-KR") + "원"), "live-card-goal")
    );
    button.addEventListener("click", () => select(plan.broadcast_id));
    return button;
  }

  function record(role, text, cards = []) {
    const turn = {role, text:text.slice(0, 500)};
    if (cards.length) turn.broadcast_ids = cards.slice(0, 10).map(p => p.broadcast_id);
    history.push(turn);
    if (history.length > 12) history.shift();
  }

  function say(role, text, cards = [], source = "") {
    const list = cards.length ? element("ul", null, "live-cards") : null;
    for (const plan of cards) {
      const item = element("li");
      item.append(planCard(plan, choosePlan));
      list.append(item);
    }
    record(role === "bot" ? "assistant" : "user", text, cards);
    return chatSay(role, ...text.split("\n\n").map(line => element("p", line)), list, source ? element("small", source, "chat-meta") : null);
  }

  function begin() {
    clearTimeout(sliderTimer);
    request?.abort();
    chatRequest?.abort();
    chatRequest = null;
    request = new AbortController();
    return request;
  }

  function showStatus(text = "", retry = null) {
    at("live-status").textContent = text;
    at("live-retry").hidden = !retry;
    retryAction = retry;
  }

  function configureChat(waiting = false) {
    const input = at("chat-input");
    input.maxLength = 2000;
    input.disabled = waiting || localFile;
    input.closest("form").querySelector("button").disabled = input.disabled;
    for (const id of quickActions) at(id).disabled = input.disabled;
    input.placeholder = waiting ? "응답을 기다리고 있습니다" : isSearch()
      ? "상품명, 채널 또는 혜택으로 기획안 찾기" : "화면 수치를 물어보거나 다른 기획안 찾기";
  }

  function setExpanded(expanded) {
    document.body.dataset.chatExpanded = String(expanded);
    const button = at("live-expand-chat");
    button.setAttribute("aria-expanded", String(expanded));
    button.textContent = expanded ? "대화 줄이기" : "대화 펼치기";
  }

  function stopDocking() {
    animation?.cancel();
    animation = null;
    delete document.body.dataset.chatDocking;
  }

  function dock(from) {
    stopDocking();
    document.body.append(panel);
    document.body.dataset.liveSelected = "true";
    setExpanded(false);
    chatOpen(true);
    // The input is focused by the original desktop chat. Return focus to the panel title
    // so mobile keyboards stay closed and keyboard users can continue from the same thread.
    at("chat-title").focus({preventScroll:true});
    if (!from || !panel.animate || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const to = panel.getBoundingClientRect();
    if (!from.width || !from.height || !to.width || !to.height) return;
    const initial = "translate(" + (from.left-to.left) + "px," + (from.top-to.top) + "px) scale(" +
      (from.width/to.width) + "," + (from.height/to.height) + ")";
    document.body.dataset.chatDocking = "true";
    const running = panel.animate([{transform:initial, transformOrigin:"top left"}, {transform:"none", transformOrigin:"top left"}],
      {duration:420, easing:"cubic-bezier(.22,.72,.2,1)"});
    animation = running;
    running.finished.then(() => {
      if (animation === running) stopDocking();
    }, () => {});
  }

  async function choosePlan(id, direct = false) {
    if ((!active() && !direct) || localFile) return;
    const turn = begin();
    const bid = Number(id);
    showStatus("선택한 방송을 불러오고 있습니다.");
    configureChat(true);
    try {
      const [detail, forecast] = await Promise.all([api("plans/" + encodeURIComponent(bid), null, turn.signal),
        api("predict", {broadcast_id:bid, setting:"factual"}, turn.signal)]);
      if (turn !== request) return;
      if (detail.plan?.broadcast_id !== bid || forecast.broadcast_id !== bid || forecast.setting !== "factual") throw new Error("선택한 방송과 서버 응답이 일치하지 않습니다.");
      const start = isSearch() ? panel.getBoundingClientRect() : null;
      if (isSearch()) {
        openingSelection = true;
        try {
          mode.value = "simulator";
          mode.dispatchEvent(new Event("change"));
        } finally { openingSelection = false; }
      }
      current = detail.plan;
      window.simulatorBinding.attach(detail, forecast, calculate);
      at("simulator-entry").hidden = true;
      if (direct) {
        enterDemoChat();
        document.body.dataset.liveSelected = "true";
        chatOpen(false);
        configureChat();
        showStatus();
        return;
      }
      const selected = current.product + " · 방송 " + bid + " 선택";
      record("user", selected, [current]);
      chatSay("user", element("p", selected));
      configureChat();
      showStatus();
      dock(start);
    } catch (error) {
      if (turn !== request) return;
      if (direct) {
        showEntry(error.message, true);
        return;
      }
      say("bot", error.message);
      showStatus(error.message, () => choosePlan(bid));
      configureChat();
    }
  }

  function showEntry(message, retry = false) {
    at("simulator-entry").hidden = false;
    at("simulator-entry-message").textContent = message;
    at("simulator-entry-retry").hidden = !retry;
  }

  // Every entry uses a broadcast with pre-treatment features for the fitted TV model.
  async function openSimulator() {
    if (localFile) {
      showEntry("상단의 ‘전체 챗봇 열기’에서 방송을 선택해 주세요.");
      return;
    }
    showEntry("방송 기획안과 집행 결과를 불러오고 있습니다.");
    const turn = begin();
    try {
      const catalog = await api("plans", null, turn.signal);
      if (turn !== request) return;
      const selected = catalog.plans.reduce((best, p) => !best || p.effect_rank < best.effect_rank ? p : best, null);
      if (!selected) throw new Error("비교할 방송 기획안이 없습니다.");
      await choosePlan(selected.broadcast_id, true);
    } catch (error) {
      if (turn === request) showEntry(error.message, true);
    }
  }

  function calculate(value) {
    if (!current) return;
    const turn = begin(), bid = current.broadcast_id;
    configureChat();
    if (value === null) return;
    window.simulatorBinding.pending(value);
    if (typeof value !== "string") sliderTimer = setTimeout(() => runPrediction(turn,bid,value),120);
    else runPrediction(turn,bid,value);
  }

  async function runPrediction(turn,bid,value) {
    const custom = typeof value !== "string";
    try {
      const payload = custom ? {broadcast_id:bid,proposal:value} : {broadcast_id:bid,setting:value};
      const forecast = await api("predict", payload, turn.signal);
      if (turn !== request) return;
      if (forecast.broadcast_id !== bid || forecast.setting !== (custom ? "custom" : value)) throw new Error("혜택 설정과 서버 응답이 일치하지 않습니다.");
      window.simulatorBinding.update(forecast,custom);
    } catch (error) {
      if (turn === request) window.simulatorBinding.error(error.message);
    }
  }

  async function ask(raw) {
    const text = raw.trim();
    if (!text || localFile || chatRequest || !active() || at("chat-input").disabled) return;
    const screen = current ? window.simulatorBinding.chatContext() : {};
    const financialNote = screen.setting ? window.simulatorBinding.costAndThreshold(text) : "";
    const turn = new AbortController(), earlier = history.slice();
    chatRequest = turn;
    say("user", text);
    configureChat(true);
    const waiting = chatSay("bot", element("p", "질문을 확인하고 있습니다."));
    try {
      const response = await api("chat", {message:text, ...screen, history:earlier}, turn.signal);
      if (turn !== chatRequest) return;
      if (!response.answer) throw new Error("채팅 응답을 읽을 수 없습니다.");
      const extra = response.plans ? "" : financialNote;
      const source = (response.tool_calls?.includes("explain_dashboard") || extra) && screen.setting ? "현재 화면 기준"
        : response.plans ? "시연 DB 조회" : "";
      const answer = extra && response.tool_calls?.includes("explain_dashboard")
        ? response.answer + "\n\n" + extra : extra || response.answer;
      say("bot", answer, response.plans ?? [], source);
      showStatus();
    } catch (error) {
      if (turn === chatRequest) {
        say("bot", error.message);
        showStatus("", () => ask(text));
      }
    } finally {
      waiting.remove();
      if (turn === chatRequest) {
        chatRequest = null;
        configureChat();
      }
    }
  }

  function enterDemoChat() {
    const input = at("chat-input"), badge = panel.querySelector(".chat-demo");
    const toggle = at("chat-toggle").lastElementChild;
    if (!legacy) {
      legacy = {nodes:Array.from(log.childNodes), title:at("chat-title").textContent, label:toggle.textContent, badge:badge.textContent,
        placeholder:input.placeholder, value:input.value, view:chat.view, open:!panel.hidden};
      log.replaceChildren(...savedNodes);
      savedNodes = [];
      input.value = "";
      at("chat-title").textContent = "기획안 대화";
      toggle.textContent = "기획안 대화";
      badge.textContent = "시연 방송";
    }
    chatSheet(false);
    chatShow("talk");
    configureChat();
  }

  function leaveDemoChat() {
    if (!legacy) return;
    const input = at("chat-input");
    document.body.append(panel);
    savedNodes = Array.from(log.childNodes);
    log.replaceChildren(...legacy.nodes);
    input.value = legacy.value;
    input.placeholder = legacy.placeholder;
    input.disabled = input.closest("form").querySelector("button").disabled = false;
    at("chat-title").textContent = legacy.title;
    at("chat-toggle").lastElementChild.textContent = legacy.label;
    panel.querySelector(".chat-demo").textContent = legacy.badge;
    chatShow(legacy.view);
    chatOpen(legacy.open);
    legacy = null;
  }

  function changeMode() {
    if (openingSelection) return;
    clearTimeout(sliderTimer);
    request?.abort();
    request = null;
    chatRequest?.abort();
    chatRequest = null;
    stopDocking();
    if (current) window.simulatorBinding.clear();
    current = null;
    delete document.body.dataset.liveSelected;
    delete document.body.dataset.chatExpanded;
    showStatus();
    at("simulator-entry").hidden = true;
    if (!isSearch()) {
      leaveDemoChat();
      openSimulator();
      return;
    }
    enterDemoChat();
    at("live-thread").append(panel);
    document.body.classList.remove("chat-open");
    panel.hidden = false;
    at("chat-toggle").hidden = true;
    at("live-file").hidden = at("live-launch").hidden = !localFile;
    at("live-browse").disabled = localFile;
    if (!log.childElementCount) chatSay("bot", element("p","어떤 기획안을 찾으시나요? 상품이나 키워드를 입력해 주세요."));
  }

  const expand = element("button", "대화 펼치기");
  expand.id = "live-expand-chat";
  expand.type = "button";
  expand.setAttribute("aria-controls", "chat-log");
  expand.addEventListener("click", () => setExpanded(document.body.dataset.chatExpanded !== "true"));
  panel.querySelector(".chat-top").append(expand);
  at("chat-title").tabIndex = -1;
  panel.insertBefore(at("live-actions"), panel.querySelector(".chat-form"));
  window.livePlanning = {active, ask, isSearch};
  at("goal-input").addEventListener("input", () => {
    if (!current || !chatRequest) return;
    chatRequest.abort();
    chatRequest = null;
    configureChat();
  });
  mode.addEventListener("change", changeMode);
  for (const id of quickActions) {
    const button = at(id);
    button.addEventListener("click", () => ask(button.textContent));
  }
  at("live-retry").addEventListener("click", () => retryAction?.());
  at("simulator-entry-retry").addEventListener("click", openSimulator);
  at("live-launch").hidden = !localFile;
  mode.value = new URLSearchParams(location.search).get("mode") === "simulator" ? "simulator" : "live";
  mode.dispatchEvent(new Event("change"));
})();
