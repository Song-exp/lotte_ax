"use strict";

(() => {
  const { groups, cases, replay } = window.PLAN_REFERENCE_DATA;
  const form = byId("planning-form");
  const mode = byId("planning-mode");
  const channel = byId("planning-channel");
  const group = byId("planning-group");
  const saleDate = byId("planning-sale-date");
  const cutoff = byId("reference-cutoff");
  const includeYears = byId("reference-year");
  const publishedOnly = byId("reference-known");
  const more = byId("reference-more");
  const example = byId("planning-example");
  const koreanDate = new Intl.DateTimeFormat("ko-KR", { month: "long", day: "numeric", weekday: "short", timeZone: "Asia/Seoul" });
  const weekdayLabel = new Intl.DateTimeFormat("ko-KR", { weekday: "long", timeZone: "Asia/Seoul" });
  const online = value => value === "EC" || value === "ETV";
  const surface = { LIVE: "TV 본채널", ONETV: "T커머스" };
  const benefitName = { coupon: "쿠폰", DC: "즉시할인", points: "구매 적립", PT: "구매 적립", gift: "구매 사은품", GF: "구매 사은품" };
  let lookupIndex;
  let selected = fixture;
  let ranked = [];
  let expanded = false;
  let lastRequest = 0;
  let savedSimulatorCutoff = "";
  let chatWasOpen = false;

  function won(value) {
    return value == null ? "미확인" : formatCount(value) + "원";
  }

  function delta(value) {
    return (value >= 0 ? "+" : "−") + won(Math.abs(value));
  }

  function iso(date) {
    return new Date(date + "T12:00:00+09:00");
  }

  function shortDate(date) {
    return koreanDate.format(iso(date));
  }

  function options(select, entries) {
    select.replaceChildren(...entries.map(([value, name]) => {
      const option = element("option", name);
      option.value = value;
      return option;
    }));
  }

  function offerText(offer) {
    if (!offer) return "등록 행사 없음";
    return [benefitName[offer.type] ?? offer.type, offer.rate == null ? null : offer.rate + "%",
      offer.cap == null ? null : "상한 " + won(offer.cap),
      offer.gifts == null ? null : "구성 " + formatCount(offer.gifts) + "개"].filter(Boolean).join(" · ");
  }

  function registered(type, rate, cap, gifts) {
    return type && type !== "none" ? { type, rate, cap, gifts: gifts > 0 ? gifts : null } : null;
  }

  function setFieldset(id, visible) {
    const fieldset = byId(id);
    fieldset.hidden = fieldset.disabled = !visible;
  }

  function clearLookup() {
    lastRequest++;
    selected = null;
    for (const id of ["lookup-brief", "lookup-head", "lookup-comparison", "case-references"]) byId(id).hidden = true;
    byId("lookup-evidence").replaceChildren();
    byId("reference-cards").replaceChildren();
    byId("planning-status").textContent = "";
  }

  function updateForm() {
    const type = mode.value, byChannel = type === "online" || type === "new";
    form.hidden = type === "simulator" || type === "live";
    setFieldset("planning-tv", type === "tv");
    setFieldset("planning-context", byChannel);
    setFieldset("planning-new-tv", type === "new" && !online(channel.value));
    byId("planning-id").required = type === "tv";
    saleDate.required = byChannel;
    saleDate.parentElement.firstChild.textContent = type === "online" ? "판매일" : "예정 판매일";
    example.hidden = type !== "tv" && type !== "online";
    example.textContent = type === "tv" ? "방송 195800 시연" : "EC 생활 조회 예시";
  }

  function resetMode() {
    const simulator = mode.value === "simulator";
    const live = mode.value === "live";
    const wasSimulator = !document.body.dataset.planning || document.body.dataset.planning === "simulator";
    if (wasSimulator && !simulator) {
      savedSimulatorCutoff = cutoff.value;
      chatWasOpen = document.body.classList.contains("chat-open");
      document.body.classList.remove("chat-open");
    } else if (simulator && chatWasOpen) {
      document.body.classList.add("chat-open");
    }
    document.body.dataset.planning = live ? "live" : simulator ? "simulator" : "lookup";
    byId("planning-layout").hidden = live;
    byId("live-workspace").hidden = !live;
    for (const id of ["simulator-brief", "simulator-head", "simulator-controls", "simulator-comparison"]) {
      byId(id).hidden = !simulator;
    }
    clearLookup();
    cutoff.value = simulator ? savedSimulatorCutoff : "";
    if (simulator) selected = fixture;
    if (mode.value === "online" || mode.value === "new") {
      const channels = mode.value === "online" ? ["EC", "ETV"] : ["LIVE", "ONETV", "EC", "ETV"];
      options(channel, channels.map(value => [value, value]));
    }
    updateForm();
    findCases();
  }

  async function getIndex() {
    if (!lookupIndex) {
      lookupIndex = new Promise((resolve, reject) => {
        const script = element("script");
        script.src = "plan-lookup-data.js";
        script.onload = resolve;
        script.onerror = reject;
        document.head.append(script);
      }).then(async () => {
        const packed = Uint8Array.from(atob(window.PLAN_LOOKUP_DATA), char => char.charCodeAt(0));
        const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
        const { tv, online: days } = await new Response(stream).json();
        return {
          tv: new Map(tv.map(row => [String(row[0]), row])),
          online: new Map(days.map(row => [row.slice(0, 3).join("|"), row])),
        };
      }).catch(error => { lookupIndex = null; throw error; });
    }
    return lookupIndex;
  }

  function tvPlan(row) {
    const [id, ch, code, start, sku, product, duration, live, price, type, rate, cap, gifts] = row;
    const [date, time] = start.split(" ");
    return { id, channel: ch, group: groups[code], date, time, sku, product, duration, live, price,
      offer: registered(type === "DC" ? "coupon" : type, rate, cap, gifts) };
  }

  function onlinePlan(row) {
    const [ch, code, date, type, rate, cap, gifts] = row;
    return { channel: ch, group: groups[code], date, offer: registered(type, rate, cap, gifts) };
  }

  async function lookup(event) {
    event?.preventDefault();
    clearLookup();
    const request = lastRequest;
    const status = byId("planning-status");
    const kind = mode.value;
    const id = byId("planning-id").value.trim().replace(/^0+(?=\d)/, "");
    const ch = channel.value, code = group.value, date = saleDate.value;
    if (kind === "tv" && !id) { status.textContent = "방송 ID를 입력해 주세요."; return; }
    if (kind === "new") {
      const tv = !online(ch);
      const input = { channel: ch, group: groups[code], date, isNew: true };
      if (tv) Object.assign(input, { product: byId("planning-product").value.trim(), time: byId("planning-time").value,
        duration: Number(byId("planning-duration").value) || null, live: byId("planning-live").value });
      showPlan(input);
      return;
    }
    status.textContent = "기획안을 조회하고 있습니다.";
    try {
      const index = await getIndex();
      if (request !== lastRequest) return;
      const row = kind === "tv" ? index.tv.get(id) : index.online.get([ch, code, date].join("|"));
      if (!row) {
        status.textContent = kind === "tv" ? "해당 방송 ID를 찾을 수 없습니다. 신규 기획 참고 조회에서 채널·상품군·날짜로 찾아보세요."
          : "해당 온라인 판매일을 찾을 수 없습니다. 신규 기획 참고 조회에서 채널·상품군·날짜로 찾아보세요.";
        return;
      }
      status.textContent = "";
      showPlan(kind === "tv" ? tvPlan(row) : onlinePlan(row));
    } catch {
      if (request === lastRequest) status.textContent = "기획 목록을 불러오지 못했습니다. 다시 조회해 주세요.";
    }
  }

  function showPlan(input) {
    selected = input;
    const isReplay = mode.value === "tv" && input.id === replay.proposal.BD_PRGM_ID;
    if (isReplay) cutoff.value = replay.proposal.planning_asof.slice(0, 10);
    if (input.id === replay.base.BD_PRGM_ID) cutoff.value = replay.base.planning_asof.slice(0, 10);
    byId("lookup-channel").textContent = "롯데 " + input.channel + " · " + input.group;
    byId("lookup-title").textContent = input.product || shortDate(input.date) + " 판매 기획";
    byId("lookup-meta").textContent = [
      input.date, input.time, input.duration && input.duration + "분",
      input.live && (input.live === "Y" ? "생방송" : "비생방송"),
      input.price != null && "기준가 " + won(input.price),
      input.id && "방송 " + input.id, input.sku,
    ].filter(Boolean).join(" · ");
    byId("lookup-offers").textContent = isReplay ? "기본안 등록 행사 없음 / 제안안 " + offerText(input.offer)
      : input.isNew ? "신규 기획 · 채널과 상품군 기준으로 참고 사례를 조회합니다." : "등록 조건 · " + offerText(input.offer);
    byId("lookup-brief").hidden = byId("lookup-comparison").hidden = false;
    byId("lookup-comparison-title").hidden = isReplay;
    if (isReplay) showReplay();
    findCases();
  }

  function evidenceTable(title, headers, rows) {
    const container = element("div", null, "table-scroll replay-table");
    const table = element("table");
    table.createCaption().textContent = title;
    const head = table.createTHead().insertRow();
    headers.forEach(name => head.append(element("th", name)));
    const body = table.createTBody();
    for (const values of rows) {
      const row = body.insertRow();
      const [label, ...metrics] = values;
      const rowHeader = element("th", label);
      rowHeader.scope = "row";
      row.append(rowHeader);
      metrics.forEach(value => cell(row, value));
    }
    container.append(table);
    return container;
  }

  function showReplay() {
    const { units, profit, proposal, base, actual } = replay;
    const treated = proposal.BD_PRGM_ID, control = base.BD_PRGM_ID;
    byId("lookup-head").hidden = false;
    byId("lookup-decision").textContent = "쿠폰 5% · 추가 실적 확인 후 결정";
    byId("lookup-reason").textContent = "같은 회차의 예상 공헌이익 " + delta(profit.scenario_delta) +
      " · 서로 다른 두 회차의 실제 공헌이익 " + delta(profit.actual_delta);
    const predicted = evidenceTable("같은 방송의 모델 예측", ["비교안", "예상 공헌이익", "예상 주문상품 수량"], [
      ["기본안 · 등록 행사 없음", won(profit.treated_predicted_without_offer), units.treated_predicted_without_offer.toFixed(2) + "개"],
      ["제안안 · 쿠폰 5%", won(profit.treated_predicted), units.treated_predicted.toFixed(2) + "개"],
    ]);
    const realized = evidenceTable("두 회차 실제 정산",
      ["실제 방송", "순매출액 (순주문)", "특약 판매 수수료", "공헌비용", "공헌이익"], [
        ["쿠폰 · " + treated + " · " + proposal.DATE, treated, profit.treated_actual],
        ["미등록 · " + control + " · " + base.DATE, control, profit.control_actual],
      ].map(([label, id, contribution]) => {
        const row = actual[id];
        return [label, won(row.NET_SALE_AMT) + " (" + formatCount(row.orders_net) + "건)",
          won(row.FEE_PSAL_AMT), won(row.CONTB_TOT_COST_AMT), won(contribution)];
      }));
    const details = element("details", null, "replay-details");
    details.append(element("summary", "실제 정산 비교 · 쿠폰 1회 / 미등록 1회"), realized);
    byId("lookup-evidence").replaceChildren(predicted, details);
  }

  function rankCase(candidate) {
    const plan = selected, isOnline = online(plan.channel);
    const day = iso(plan.date), otherDay = iso(candidate.date);
    const sameQuarter = plan.date.slice(0, 4) === candidate.date.slice(0, 4)
      && Math.floor((Number(plan.date.slice(5, 7)) - 1) / 3) === Math.floor((Number(candidate.date.slice(5, 7)) - 1) / 3);
    const product = !isOnline && Boolean(candidate.item && plan.product?.includes(candidate.item));
    const face = isOnline ? candidate.online : candidate.surface === surface[plan.channel];
    const hour = !isOnline && Boolean(plan.time && candidate.start && plan.time.slice(0, 2) === candidate.start.slice(0, 2));
    const duration = !isOnline && Boolean(plan.duration && candidate.duration === plan.duration);
    const weekday = day.getUTCDay() === otherDay.getUTCDay();
    const matches = [plan.group + (isOnline ? " 중분류 참고" : " 상품군 참고")];
    if (product) matches.push(candidate.item + " 용도·품목");
    if (face) matches.push(isOnline ? "온라인 행사·모바일 구매 조건" : candidate.surface);
    if (hour) matches.push(Number(plan.time.slice(0, 2)) + "시대");
    if (duration) matches.push(plan.duration + "분 편성");
    if (weekday) matches.push(weekdayLabel.format(day));
    if (sameQuarter) matches.push("같은 분기");
    const differences = new Set(candidate.differences ?? []);
    if (isOnline && !face) differences.add(candidate.surface);
    if (!isOnline) {
      if (plan.product && candidate.item && !product) differences.add("세부 용도·품목 차이");
      if (!face) differences.add(candidate.surface);
      if (plan.time && candidate.start && !hour) differences.add("시작 시각대 차이");
      if (plan.duration && candidate.duration && !duration) differences.add(candidate.duration + "분 편성");
    }
    if (plan.price != null && candidate.price != null && plan.price !== candidate.price) differences.add("표시가격 차이");
    const unknown = new Set(candidate.unknown ?? []);
    if (candidate.price == null) unknown.add("표시가격");
    if (!isOnline) {
      if (!candidate.item || !plan.product) unknown.add("세부 품목 일치");
      if (!candidate.start || !plan.time) unknown.add("시각대 일치");
      if (!candidate.duration || !plan.duration) unknown.add("편성 길이 일치");
      if (plan.live) unknown.add("생재방 여부");
    }
    return { ...candidate, matches, differences: [...differences], unknown: [...unknown],
      rank: [product, face, hour, duration, weekday, sameQuarter] };
  }

  function findCases() {
    byId("case-references").hidden = !selected;
    ranked = [];
    expanded = false;
    const status = byId("reference-status");
    if (selected) {
      if (!cutoff.value) status.textContent = "사례 조회에 사용할 기획 기준일을 입력해 주세요.";
      else {
        const year = selected.date.slice(0, 4);
        ranked = cases.filter(item => item.group === selected.group && item.date < cutoff.value
          && (includeYears.checked ? item.date.slice(0, 4) <= year : item.date.slice(0, 4) === year)
          && (!publishedOnly.checked || (item.published_at && item.published_at.slice(0, 10) < cutoff.value)))
          .map(rankCase).sort((a, b) => {
            for (const [i, value] of a.rank.entries()) if (value !== b.rank[i]) return Number(b.rank[i]) - Number(value);
            return b.date.localeCompare(a.date) || (b.start ?? "").localeCompare(a.start ?? "");
          });
        const scope = includeYears.checked ? "이전 연도 포함" : "예정 판매일과 같은 연도";
        status.textContent = scope + " · " + cutoff.value + " 이전 · " + ranked.length + "건";
        if (!ranked.length) status.textContent += publishedOnly.checked
          ? " · 기획 기준일 전에 공개된 사실을 확인한 사례가 없습니다."
          : " · 이 상품군에서 기준일 이전에 확인한 타사 사례가 없습니다.";
      }
    }
    renderCards();
  }

  function citation(item) {
    return [item.company + (item.company === item.channel ? "" : " · " + item.channel), item.date, item.title,
      item.terms, "비슷한 점 " + item.matches.join(" · "), item.published_at ? "" : "사후 확인 자료",
      ...item.sources.map(source => source.role + " " + source.url)].filter(Boolean).join("\n");
  }

  async function copyCitation(item, fallback) {
    const text = citation(item);
    const status = byId("reference-copy-status");
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = "인용문을 복사했습니다.";
      fallback.hidden = true;
    } catch {
      fallback.hidden = false;
      fallback.value = text;
      fallback.select();
      status.textContent = "인용문을 선택했습니다. 복사해 주세요.";
    }
  }

  function caseCard(item) {
    const card = element("article", null, "reference-card");
    const channelLabel = item.channel === item.company || item.channel.startsWith(item.company)
      ? item.channel : item.company + " · " + item.channel;
    card.append(element("p", channelLabel, "reference-company"), element("h4", item.title),
      element("p", item.terms, "reference-terms"),
      element("p", [item.date, item.start && [item.start, item.end].filter(Boolean).join("–"),
        item.duration && item.duration + "분", "표시가 " + won(item.price),
        item.published_at ? "공개일 " + item.published_at.slice(0, 10) : "사후 확인 자료"].filter(Boolean).join(" · "), "reference-meta"));
    const points = element("dl", null, "reference-points");
    points.append(element("dt", "비슷한 점"), element("dd", item.matches.join(" · ")),
      element("dt", "다른 점·미확인"), element("dd", [...item.differences, ...item.unknown.map(value => value + " 미확인")].join(" · ") || "추가 비교 정보 없음"));
    const actions = element("div", null, "reference-actions");
    for (const source of item.sources) {
      const link = element("a", source.role);
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      actions.append(link);
    }
    const copy = element("button", "인용문 복사", "text-button");
    copy.type = "button";
    const fallback = element("textarea");
    fallback.readOnly = fallback.hidden = true;
    fallback.setAttribute("aria-label", "복사용 인용문");
    copy.onclick = async () => {
      await copyCitation(item, fallback);
      if (fallback.hidden) {
        copy.textContent = "복사됨";
        setTimeout(() => { copy.textContent = "인용문 복사"; }, 1800);
      }
    };
    actions.append(copy);
    card.append(points, actions, fallback);
    return card;
  }

  function renderCards() {
    byId("reference-cards").replaceChildren(...ranked.slice(0, expanded ? ranked.length : 3).map(caseCard));
    more.hidden = ranked.length <= 3;
    more.setAttribute("aria-expanded", String(expanded));
    more.textContent = expanded ? "상위 3건만 보기" : "전체 보기 (" + ranked.length + "건)";
  }

  options(group, Object.entries(groups));
  mode.onchange = resetMode;
  form.onsubmit = lookup;
  form.oninput = event => {
    if (event.target === channel) updateForm();
    if (selected || byId("planning-status").textContent) clearLookup();
    cutoff.value = "";
  };
  example.onclick = () => {
    if (mode.value === "tv") byId("planning-id").value = "195800";
    else {
      channel.value = "EC";
      group.value = "HO";
      saleDate.value = "2026-09-17";
      cutoff.value = "2026-09-13";
    }
    lookup();
  };
  for (const input of [cutoff, includeYears, publishedOnly]) input.onchange = findCases;
  more.onclick = () => { expanded = !expanded; renderCards(); };
  resetMode();
})();
