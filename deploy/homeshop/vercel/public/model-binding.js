"use strict";

// Controls edit a proposal. Forecasts, customer amounts and reference scenarios come from the server.
(() => {
  const at = id => document.getElementById(id);
  const goal = at("goal-input");
  const copyIds = ["simulator-channel","simulator-title","goal-unit"];
  const freeCopy = copyIds.map(id => [at(id), Array.from(at(id).childNodes)]);
  const number = (value, digits = 0, signed = false) => value.toLocaleString("ko-KR", {
    minimumFractionDigits:digits, maximumFractionDigits:digits, signDisplay:signed ? "exceptZero" : "auto"
  });
  const won = (value, signed = false) => Number.isFinite(value) ? number(value, 0, signed) + "원" : "미추정";
  const sliders = [
    {id:"coupon", key:"coupon_pct", name:"즉시할인", min:5, max:15, step:0.1, initial:5, unit:"%"},
    {id:"points", key:"points_pct", name:"구매적립", min:3, max:7, step:0.1, initial:3, unit:"%"},
    {id:"gift", key:"gift_value_krw", name:"사은품 가액", min:1000, max:7000, step:100, initial:2500, unit:"원"},
    {id:"card", key:"card_pct", name:"카드 청구할인", min:7, max:10, step:0.1, initial:7, unit:"%"}
  ];
  let detail, result, changeOffer, freeGoal, termsBasis, retryWith;
  let giftUnknown = false;

  function control(s, part) { return at("model-" + s.id + "-" + part); }
  function amount(s, value) { return value.toLocaleString("ko-KR") + s.unit; }
  function readControls() {
    const proposal = {terms_basis:termsBasis};
    for (const s of sliders) proposal[s.key] = control(s,"on").checked ? control(s,"range").valueAsNumber : 0;
    return proposal;
  }
  function showControl(s) {
    const on = control(s,"on").checked, range = control(s,"range");
    range.disabled = !on;
    const value = on ? (s.id === "gift" && giftUnknown ? "가액 미지정" : amount(s,range.valueAsNumber)) : "끔";
    control(s,"value").textContent = value;
    range.setAttribute("aria-valuetext", value);
  }
  function edit() {
    if (!detail) return;
    if (giftUnknown && control(sliders[2],"on").checked) {
      changeOffer(null);
      waitForResult("사은품 가액을 지정해 주세요.");
      return;
    }
    changeOffer(readControls());
  }
  function makeSlider(s) {
    const box = element("div",null,"promo");
    const check = element("input");
    check.type = "checkbox";
    check.id = "model-" + s.id + "-on";
    const label = element("label",null,"check");
    const out = element("output");
    const range = element("input");
    range.type = "range";
    range.id = "model-" + s.id + "-range";
    range.min = String(s.min);
    range.step = String(s.step);
    range.max = String(s.max);
    range.value = String(s.initial);
    range.setAttribute("aria-label", s.name + (s.unit === "%" ? "율" : ""));
    check.setAttribute("aria-label", s.name + " 적용");
    out.id = "model-" + s.id + "-value";
    out.htmlFor.add(range.id);
    label.append(check, document.createTextNode(s.name), out);
    const scale = element("div",null,"model-scale");
    scale.append(element("span",amount(s,s.min)),element("span",amount(s,s.max)));
    box.append(label,range,scale);
    at("model-sliders").append(box);
    check.addEventListener("change", () => {
      giftUnknown = false;
      if (check.checked) {
        for (const other of sliders) {
          if (other === s) continue;
          control(other,"on").checked = false;
          showControl(other);
        }
      }
      showControl(s);
      edit();
    });
    range.addEventListener("input", () => {
      if (s.id === "gift") giftUnknown = false;
      showControl(s);
      edit();
    });
    showControl(s);
  }
  for (const s of sliders) makeSlider(s);

  function syncControls(data) {
    const p = data.proposal;
    termsBasis = p.terms_basis ?? (data.setting === "factual" ? "factual" : "standard");
    giftUnknown = p.gift_value_krw == null && (data.setting === "gift" || (data.setting === "factual" && detail.plan.actual_offer === "gift"));
    for (const s of sliders) {
      const n = p[s.key], on = control(s,"on"), range = control(s,"range");
      on.checked = n > 0 || (s.id === "gift" && giftUnknown);
      range.value = String(on.checked ? n ?? 0 : s.initial);
      showControl(s);
    }
  }

  function promotionName(data) {
    if (data.method === "gift_presence") return "사은품 증정";
    const s = sliders.find(slider => data.proposal[slider.key] > 0);
    return s ? s.name + " " + amount(s,data.proposal[s.key]) : "프로모션 미적용";
  }
  function bars(id, records, format) {
    const vals = records.map(row => row.value).filter(Number.isFinite);
    const lo = Math.min(0,...vals), hi = Math.max(0,...vals), span = hi-lo || 1, zero = -100*lo/span;
    const nodes = records.map(({label,value,kind,missing}) => {
      const row = element("div",null,"model-chart-row " + kind);
      row.setAttribute("role","listitem");
      const track = element("span",null,"model-track");
      track.setAttribute("aria-hidden","true");
      track.style.setProperty("--zero",zero+"%");
      if (Number.isFinite(value)) {
        const bar = element("span",null,"model-bar");
        bar.style.left = ((Math.min(0,value)-lo)*100/span)+"%";
        bar.style.width = (Math.abs(value)*100/span)+"%";
        track.append(bar);
      }
      row.append(element("span",label,"model-chart-label"),track,
        element("span",Number.isFinite(value) ? format(value,true) : missing,"model-chart-value"));
      return row;
    });
    at(id).replaceChildren(...nodes);
  }
  function benefitCost(data) {
    const {proposal, economics, forecast, plan} = data;
    if (proposal.card_pct) return ["미추정", "구매 1개당 청구할인 " + won(economics.card_discount_krw)];
    const gift = data.method === "gift_presence";
    if (!gift && !proposal.coupon_pct && !proposal.points_pct) return ["0원", "혜택 미적용"];
    let perUnit, note;
    if (gift) {
      const assigned = window.PLAN_KPI_INPUTS?.giftCosts[plan.broadcast_id];
      if (!assigned || assigned.gift !== plan.gift_id || assigned.campaign !== plan.campaign_id ||
          proposal.gift_value_krw == null || proposal.gift_value_krw !== plan.gift_value_krw) {
        return ["미추정", "선택한 사은품 매입가 미확인"];
      }
      perUnit = assigned.cost;
      note = "사은품 매입비 · 판매 1개당 1개 지급 가정";
    } else if (proposal.coupon_pct) {
      perUnit = economics.coupon_krw;
      note = "쿠폰 할인액 · 예상 판매분 전체 적용 기준";
    } else {
      perUnit = economics.points_krw;
      note = "적립 예정액 · 예상 판매분 전체 적용 기준";
    }
    return [won(Number.isFinite(forecast.units) && Number.isFinite(perUnit) ? forecast.units * perUnit : null), note];
  }

  function breakEven(data) {
    if (data.method === "unsupported_card") return ["미추정", "카드할인 판매수량 미추정"];
    if (data.method !== "gift_presence" && !data.proposal.coupon_pct && !data.proposal.points_pct) {
      return ["해당 없음", "혜택 미적용"];
    }
    const {units, profit_krw:profit} = data.forecast;
    const target = data.baseline.profit_krw;
    const note = data.method === "gift_presence" ? "기본안 공헌이익 회수 · 사은품 제공 기준" : "기본안 공헌이익 회수 기준";
    if (data.model_version !== window.PLAN_KPI_INPUTS?.proportionalProfitModel ||
        !Number.isFinite(units) || units <= 0 || !Number.isFinite(profit) || !Number.isFinite(target)) {
      return ["미추정", note];
    }
    if (target <= 0) return ["총 0개", note];
    if (profit <= 0) return ["회수 불가", "개당 예상 공헌이익이 0원 이하"];
    const minimum = Math.ceil(target / (profit / units));
    return ["총 " + number(minimum) + "개", note];
  }

  function resultMetrics(data) {
    const {forecast, delta} = data;
    const salesDelta = Number.isFinite(delta.units) ? delta.units * data.plan.price_krw : null;
    return [
      ["예상 공헌이익", won(forecast.profit_krw), "기본안 대비 " + won(delta.profit_krw,true)],
      ["예상 비용", ...benefitCost(data)],
      ["예상 매출액", won(forecast.gross_order_value_krw), "총주문액 · 기본안 대비 " + won(salesDelta,true)],
      ["손익분기 판매수량", ...breakEven(data)]
    ];
  }

  function renderCharts() {
    if (!detail) return;
    const pair = result?.comparable;
    const current = "현재 선택 (추정)";
    const historical = pair?.match_kind === "exact" ? "당시 집행안 (실측)" : "유사 사례 (실측)";
    bars("model-profit-chart",[
      {label:current,value:result?.delta?.profit_krw,kind:"current",missing:result ? "미추정" : "—"},
      {label:historical,value:pair?.observed_delta.profit_krw,kind:"actual",missing:result ? "비교 사례 없음" : "—"}
    ],won);
  }

  function attach(data, forecast, onChange) {
    if (!detail) freeGoal = {value:goal.value,step:goal.step};
    detail = data;
    changeOffer = onChange;
    document.body.dataset.modelBound = "true";
    const p = data.plan;
    window.competitorPromotions.bind(data.competitor_promotions, p);
    at("simulator-channel").textContent = p.channel+" / "+p.category_name;
    at("simulator-title").textContent = p.product;
    at("goal-unit").textContent = "원";
    goal.step = "1";
    goal.value = p.target_net_sales_krw;
    update(forecast);
  }

  function update(data, fromSliders = false) {
    if (!detail || data.broadcast_id !== detail.plan.broadcast_id) return;
    at("simulator-comparison").removeAttribute("aria-busy");
    result = data;
    if (!fromSliders) syncControls(data);
    retryWith = data.setting === "custom" ? data.proposal : data.setting;
    const {delta} = data;
    at("model-retry").hidden = true;
    const badge = at("head-verdict"), heading = at("head-message");
    const active = sliders.some(s => data.proposal[s.key] > 0) || data.method === "gift_presence";
    if (!Number.isFinite(delta?.profit_krw)) {
      badge.className = "verdict warn";
      badge.textContent = "집행 보류";
    } else if (!active) {
      badge.className = "verdict model";
      badge.textContent = "기본안";
    } else {
      const use = delta.profit_krw > 0;
      badge.className = "verdict " + (use ? "good" : "bad");
      badge.textContent = use ? "진행 권장" : "미적용 권장";
    }
    heading.textContent = active && Number.isFinite(delta?.profit_krw) && delta.profit_krw <= 0
      ? "프로모션 미적용" : promotionName(data);
    metrics("plan-metrics", resultMetrics(data));
    renderCharts();
  }
  function waitForResult(message) {
    result = null;
    at("simulator-comparison").removeAttribute("aria-busy");
    at("head-verdict").className = "verdict model";
    at("head-verdict").textContent = "판단 대기";
    at("head-message").textContent = message;
    at("plan-metrics").replaceChildren();
    renderCharts();
  }
  function pending(value) {
    if (!detail) return;
    retryWith = value;
    at("model-retry").hidden = true;
    at("simulator-comparison").setAttribute("aria-busy","true");
    at("head-verdict").className = "verdict model";
    at("head-verdict").textContent = "판단 중";
    at("head-message").textContent = "";
    at("plan-metrics").replaceChildren();
    result = null;
    renderCharts();
  }
  function error(message) {
    if (!detail) return;
    waitForResult(message);
    at("model-retry").hidden = false;
  }
  function clear() {
    if (!detail) return;
    window.competitorPromotions.bind(null);
    detail = result = changeOffer = null;
    delete document.body.dataset.modelBound;
    at("simulator-comparison").removeAttribute("aria-busy");
    for (const [node,contents] of freeCopy) node.replaceChildren(...contents);
    goal.value = freeGoal.value;
    goal.step = freeGoal.step;
    freeGoal = null;
    at("model-retry").hidden = true;
    render();
  }
  at("model-restore").addEventListener("click", () => {
    if (detail) changeOffer(detail.recommended_setting);
  });
  at("model-retry").addEventListener("click", () => changeOffer?.(retryWith));
  function chatContext() {
    if (!detail) return {};
    const screen = {broadcast_id:detail.plan.broadcast_id};
    if (!result || at("simulator-comparison").hasAttribute("aria-busy")) return screen;
    screen.setting = result.setting;
    if (result.setting === "custom") screen.proposal = result.proposal;
    const target = goal.valueAsNumber;
    screen.goal_krw = Number.isSafeInteger(target) && target > 0 ? target : null;
    return screen;
  }
  function costAndThreshold(text) {
    if (!result || /찾아|목록|검색|다른|설명서|조정|바꿔|변경|복원/.test(text)) return "";
    const overview = text === "화면 수치 해석";
    const lines = [];
    if (overview || /예상\s*비용|판촉비|쿠폰\s*비용|사은품\s*매입비/.test(text)) {
      const [value, basis] = benefitCost(result);
      lines.push("예상 비용은 " + value + "입니다. " + basis + ".");
    }
    if (overview || /손익\s*분기|회수.*(?:수량|몇\s*개)|몇\s*개.*회수|(?:몇|\d+)\s*개.{0,5}(?:팔아야|판매해야)/u.test(text)) {
      const [value, basis] = breakEven(result);
      lines.push(value.startsWith("총 ") ? "기본안의 공헌이익을 회수하려면 방송 전체에서 " + value.slice(2) + "를 판매해야 합니다."
        : "손익분기 판매수량은 " + value + "입니다. " + basis + ".");
    }
    return lines.join("\n");
  }
  window.simulatorBinding = {attach,update,pending,error,clear,chatContext,costAndThreshold,active:()=>Boolean(detail)};
})();
