// Exercise the shipped UI in Chromium against the running demo API and a fixture provider.
import assert from "node:assert/strict";
import {setTimeout as sleep} from "node:timers/promises";

const [base, port] = process.argv.slice(2);
const pages = await (await fetch("http://127.0.0.1:" + port + "/json/list")).json();
const socket = new WebSocket(pages.find(x => x.type === "page").webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  socket.onopen = resolve;
  socket.onerror = reject;
});
const callbacks = new Map();
const errors = [], traffic = [];
let seq = 0;
socket.onmessage = ({data}) => {
  const msg = JSON.parse(data);
  if (msg.id) {
    const {resolve, reject} = callbacks.get(msg.id);
    callbacks.delete(msg.id);
    if (msg.error) reject(new Error(msg.error.message));
    else resolve(msg.result);
  } else if (msg.method === "Runtime.exceptionThrown") {
    errors.push(msg.params.exceptionDetails.exception?.description ?? msg.params.exceptionDetails.text);
  } else if (msg.method === "Network.requestWillBeSent") {
    const r = msg.params.request, path = new URL(r.url).pathname;
    if (path.startsWith("/api/demo/")) traffic.push({path, post: r.postData && JSON.parse(r.postData)});
  }
};
function cdp(method, params = {}) {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    callbacks.set(id, {resolve, reject});
    socket.send(JSON.stringify({id, method, params}));
  });
}
async function evaluate(expression) {
  const reply = await cdp("Runtime.evaluate", {expression, returnByValue:true, awaitPromise:true});
  if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.exception?.description || reply.exceptionDetails.text);
  return reply.result.value;
}
async function waitFor(condition) {
  const stop = Date.now() + 10000;
  while (Date.now() < stop) {
    if (await evaluate(condition)) return;
    await sleep(40);
  }
  throw new Error("Browser did not reach: " + condition + "\n" + await evaluate("document.body.innerText.slice(-1600)"));
}
const search = q => evaluate("document.querySelector('#chat-input').value=" + JSON.stringify(q) + "; document.querySelector('#chat-input').form.requestSubmit()");
const findCard = bid => "document.querySelector('#chat-log button[data-broadcast-id=\"" + bid + "\"]')";

async function scenario(width, reduceMotion) {
  traffic.length = 0;
  await cdp("Emulation.setDeviceMetricsOverride", {width, height:860, deviceScaleFactor:1, mobile:false});
  await cdp("Emulation.setEmulatedMedia", {features:[{name:"prefers-reduced-motion", value:reduceMotion ? "reduce" : "no-preference"}]});
  await cdp("Page.navigate", {url: base + "/?mode=live"});
  await waitFor("location.search === '?mode=live' && typeof window.livePlanning?.ask === 'function' && !!document.querySelector('#chat-log')");
  assert.equal(await evaluate("document.querySelector('#chat-log p').textContent"), "어떤 기획안을 찾으시나요? 상품이나 키워드를 입력해 주세요.");
  assert.equal(await evaluate("document.querySelector('#live-browse').innerText"), "프로모션 결정 대기 중인 기획안 모두 보기");
  assert.equal(await evaluate("document.querySelector('#live-manual').getClientRects().length"), 0);
  assert.ok(await evaluate("!document.querySelector('.planning-toolbar select') && document.querySelector('#live-thread #chat-input').offsetWidth > 0 && !document.querySelector('#chat-input').disabled"));
  await search("원티비 가방 기획안 찾아줘");
  await waitFor("Boolean(" + findCard(198805) + ")");
  assert.ok(!traffic.some(x => /\/plans\/\d|\/predict$/.test(x.path)));
  const original = await evaluate(`(() => {
    window.savedTalk=document.querySelector('#chat-log');
    window.savedPanel=document.querySelector('#chat-panel');
    window.savedCard=${findCard(198805)};
    window.dockDurations=[];
    new MutationObserver(() => {
      if(document.body.dataset.chatDocking === 'true') {
        dockDurations.push(...savedPanel.getAnimations().map(a=>a.effect.getTiming().duration));
      }
    }).observe(document.body,{attributes:true,attributeFilter:['data-chat-docking']});
    const rect=window.savedPanel.getBoundingClientRect();
    return {x:rect.x,width:rect.width, text:window.savedTalk.innerText};
  })()`);
  assert.match(original.text, /원티비 가방 기획안 찾아줘/);
  const cardText = await evaluate("savedCard.innerText");
  assert.match(cardText, /방송 198805/);
  assert.match(cardText, /매출 목표 3,111,859원/);
  assert.doesNotMatch(cardText, /즉시할인|예상 이익 증분/);
  await evaluate("savedCard.click()");
  await waitFor("document.querySelector('#planning-mode').value==='simulator' && +document.querySelector('#goal-input').value===3111859");
  await waitFor("!document.body.hasAttribute('data-chat-docking')");
  assert.ok(await evaluate("document.querySelector('#chat-panel #live-manual').getClientRects().length > 0"));
  const selected = await evaluate(`(() => {
    const panel=document.querySelector('#chat-panel'), log=document.querySelector('#chat-log');
    const rect=panel.getBoundingClientRect();
    return {same:panel===savedPanel && log===savedTalk && log.contains(savedCard), width:rect.width,x:rect.x,
      title:document.querySelector('#simulator-title').innerText,
      bars:['coupon','points','gift','card'].map(k=>document.querySelector('#model-'+k+'-range')?.type),
      noOverflow:document.documentElement.scrollWidth<=innerWidth};
  })()`);
  assert.equal(selected.same, true);
  assert.match(selected.title, /가방 1345/);
  assert.deepEqual(selected.bars, Array(4).fill('range'));
  assert.equal(selected.noOverflow, true);
  const durations = await evaluate("window.dockDurations");
  if (reduceMotion) assert.deepEqual(durations, []);
  else assert.ok(durations.some(ms => ms > 0), "the dock did not animate");
  if (width >= 1180) {
    assert.ok(selected.x > original.x && selected.width < original.width, JSON.stringify({original,selected}));
  }
  await waitFor("document.querySelector('#model-profit-chart .actual').textContent.includes('+156,080원')");
  assert.equal(await evaluate("document.querySelectorAll('#model-evidence .model-chart').length"), 1);
  assert.ok(await evaluate("!document.querySelector('#simulator-context, #model-units-chart')"));
  assert.equal(await evaluate("document.querySelector('#head-verdict').textContent"), "진행 권장");
  assert.equal(await evaluate("document.querySelector('#head-message').textContent"), "즉시할인 12%");
  assert.ok(await evaluate("!/(방송 한 회 기준|1개 구매 기준|현재 설정은 당시 집행 조건과 일치)/.test(document.body.innerText)"));
  assert.ok(await evaluate("!document.body.innerText.includes('계산 방법 보기')"));
  await evaluate(`window.turnBenefit=(k,on)=>{const n=document.querySelector('#model-'+k+'-on');if(n.checked!==on)n.click();};
    window.slide=(k,v)=>{const n=document.querySelector('#model-'+k+'-range');n.value=String(v);n.dispatchEvent(new Event('input',{bubbles:true}));};
    slide('coupon',8);`);
  await waitFor("document.querySelector('#head-message').textContent==='즉시할인 8%'");
  const direct = await fetch(base + '/api/demo/predict', {method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({broadcast_id:198805,proposal:{terms_basis:'factual',coupon_pct:8,points_pct:0,gift_value_krw:0,card_pct:0}})});
  assert.equal(direct.status, 200);
  const eight = await direct.json();
  const label = eight.delta.profit_krw.toLocaleString('ko-KR',{maximumFractionDigits:0,signDisplay:'exceptZero'}) + '원';
  const chart = await evaluate("document.getElementById('model-profit-chart').innerText");
  assert.ok(chart.includes('(추정)') && chart.includes(label));
  const salesLabel = eight.forecast.gross_order_value_krw.toLocaleString('ko-KR',{maximumFractionDigits:0})+'원';
  assert.ok(await evaluate("document.querySelector('#plan-metrics').innerText.includes('예상 매출액') && document.querySelector('#plan-metrics').innerText.includes("+JSON.stringify(salesLabel)+")"));
  assert.ok(await evaluate("!document.querySelector('#model-evidence-text') && !/기본안·제안안 비교|판단 기준/.test(document.querySelector('main').innerText)"));
  await evaluate("turnBenefit('coupon',false);turnBenefit('gift',true);slide('gift',6000)");
  await waitFor("document.querySelector('#model-profit-chart .actual').textContent.includes('-165,482원')");
  await evaluate("turnBenefit('gift',false);turnBenefit('points',true);slide('points',5)");
  await waitFor("document.querySelector('#model-profit-chart .current').textContent.includes('31,089') && document.querySelector('#model-profit-chart .actual').textContent.includes('비교 사례 없음')");
  assert.ok(traffic.some(x => x.path.endsWith("/predict") && x.post.broadcast_id===198805 && x.post.proposal?.points_pct===5));
  await evaluate("turnBenefit('coupon',true);slide('coupon',8.5);turnBenefit('gift',true);slide('gift',2500);turnBenefit('card',true);slide('card',7.5)");
  await waitFor("document.querySelector('#model-benefits').textContent.includes('6,817') && document.querySelector('#head-verdict').textContent.includes('보류')");
  const custom = traffic.findLast(x => x.path.endsWith('/predict')).post.proposal;
  assert.deepEqual([custom.coupon_pct,custom.points_pct,custom.gift_value_krw,custom.card_pct], [0,0,0,7.5]);
  assert.equal(await evaluate("document.querySelectorAll('#model-sliders input:checked').length"),1);
  await evaluate("window.livePlanning.ask('결제 부담과 공헌이익을 설명해줘')");
  await waitFor("document.querySelector('#chat-log').textContent.includes('84,083원')");
  assert.ok(await evaluate("document.querySelector('#model-card-on').checked"));
  const followup = traffic.findLast(x=>x.path.endsWith("/chat"));
  assert.equal(followup.post.broadcast_id, 198805);
  assert.equal(followup.post.proposal.card_pct, 7.5);
  assert.ok(JSON.stringify(followup.post.history).includes("원티비 가방 기획안 찾아줘"));
  await evaluate("document.querySelector('#live-manual').click()");
  await waitFor("document.querySelector('#chat-log').textContent.includes('슬라이더로 값을 조절')");
  assert.ok(await evaluate("document.querySelector('#model-card-on').checked && document.querySelector('#plan-metrics').innerText.includes('미추정')"));
  await evaluate("document.querySelector('#model-restore').click()");
  await waitFor("document.querySelector('#model-profit-chart .current').innerText.includes('72,955') && document.querySelector('#model-coupon-range').value==='7' && !document.querySelector('#model-card-on').checked");
  await evaluate("document.querySelector('#live-other').click()");
  await waitFor("document.querySelectorAll('#chat-log .live-cards:last-child button').length>=9 || document.querySelectorAll('#chat-log .live-plan-card').length===10");
  assert.equal(await evaluate("document.querySelector('#chat-log .live-cards:last-of-type') && [...document.querySelectorAll('#chat-log .live-cards')].at(-1).querySelectorAll('[data-broadcast-id=\"198805\"]').length"),0);
  assert.ok(await evaluate("document.querySelector('#model-coupon-range').value==='7'"));
  await evaluate("document.querySelector('.brand-home').click()");
  await waitFor("document.querySelector('#live-thread #chat-input') && !document.body.hasAttribute('data-model-bound')");
  assert.ok(await evaluate("!document.querySelector('#planning-home,#chat-log .live-plan-card') && !document.querySelector('#chat-log').innerText.includes('가방') && document.querySelector('#chat-input').value===''"));
  await search("원티비 가방 기획안 찾아줘");
  await waitFor("Boolean(" + findCard(198805) + ")");
  assert.deepEqual(traffic.findLast(x=>x.path.endsWith("/chat")).post.history,[]);
  await evaluate(findCard(198805)+".click()");
  await waitFor("document.body.hasAttribute('data-model-bound') && document.querySelector('#model-coupon-range').value==='12'");
  await cdp("Page.navigate", {url:base + "/?mode=simulator"});
  await waitFor("document.body.hasAttribute('data-model-bound') && document.querySelector('#simulator-title').textContent.includes('가방 1345')");
  const visibleCharts = () => evaluate("[...document.querySelectorAll('main .model-chart,main .bt-chart')].filter(el=>el.getClientRects().length).map(el=>el.id)");
  assert.deepEqual(await visibleCharts(), ['model-profit-chart']);
  await evaluate("const range=document.getElementById('model-coupon-range');range.value='8';range.dispatchEvent(new Event('input',{bubbles:true}))");
  await waitFor("document.querySelector('#head-message').textContent==='즉시할인 8%' && document.querySelector('#model-profit-chart .actual').textContent.includes('+156,080원')");
  await evaluate("document.querySelector('#model-coupon-on').click()");
  await waitFor("document.querySelector('#head-verdict').textContent==='기본안' && !document.querySelector('#model-profit-chart .actual .model-bar')");
  assert.deepEqual(errors, []);
}

try {
  for (const domain of ["Page","Runtime","Network"]) await cdp(domain + ".enable");
  await scenario(1440, false);
  await scenario(390, true);
} finally {
  socket.close();
}
