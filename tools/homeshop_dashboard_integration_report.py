"""Render the local dashboard integration report from ranked plans and the SQLite export."""

from argparse import ArgumentParser
from html import escape
import json
from math import isclose
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile


DATA = Path(__file__).resolve().parents[1] / "data/processed/homeshop"
OUTPUT = "홈쇼핑_대시보드_모델연결과_시연기획안.html"
DB = "homeshop_dashboard_demo.sqlite"
INPUT = "stage2_dashboard_demo_cases.json"

STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:14px}body{margin:0;color:#172b29;background:#f5f5ef;
font:16px/1.65 "Malgun Gothic","Apple SD Gothic Neo",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
a{color:#096954;text-underline-offset:.19em}header{background:#173f39;color:#f7f8ef}header a{color:#cdeade}
header>div,nav,main,footer{width:min(1170px,calc(100% - 48px));margin:auto}header>div{padding:27px 0 30px}
h1{font-size:clamp(1.65rem,4vw,2.45rem);margin:.3em 0;line-height:1.28}h2,h3{line-height:1.4}h2{font-size:1.42rem;margin:0 0 12px}
h3{font-size:1.07rem;margin:20px 0 5px}p{margin:7px 0}header p{color:#d9e6df}nav{display:flex;flex-wrap:wrap;gap:8px 24px;padding:14px 0 0}
section{background:#fff;border:1px solid #d8ded6;border-radius:12px;padding:22px 24px;margin:16px 0}
.table-scroll{overflow-x:auto;margin:12px 0}table{width:100%;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 9px;border-bottom:1px solid #e0e5dc;vertical-align:top}thead th{background:#edf3ec}
label{display:flex;flex-direction:column;font-weight:650;gap:4px}select,input,button{font:inherit}
select,input{border:1px solid #8b9e93;border-radius:5px;padding:7px 9px;min-width:0;width:100%;background:white;color:inherit}
button{background:#175e4e;color:white;cursor:pointer;border:0;border-radius:5px;padding:8px 16px;min-height:42px}
button.secondary{background:#e9f1e9;color:#225644}.controls{display:grid;grid-template-columns:2fr auto auto;gap:10px;align-items:end}
.inputs{display:grid;grid-template-columns:1.6fr 1fr 1fr;gap:16px;margin-top:12px}.context{font-variant-numeric:tabular-nums}
.box{background:#f2f6ee;border-left:4px solid #3d7355;padding:10px 15px;margin:12px 0}
.muted{color:#475952;font-size:.9rem}.num{font-variant-numeric:tabular-nums}details{border-top:1px solid #d8ded6;margin:12px 0;padding-top:8px}summary{cursor:pointer;color:#165c49;font-weight:650}
code{font: .9em Consolas,monospace;overflow-wrap:anywhere}footer{padding:12px 0 28px}
:focus-visible{outline:3px solid #bf7d2e;outline-offset:2px}@media(max-width:760px){header>div,nav,main,footer{width:calc(100% - 24px)}
section{padding:15px 13px}.controls,.inputs{grid-template-columns:1fr}table{min-width:600px}}
"""


def table(headers, rows):
    head = "".join(f'<th scope="col">{escape(str(name))}</th>' for name in headers)
    body = []
    for first, *values in rows:
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in values)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{cells}</tr>')
    return '<div class="table-scroll"><table><thead><tr>' + head + '</tr></thead><tbody>' + "".join(body) + '</tbody></table></div>'


def integration_html():
    rows = [
        ["기획안 조회", "방송 ID 127,330건, 온라인 채널×중분류×판매일 15,344건을 압축 JS에서 조회. 신규 기획은 날짜·상품군·편성으로 타사 자료를 찾는다.",
         "기획안 키로 DB의 당시 편성·혜택·매출목표를 조회하고 같은 키로 시뮬레이터를 연다."],
        ["매출목표와 판단 기준", "가상 ONETV 패션의 예상 매출과 과거 목표 배수로 초기 177만 원을 계산한다. 목표 달성률 또는 공헌이익 기준을 선택한다.",
         "TV는 방송 편성의 PSAL_GOAL_AMT를 원 단위로 자동 입력한다. 온라인 판매일의 목표는 별도 입력이 필요하다. 수량·공헌이익을 출력하는 현행 모델로 목표 달성률을 예측하려면 순매출 예측을 추가해야 한다."],
        ["즉시할인·적립·사은품", "즉시할인 0~15%, 적립 0~7%를 1%p씩 조정한다. 사은품을 켜거나 여러 혜택을 함께 선택할 수 있다. 중간 요율은 선형 보간, 중복 혜택은 개별 주문반응 합산이다.",
         "모델 연결 범위는 미등록, 즉시할인 5·7·10·12·15%, 구매적립 3·5·7%, 사은품 제공 여부다. 같은 기획의 고정 입력에 단일 조건을 적용해 미리 계산한다. 상한·쿠폰 구분·사은품 조건은 각 시나리오에 함께 표시한다."],
        ["카드·노출·광고비", "카드 6사의 청구할인(카드별 7·8·10%), 예상 시청 노출, 광고비를 조정한다. 순주문 배수와 회계 비율로 계산한다.",
         "현재 채택 모델에는 카드 요율·예상 노출·광고비 변경의 수요 반응을 검증한 출력이 없다. TV 판매예상수량은 사전 기획 입력이다. 추가 광고비는 별도 손익 가정으로 관리할 수 있다."],
        ["채팅과 타사 근거", "방송 페이지의 채팅은 현재 선택에 대한 로컬 문답이다. 기존 TV·온라인 조회에서는 편집기를 숨긴다. 타사 24개 공개 사례에는 기준일·출처 필터가 있다.",
         "시연에서 LLM이 고른 것으로 가정한 plan_id로 DB 조회 결과를 불러온다. LLM 역할은 검색과 설명이다. 숫자는 저장된 예측·실측에서 온다."],
        ["결과와 검증", "가상 방송은 순주문 건수·예상 매출·수수료·판촉비·광고비·공헌이익·목표달성률을 제공한다. 기존 조회는 방송 195800에 한해 5% 쿠폰의 두 안을 표시한다.",
         "수량(개), 공헌이익(원), 미등록 대비 두 지표의 변화, 실제 매칭 차이·오차를 제공한다. 기존 시청 1,000명당 순주문(건) 검증과 채택 모델의 상품수량(개)은 단위가 다르다."],
    ]
    return table(["화면 기능", "현재 동작", "모델 연결 방식"], rows)


def contract_html():
    rows = [
        ["기획안 DB", "TV 방송 ID 또는 온라인 채널·중분류·판매일", "기획 시점, 상품·편성, 당시 등록 혜택, 확정 목표액(원), 출처. TV는 판매예상수량 포함."],
        ["1단계 · 수준 예측", "동일 시점의 상품·편성·이력 X + 선택한 등록 혜택 T", "TV 총주문상품수량(개) 또는 온라인 완료주문 표본 순수량(개), 공헌이익(원). 미등록안도 같은 X로 계산."],
        ["2단계 · 증분과 근거", "1단계 적용안·미등록안 예측 + 같은 채널·조건의 실제 적용군·미등록군", "수량·이익 예측 차이, 실제 매칭 집단의 평균 차이, 적용·대조 건수, 셀 오차. 미집행 대안에는 해당 기획의 실적이 없다."],
        ["매출목표", "TV 편성 PSAL_GOAL_AMT, 실제 정산 NET_SALE_AMT", "매출목표는 목표달성률의 분모다. 사후 달성률은 실제 순매출 ÷ 목표. 기획 당시 예상 달성률은 같은 정의의 순매출 예측을 확보한 다음 계산한다."],
    ]
    return table(["단계", "입력", "화면에 보낼 값"], rows)


def load_export(directory):
    source = json.loads((directory / INPUT).read_text(encoding="utf-8"))
    plans = {row["broadcast_id"]: row for row in source["plans"]}
    db_path = directory / DB
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        goals = db.execute("SELECT plan_id, broadcast_id, target_net_sales_krw FROM historical_plan WHERE broadcast_id IS NOT NULL").fetchall()
        if len(goals) != len(plans):
            raise ValueError("Historical TV plan count differs between SQLite and the ranked export")
        for row in goals:
            plan = plans[row["broadcast_id"]]
            target = row["target_net_sales_krw"]
            if target is None or target != plan["original_goal_krw"]:
                raise ValueError(f"Target mismatch for {row['plan_id']}")
            plan["original_goal_krw"] = target
            plan["plan_id"] = row["plan_id"]
            settings = db.execute("SELECT * FROM tv_scenario WHERE plan_id = ?", (row["plan_id"],)).fetchall()
            packed = {s["code"]: s for s in plan["scenarios"]}
            if len(settings) != len(packed):
                raise ValueError(f"Scenario count mismatch for {row['plan_id']}")
            for entry in settings:
                scenario = packed[entry["setting"]]
                for key in scenario:
                    if key != "code":
                        if not isclose(scenario[key], entry[key], abs_tol=1e-7):
                            raise ValueError(f"Scenario mismatch for {row['plan_id']}/{entry['setting']}/{key}")
                        scenario[key] = entry[key]
        stable = [r[0] for r in db.execute("SELECT broadcast_id FROM tv_stable_ten ORDER BY stability_rank")]
        effect = [r[0] for r in db.execute("SELECT broadcast_id FROM tv_effect_leaderboard ORDER BY effect_rank LIMIT 10")]
        if stable != source["stability_top10"] or effect != source["effect_top10"]:
            raise ValueError("Ranked export differs from SQLite views")
    return source


def offer_label(offer):
    if offer["benefit"] == "gift":
        return "구매 사은품"
    if offer["benefit"] == "none":
        return "등록 혜택 없음"
    name = "즉시할인" if offer["benefit"] == "coupon" else "구매적립"
    return f"{name} {offer['rate_pct']}%" + (f" ({offer['coupon_class']})" if offer["coupon_class"] else "")


def won(value, signed=False):
    return f"{value:{'+' if signed else ''},.0f}원"


def scores_html(plans, stable, winner, balanced):
    rows = []
    for key in stable:
        p = plans[key]
        f, v = p["factual"], p["variation"]
        rows.append([p["stability_rank"], f"{p['channel']} · {key}", p["product"], offer_label(f),
                     won(p["original_goal_krw"]), f"{v['score_pct']:.2f}%", f"{v['units_range']:.2f}개",
                     won(v["profit_range_krw"]), won(f["delta_profit_krw"], True), won(f["observed_delta_profit_krw"], True)])
    headline = table(["시연 기준", "방송 · 상품", "실제 기획", "원본 매출목표", "예측 이익 증분", "매칭 실측 이익 차이", "변동성"],
                     [[desc, f"{x['channel']} {x['broadcast_id']} · {x['product']}", offer_label(x["factual"]), won(x["original_goal_krw"]),
                       won(x["factual"]["delta_profit_krw"], True), won(x["factual"]["observed_delta_profit_krw"], True),
                       f"{x['variation']['score_pct']:.2f}%"] for desc, x in [
                         ("실집행안의 추정 효과 최대", winner), ("조건 변경 시 변동 최소", plans[stable[0]]),
                         ("안정 10건 중 추정 효과 최대", balanced)]])
    ranking = table(["안정 순위", "채널 · 방송 ID", "상품", "실제 등록안", "매출목표", "변동성", "수량 범위폭",
                     "이익 범위폭", "실집행안 예측 이익 증분", "실제 매칭 이익 차이"], rows)
    return headline, ranking


APP = r"""
(() => {
  const data = JSON.parse(document.getElementById("case-data").textContent);
  const find = id => document.getElementById(id);
  const byID = new Map(data.plans.map(p => [p.broadcast_id, p]));
  const grid = new Map(data.grid.map(t => [t.code, t]));
  const number = (x, digits=0) => Number(x).toLocaleString("ko-KR", {minimumFractionDigits:digits, maximumFractionDigits:digits});
  const signed = (x, digits=0) => (x > 0 ? "+" : "") + number(x, digits);
  const set = (id, value) => { find(id).textContent=value; };
  function label(o) {
    if (o.benefit === "none") return "등록 혜택 없음";
    if (o.benefit === "gift") return "구매 사은품 제공";
    const kind = o.benefit === "coupon" ? "즉시할인 " : "구매적립 ";
    return kind + o.rate_pct + "% · 상한 " + number(o.cap_krw) + "원" + (o.coupon_class ? " · " + o.coupon_class : "");
  }
  let current;
  function load(id) {
    current = byID.get(Number(id));
    find("plan-choice").value=current.broadcast_id;
    find("goal").value=current.original_goal_krw;
    const sel=find("offer");
    sel.replaceChildren(new Option("과거 실제 등록안 · "+label(current.factual),"factual"));
    for (const t of data.grid) sel.add(new Option("공통 비교안 · "+label(t),t.code));
    sel.value="factual";
    const p=current;
    set("loaded",p.channel+" · 방송 "+p.broadcast_id+" · "+p.product);
    set("context",p.starts_at.slice(0,16).replace("T"," ")+" · "+p.duration_minutes+"분 "+(p.live?"생방송":"비생방송")+" · "+p.sku+
      " · 기준가 "+number(p.base_price_krw)+"원 · 판매예상수량 "+number(p.planned_units)+"개 · 기획 기준 "+data.planning_asof.slice(0,10));
    set("goal-source","방송 편성 원본 "+number(p.original_goal_krw)+"원");
    render();
  }
  function render(){
    const p=current, f=p.factual, code=find("offer").value, def=grid.get(code);
    const item = code === "factual" ? f : p.scenarios.find(s => s.code === code);
    const base = p.scenarios.find(s => s.code==="none");
    const same = code==="factual" || (def.code===f.code && def.cap_krw===f.cap_krw && def.coupon_class===f.coupon_class);
    const goal=Number(find("goal").value);
    const validGoal=Number.isSafeInteger(goal) && goal>0;
    set("goal-man",validGoal?number(goal/10000,4)+"만 원":"양의 정수 원 단위로 입력");
    set("goal-actual",validGoal?"과거 실제 등록안의 정산 순매출 "+number(f.actual_net_sales_krw)+"원 ÷ 현재 입력 목표 = "+number(100*f.actual_net_sales_krw/goal,2)+"% (사후 비교). 선택한 대안의 예상 순매출·달성률은 미산출.":"목표를 입력하면 과거 실제 등록안의 순매출과 비교한다.");
    set("selected-terms",label(code==="factual"?f:def));
    set("base-units",number(base.predicted_units,2)+"개");set("base-profit",number(base.predicted_profit_krw)+"원");
    set("selected-units",number(item.predicted_units,2)+"개");set("selected-profit",number(item.predicted_profit_krw)+"원");
    set("lift-units",signed(item.delta_units,2)+"개");set("lift-profit",signed(item.delta_profit_krw)+"원");
    set("actual-units",same?number(f.actual_units)+"개":"미관측");set("actual-profit",same?number(f.actual_profit_krw)+"원":"미관측");
    set("effect-units",same?signed(f.observed_delta_units,2)+"개":"—");set("effect-profit",same?signed(f.observed_delta_profit_krw)+"원":"—");
    set("err-units",same?number(Math.abs(f.delta_units-f.observed_delta_units),2)+"개":"—");set("err-profit",same?number(Math.abs(f.delta_profit_krw-f.observed_delta_profit_krw))+"원":"—");
    set("evidence",same?"당시 집행 조건과 일치한다. 매칭 대조는 "+p.matched_controls.map(c=>c.broadcast_id+" ("+c.starts_at.slice(0,10)+", 판매예상 "+c.planned_units+"개)").join(", ")+
      " 방송이며, 두 집단 모두 실제 카드할인을 허용한다.":"선택 방송의 이 조건은 미집행이다. 같은 회차의 실적과 실측 증분 오차는 확인할 수 없다.");
    set("support",code==="factual"?"집행안 근거 · 적용 1건, 미등록 대조 "+p.matched_controls.length+"건":
      "동일 SKU·채널에서 해당 상세 조건 학습 "+item.train_sku_channel_count+"건 · 후속 동일 매칭 조건 "+item.holdout_same_stratum_count+"건 (선택 방송 제외 "+item.holdout_other_count+"건)");
  }
  const select=find("plan-choice");
  for (const p of data.plans.slice().sort((a,b)=>a.stability_rank-b.stability_rank)){
    select.add(new Option("안정 "+p.stability_rank+"위 · "+p.channel+" "+p.broadcast_id+" · "+p.product,p.broadcast_id));
  }
  select.addEventListener("change",()=>load(select.value));
  find("load-effect").addEventListener("click",()=>load(data.effect_top10[0]));
  find("load-balanced").addEventListener("click",()=>load(data.balanced));
  find("load-stable").addEventListener("click",()=>{
    load(data.stability_top10[0]); find("plan-choice").focus();
  });
  find("offer").addEventListener("change",render);find("goal").addEventListener("input",render);
  load(data.effect_top10[0]);
})();
"""


def build(directory=DATA):
    data = load_export(directory)
    plans = {p["broadcast_id"]: p for p in data["plans"]}
    stable = data["stability_top10"]
    winner = plans[data["effect_top10"][0]]
    balanced = min((plans[key] for key in stable), key=lambda p: p["estimated_effect_rank"])
    data["balanced"] = balanced["broadcast_id"]
    encoded = (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
               .replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
               .replace("\u2028", r"\u2028").replace("\u2029", r"\u2029"))
    headline, ranking = scores_html(plans, stable, winner, balanced)
    counts = data["counts"]
    content = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>대시보드 모델 연결과 시연 기획안</title><style>{STYLE}</style></head><body>
<header><div><a href="../../../dashboard/md-promo-site/dist/index.html">기존 프로모션 대시보드 열기</a>
<h1>대시보드 모델 연결과 시연 기획안</h1><p>과거 합성 편성 기록에서 방송을 불러와 매출목표를 채우고, 동일한 방송 조건에서 혜택을 바꿔 본다.</p></div></header>
<nav aria-label="보고서 목차"><a href="#demo">기획안 불러오기</a><a href="#rank">안정성 10건</a><a href="#features">현재 화면과 연결 지점</a><a href="#contract">두 모델 입출력</a></nav>
<main><section id="demo"><h2>기획안 불러오기와 혜택 변경</h2>
<p>첫 화면은 실제 등록안의 <strong>예측 공헌이익 증분이 가장 큰 방송 {winner['broadcast_id']}</strong>이다.
다른 방송을 선택하면 상품·편성·판매예상수량·원본 매출목표와 당시 실행안이 함께 바뀐다.
LLM이 방송을 찾아온 과정은 시연 가정이다. 브라우저에는 SQLite에서 읽은 원 단위 목표와 사전 계산한 시나리오를 내장했다.</p>
<div class="controls"><label>과거 기획안<select id="plan-choice"></select></label>
<button id="load-effect" type="button">추정 효과 1위 불러오기</button><button id="load-balanced" class="secondary" type="button">안정 10건 중 효과 1위</button></div>
<h3 id="loaded" aria-live="polite"></h3><p id="context" class="context"></p>
<div class="inputs"><label>변경할 혜택 조건<select id="offer"></select></label><label>매출목표(원)<input type="number" min="1" step="1" id="goal"></label>
<div><strong>만 원 환산</strong><div class="num" id="goal-man"></div><small id="goal-source"></small></div></div>
<p class="muted" id="goal-actual"></p>
<div class="table-scroll"><table><thead><tr><th scope="col">비교 항목</th><th scope="col">총주문상품수량</th><th scope="col">공헌이익</th></tr></thead><tbody>
<tr><th scope="row">미등록안 예측</th><td id="base-units"></td><td id="base-profit"></td></tr>
<tr><th scope="row">선택안 예측 · <span id="selected-terms"></span></th><td id="selected-units"></td><td id="selected-profit"></td></tr>
<tr><th scope="row">같은 방송에서 예측한 증분</th><td id="lift-units"></td><td id="lift-profit"></td></tr>
<tr><th scope="row">선택 방송의 해당 조건 실제 실적</th><td id="actual-units"></td><td id="actual-profit"></td></tr>
<tr><th scope="row">적용·미등록 방송의 실측 차이</th><td id="effect-units"></td><td id="effect-profit"></td></tr>
<tr><th scope="row">예측 증분과 실측 차이의 절대오차</th><td id="err-units"></td><td id="err-profit"></td></tr></tbody></table></div>
<div class="box" role="status"><strong id="support"></strong><p id="evidence"></p></div>
<p class="muted">실제 등록안은 당시 쿠폰 구분(PL·MK·MD)과 상한을 복원한다. 공통 비교안은 즉시할인 MD·상한 25,000원, 구매적립 상한 12,000원으로 통일한다.
TV에서 구매 사은품은 등록 여부만 선택한다. 품목이나 가액을 개별 조정하는 입력은 없다. 목표를 수정하면 과거 실제 등록안의 순매출과의 비교 비율이 바뀐다. 채택식의 예측 대상은 수량과 공헌이익이다.</p>
<noscript>기획안 선택과 값 변경에는 자바스크립트가 필요하다. 아래 순위표는 그대로 볼 수 있다.</noscript></section>
<section id="rank"><h2>추정 효과와 조건 변경 시 안정성</h2>{headline}
<p>대상은 {data['period'][0]}~{data['period'][1]} TV 평가 방송 {counts['test_tv_airings']:,}건 중 실제 적용군과 미등록 대조군을 매칭했고
원본 매출목표를 확인한 <strong>{counts['eligible_matched_tv_plans']}건</strong>이다. 전체 채널의 매칭 적용 {counts['all_channel_matched_plans']}건 중 온라인은 중분류×판매일 단위이고, 이 단위의 편성 매출목표가 없어 이번 자동입력 시연에서는 TV를 사용한다.</p>
<p><b>추정 효과 순위</b>는 실제 집행안의 공헌이익 예측에서 같은 방송의 미등록안 예측을 뺀 원 금액이 큰 순서다.
<b>안정성 순위</b>는 모든 방송에 같은 {counts['scenarios']}개 조건을 적용해서 구한다. 수량과 이익 각각에서 최대−최소를 학습기간 해당 상품 규모로 나누고, 두 비율을 50%씩 합쳤다. 점수가 낮으면 입력을 바꿨을 때 두 예측값의 이동 폭이 작다.</p>
{ranking}
<button type="button" id="load-stable" class="secondary">변동성 1위 불러오기</button>
<p class="muted">동일 SKU·채널·시작 시각대·길이·생재방·분기에서 10개 상세 조건이 전부 실집행된 방송은 {counts['full_grid_observed_plans']}건이다.
이 순위는 모델의 조건 민감도를 보여준다. 각 행의 마지막 열은 당시 혜택을 실제 집행한 방송과 미등록 방송의 실적 차이다.
개별 예측 정확도와 인과 추정의 불확실성은 <a href="홈쇼핑_1단계예측과_2단계증분_연결.html#multi-offer">전체 기간별 검증 결과</a>에서 확인할 수 있다.</p></section>
<section id="features"><h2>현재 대시보드에서 연결할 기능</h2>{integration_html()}
<p>기존 방송 조회로 <strong>195800</strong>을 선택하면 5% 쿠폰의 예측·정산 표를 볼 수 있다. 이 방송의 원본 목표는 507,898원이다. 기존 시뮬레이터는 가상 ONETV 패션 한 편에 묶여 있어, 조회 결과를 여는 순간에도 그 편집 화면은 별도로 동작한다.
<a href="../../../dashboard/md-promo-site/dist/index.html">기존 대시보드</a> · <a href="../../../dashboard/md-promo-site/dist/broadcast.js">기존 계산식</a> · <a href="../../../tools/export_homeshop_dashboard_references.py">기존 조회 인덱스 생성</a></p></section>
<section id="contract"><h2>DB와 두 모델의 입출력</h2>{contract_html()}
<p>LLM의 조회 결과에서 <code>plan_id</code>를 읽고 <code>historical_plan</code>의 목표를 자동 입력한다. 효과 순위는 <code>tv_effect_leaderboard</code>, 안정성 순위는 <code>tv_stable_ten</code>, 혜택 변경은 <code>tv_scenario</code>, 실측 근거는 <code>matched_comparison</code>에서 가져온다.
파일로 열 수 있게 이 보고서는 생성 시점의 조회 결과를 함께 보관한다. 새 DB의 내용을 반영하려면 보고서를 다시 생성한다.</p>
<p><a href="{DB}">시연 DB · SQLite</a> · <a href="{INPUT}">시연 순위·조건별 결과 JSON</a> · <a href="stage2_multi_offer_replay.json">전체 매칭 실적</a> · <a href="../../../tools/homeshop_dashboard_integration_report.py">보고서 생성 코드</a></p></section></main>
<footer><a href="#demo">기획안 불러오기로 이동</a></footer><script type="application/json" id="case-data">{encoded}</script><script>{APP}</script></body></html>"""
    target = directory / OUTPUT
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as f:
        f.write(content)
    Path(f.name).replace(target)
    return target


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    print(build(cli.parse_args().data))
