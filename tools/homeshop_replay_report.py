"""Render content-specific estimates and retrospective replay evidence."""

from argparse import ArgumentParser
from html import escape
import json
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile

from build_homeshop_stage1_eda import table
from homeshop_content_att_results import DATA, SOURCE
from homeshop_factual_replay_examples import factual_examples
from homeshop_tree_report import STYLE


REPORT = "홈쇼핑_2단계_콘텐츠별_증분과_과거복원.html"
FLOW = "홈쇼핑_1단계_모델선택과_피처개선.html"
TREE = "홈쇼핑_1단계_트리모델_비교.html"
ADOPTED_MODEL = "stage1_adopted_model.json"
LABELS = {"none":"행사 미등록", "coupon":"쿠폰", "points":"적립", "gift":"사은품"}


def num(x, digits=2, signed=False):
    if x is None:
        return "—"
    return format(x, f"{'+' if signed else ''},.{digits}f")


def pair(r, names, digits=2):
    return " → ".join(num(r[k], digits) for k in names)


def arm_input(row):
    if row["registered_benefit"] not in ("coupon","points"):
        return LABELS[row["registered_benefit"]]
    return f'{LABELS[row["registered_benefit"]]} {num(row["DC_SAVU_RATE"],0)}%'


def interval(row, outcome):
    o = row["outcomes"][outcome]
    online = row["channel"] in ("EC","ETV")
    bounds = o["sensitivity"] if online else o["ci95"]
    if bounds is None:
        return "—"
    digits = 0 if outcome == "profit" else 2
    return " ~ ".join(num(v, digits, True) for v in bounds)


def att_table(rows):
    return table(["콘텐츠", "대조 / 처치", "적격 처치 중 매칭", "순수량 평균 대조 → 처치(개)",
                  "순수량 차이(개)", "이익 평균 대조 → 처치(원)", "이익 차이(원)", "이익 차이 범위¹(원)"],
        [[r["channel"], f'{r["n_control"]:,} / {r["n_treated"]:,}',
          f'{r["coverage_pct"]:.2f}% ({r["n_treated"]:,}/{r["eligible_treated"]:,})',
          pair(r["outcomes"]["net_units"], ("control","treated")), num(r["outcomes"]["net_units"]["att"],2,True),
          pair(r["outcomes"]["profit"], ("control","treated"),0), num(r["outcomes"]["profit"]["att"],0,True),
          interval(r,"profit")] for r in rows], "콘텐츠당 처치군 가중 실측 차이")


def all_effects(rows):
    result = []
    for ch in ("LIVE","ONETV","EC","ETV"):
        local = [r for r in rows if r["channel"] == ch]
        body = table(["처치 조건·대조 조건", "대조 / 처치", "매칭 조합", "처치 매칭률", "순수량 차이(개)",
            "순수량 리프트(%)", "순수량 차이 범위¹(개)", "이익 차이(원)", "이익 리프트(%)", "이익 차이 범위¹(원)"],
            [[r["label"], f'{r["n_control"]:,} / {r["n_treated"]:,}',r["blocks"], f'{r["coverage_pct"]:.2f}%',
              num(r["outcomes"]["net_units"]["att"],2,True),num(r["outcomes"]["net_units"]["lift_pct"],1,True),interval(r,"net_units"),
              num(r["outcomes"]["profit"]["att"],0,True), num(r["outcomes"]["profit"]["lift_pct"],1,True),interval(r,"profit")] for r in local],
            f"{ch} 혜택 유형 및 실측 요율별 결과")
        result.append(f"<details><summary>{ch} · 비교 {len(local)}종</summary>{body}</details>")
    return "".join(result)


def factual_table(results, key):
    contents=[]
    for r in results:
        b=r[key]
        ident = (f'{b["BD_START_DT"]:%Y-%m-%d %H:%M} · 방송 {b["BD_PRGM_ID"]} · {b["GOODS_CODE"]}'
                 if b.get("BD_PRGM_ID") is not None else f'{b["DATE"]} · {b["MGROUP"]}')
        contents.append([r["channel"], ident, b["CATEGORY_NM"], arm_input(b), num(b.get("SALE_EXPT_CQTY"),0),
           pair(b,("units_retained","units_actual")), pair(b,("profit_retained","profit_actual"),0),
           num(b["units_ae"]),num(b["profit_ae"],0),num(b["joint"],3)])
    return table(["유형", "일시·식별자", "중분류", "등록 혜택", "기획 판매예상수량(개)", "예측 → 실제 수량(개)", "예측 → 실제 이익(원)",
                  "수량 절대오차(개)","이익 절대오차(원)","종합 오차(%)"], contents, "기획 시점의 실적 예측과 이후 관측 실적 비교")


def render_factual(results):
    distribution=table(["유형", "전체 평가 행", "최소 종합오차(%)", "중앙 종합오차(%)", "90백분위 종합오차(%)",
                        "전체 행 수량 MAE(개)", "전체 행 이익 MAE(원)"],
        [[r["channel"], f'{r["n"]:,}', num(r["best"]["joint"],3),num(r["median"]),num(r["p90"]),
          num(r["mean_units"]),num(r["mean_profit"],0)] for r in results], "전체 평가기간 절대오차 분포")
    return f"""<p>실행된 기획 조건을 각 행에 그대로 주었을 때의 최종 채택식 예측을 평가했다. 방송은 총주문상품수량과 전수 공헌이익,
온라인은 표본 순상품수량과 표본 공헌이익을 원천 실적과 행별로 재대조했다. 미래 실적은 채점과 예시 선택에만 사용했다.</p>
<h3>유형별 오차가 가장 작은 실제 사례</h3>{factual_table(results,"best")}
<p>수량과 원화 이익을 함께 비교하기 위해 종합오차 = 100 × (수량 절대오차 ÷ 수량 학습 분모 + 이익 절대오차 ÷ 이익 학습 분모) ÷ 2로 정의했다.
두 목표에 같은 비중을 주는 것은 이번 사례 선정 기준이다. TV 분모는 해당 SKU의 학습 실적 절댓값 평균(관측 3회 미만 등은 중분류로 대체), 온라인은 채널·중분류 학습 평균이다. 동점은 날짜·식별자 순으로 정한다.</p>
{distribution}<details><summary>전체 분포의 중앙값에 가장 가까운 실제 사례</summary>{factual_table(results,"typical")}</details>"""


def transfer_table(rows):
    values = []
    for r in rows:
        u, p = (r["outcomes"][k] for k in ("net_units","profit"))
        values.append([r["channel"], r["train_blocks"], f'{r["scored_blocks"]} / {r["test_blocks"]}',
            f'{r["scored_control"]} / {r["scored_treated"]}', pair(u,("predicted","observed")),
            pair(p,("predicted","observed"),0), num(u["mae"]),num(p["mae"],0)])
    return table(["콘텐츠","학습 매칭 조합","평가한 조합 / 후속 매칭 조합","후속 대조 / 처치",
        "순수량 과거 추정 → 후속 관측차(개)","이익 과거 추정 → 후속 관측차(원)","조합별 수량 MAE(개)",
        "조합별 이익 MAE(원)"],values,"과거 채널·중분류 증분의 후속 기간 재현성")


def transfer_examples(rows):
    examples = []
    for r in rows:
        for key,label in (("best","최소 오차"),("median","중앙 오차 인접")):
            e = r[key]
            if not e:
                continue
            d=r["score_distribution"]
            examples.append([r["channel"],label," · ".join(e["treated_ids"]), " · ".join(e["control_ids"]),
                 pair(e["outcomes"]["net_units"],("predicted","observed")),
                 pair(e["outcomes"]["profit"],("predicted","observed"),0),
                 f'{num(e["score"])} / {num(d["p50"])} / {num(d["p90"])}'])
    return table(["유형","사례 선택","처치 식별자","대조 식별자","순수량 예측 → 관측차(개)",
                  "이익 예측 → 관측차(원)","종합오차 사례 / 유형 중앙 / 90백분위(%)"], examples,"과거 ATT 복원 사례")


def scenario_table(rows):
    values=[]
    for r in rows:
        if not r["cells"]:
            values.append([r["channel"],0,"0 / 0","평가 불가","평가 불가","—","—"])
            continue
        u,p = (r["metrics"][t] for t in ("units","profit"))
        values.append([r["channel"],r["cells"], f'{r["matched_control"]} / {r["matched_treated"]}',
            " → ".join(num(u.get(k)) for k in ("scenario_delta","actual_delta")),
            " → ".join(num(p.get(k),0) for k in ("scenario_delta","actual_delta")),
            num(u.get("scenario_abs_error_mean")),num(p.get("scenario_abs_error_mean"),0)])
    return table(["콘텐츠","후속 매칭 조합","후속 대조 / 쿠폰","수량 예측 → 관측차(개)","이익 예측 → 관측차(원)",
                  "조합별 수량 MAE(개)","조합별 이익 MAE(원)"],values,"동일 콘텐츠 시나리오 예측과 실제 집단 차이")


def best_scenarios(rows):
    cases=[]
    for r in rows:
        e=r.get("closest_scenario")
        if not e:
            cases.append([r["channel"],"후속 매칭 0개",*(["—"]*6)])
            continue
        def name(item):
            return " ".join(str(item.get(k) or "") for k in ("DATE","BD_PRGM_ID","CATEGORY_NM")).strip()
        d=r["distribution"]["scenario_joint_error"]
        cases.append([r["channel"]," · ".join(map(name,e["treated_rows"]))," · ".join(map(name,e["control_rows"])),
            pair(e["units"],("scenario_delta","actual_delta"),3),pair(e["profit"],("scenario_delta","actual_delta"),0),
            num(e["units"]["scenario_abs_error"],3),num(e["profit"]["scenario_abs_error"],0),
            f'{num(d["minimum"])} / {num(d["median"])} / {num(d["p90"])}'])
    return table(["콘텐츠","5% 쿠폰 회차·판매일","미등록 회차·판매일","수량 증분 예측 → 관측차(개)",
                  "이익 증분 예측 → 관측차(원)","수량 절대오차(개)","이익 절대오차(원)",
                  "종합오차 최소 / 중앙 / 90백분위(%)"],cases,"기획 시나리오 차이가 가장 잘 맞은 매칭 조합")


def highlight(rows):
    available=[r for r in rows if r.get("closest_scenario")]
    if not available:
        return "<p>후속 기간에 대조가 있는 조합이 없어 사례 선정이 불가능하다.</p>"
    r=min(available,key=lambda x:x["closest_scenario"]["scenario_joint_error"])
    e=r["closest_scenario"]
    u,p=e["units"],e["profit"]
    dist=r["distribution"]["scenario_joint_error"]
    info=e["treated_rows"][0]
    return f"""<aside><h3>발표에 쓸 수 있는 최소오차 사례 · {escape(r['channel'])} {escape(info['CATEGORY_NM'])}</h3>
<p>쿠폰 적용 {e['n_treated']}행(첫 판매일 {escape(info['DATE'])})과 미등록 {e['n_control']}행을 같은 조건에서 비교했다.
해당 쿠폰 콘텐츠의 기획 정보로 모형이 예상한 이익은 미등록 {num(p['treated_predicted_without_offer'],0)}원, 쿠폰 {num(p['treated_predicted'],0)}원이다.
예측 차이는 <strong>{num(p['scenario_delta'],0,True)}원</strong>이고, 미등록 실측 평균 {num(p['control_actual'],0)}원과 쿠폰 실측 평균 {num(p['treated_actual'],0)}원의 차이는
<strong>{num(p['actual_delta'],0,True)}원</strong>이다. 수량 차이는 예측 {num(u['scenario_delta'],3,True)}개, 관측 {num(u['actual_delta'],3,True)}개였다.</p>
<p>이 사례의 이익 차이 오차는 {num(p['scenario_abs_error'],0)}원이고, 쿠폰 적용 콘텐츠 자체의 이익 예측 오차는 {num(abs(p['treated_predicted']-p['treated_actual']),0)}원이다.
같은 유형의 {r['cells']}개 비교 조합에서 처치 수로 가중한 이익 차이 MAE는
{num(r['metrics']['profit']['scenario_abs_error_mean'],0)}원이었다. 사례의 종합오차는 {num(e['scenario_joint_error'])}%, 유형의 중앙값은 {num(dist['median'])}%다.
사례는 실적을 확인한 뒤 골랐다. 개별 기획안의 반사실 실적은 관측할 수 없고 양 군의 절대 실적 오차가 차이를 낼 때 상쇄될 수 있다.</p></aside>"""


def overlap_examples(rows):
    data = []
    for r in rows:
        e = r.get("largest_overlap")
        if e is None:
            continue
        item = e["treated_rows"][0]
        data.append([r["channel"], item["CATEGORY_NM"], " · ".join(x["DATE"] for x in e["treated_rows"]),
            f'{e["n_control"]} / {e["n_treated"]}', pair(e["profit"],("scenario_delta","actual_delta"),0),
            num(e["scenario_joint_error"])])
    return table(["콘텐츠","중분류","쿠폰 날짜","대조 / 쿠폰","이익 차이 예측 → 실측(원)","종합오차(%)"],
                 data,"처치·대조 표본 수로만 고른 비교 조합")


def build(directory=DATA, source=SOURCE):
    def read(name):
        return json.loads((directory/name).read_text(encoding="utf-8"))
    impact = read("stage2_content_att.json")
    matched = read("stage2_matched_replay.json")
    past = read("stage2_historical_att.json")
    result = impact["estimates"]
    coupon = [r for r in result if r["contrast"]=="coupon5"]
    historical = [r for r in past["summaries"] if r["contrast"]=="coupon5"]
    if matched.get("model_selection") != ADOPTED_MODEL:
        raise ValueError("Recalculate the matched replay with the adopted demand models before rendering")
    selection = read(ADOPTED_MODEL)
    ledger = selection["ledger"]
    factual = factual_examples(directory, source, ledger)
    scores = {(r["channel"], r["target"]): r for r in selection["scores"]}
    for summary in factual:
        for target in ("units", "profit"):
            score = scores[summary["channel"], target]
            if score["n"] != summary["n"] or not isclose(score["mae"], summary[f"mean_{target}"], abs_tol=1e-7):
                raise ValueError(f"Factual examples and adopted scores disagree for {summary['channel']}/{target}")
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>콘텐츠별 프로모션 증분과 과거 복원</title><style>{STYLE}
aside{{border-left:4px solid #347359;background:#f2f6f1;padding:6px 16px;margin:14px 0}}
thead th{{white-space:normal;min-width:6ch}}td{{white-space:normal}}summary{{margin-bottom:6px}}</style></head>
<body><header><div><a href="{FLOW}">1단계 모델 선택과 피처 개선</a> · <a href="홈쇼핑_1단계예측과_2단계증분_연결.html">모델링 순서도와 최종 검증</a><h1>콘텐츠별 프로모션 증분과 과거 복원</h1>
<p>LIVE·ONETV의 수량·공헌이익 예측에는 방송 기획 시점의 판매예상수량을 추가했다. EC·ETV는 기존 입력으로 예측했다.
전체 기간 효과는 매칭된 두 집단의 실적 차이로 추정했다. 아래에서 5% 쿠폰의 계산을 상세히 볼 수 있다.
<a href="홈쇼핑_1단계예측과_2단계증분_연결.html#multi-offer">쿠폰·적립·사은품 9개 조건의 후속 증분 오차</a> · <a href="홈쇼핑_1단계예측과_2단계증분_연결.html#planning-cards">실제 기획안과 실적</a></p></div></header>
<nav aria-label="목차"><div><a href="#overall">유형별 추정치</a><a href="#coupon">5% 쿠폰·요율별 추정</a>
<a href="#transfer">과거 증분 재현성</a><a href="#scenarios">기획안 복원 사례</a><a href="#individual">개별 실적 복원</a></div></nav><main>
<section id="overall"><h2>프로모션이 있던 콘텐츠와 없던 콘텐츠의 차이</h2>
<p>2023년 11월 1일~2026년 10월 20일의 21일 추적 완료분이다. TV는 40·60분 방송만 비교한다. 같은 SKU·채널·시작 시·예정 길이·생재방·연도분기에서
양쪽이 있는 편성을 찾는다. EC·ETV는 같은 채널·중분류·요일·연도분기의 판매일에서 비교한다. 각 조합의 처치·대조 실적 평균을 동일한 처치 건수 비중으로 가중했다.
TV 순수량은 고정 단가와 정산 내역으로 복원한 회차당 수량, 온라인은 완료 주문 표본의 중분류·판매일당 순수량이다.</p>
{att_table([r for r in result if r["contrast"]=="promo"])}
<p><strong>TV의 운영상 O/X</strong>는 등록 행사 또는 방송 전수 청구할인 실현이 있으면 O, 미등록이고 청구할인 0원이면 X다. 무이자 수수료만 발생한 방송은 X다.
실현 카드할인은 구매 과정에서 결정되므로 이 O/X 차이에는 구매자의 선택이 포함된다. <strong>온라인 O/X</strong>는 행사 등록 유무다.</p>
<p>¹ TV 범위는 SKU 단위 3,000회 재표집 95% 구간이다. 온라인 범위는 연도분기를 하나씩 제외했을 때의 최솟값~최댓값이다. 온라인에는 이 표에서 95% 구간을 산출하지 않았다.
TV의 두 이익 구간은 0을 포함한다. 관측되지 않은 재고·기획 판단과 적용군 매칭률을 함께 고려해야 한다.</p></section>
<section id="coupon"><h2>네 콘텐츠에 공통인 처치 · 5% 쿠폰 등록</h2>
<p>기준은 등록 행사 없음이며 양쪽 모두 카드 사용을 허용했다. O/X와 5% 쿠폰은 비교 대상과 분모가 다르다.</p>
{att_table(coupon)}<h3>유형·요율별 상세</h3>{all_effects(result)}</section>
<section id="transfer"><h2>과거의 2단계 증분이 후속 기간에도 재현됐는가</h2>
<p>2026년 8월 1일을 기준으로 방송은 7월 11일 0시까지 종료한 43,252회, 온라인은 7월 10일까지 13,762행의 확정 실적을 사용했다.
이 자료에서만 채널·중분류별 5% 쿠폰 증분을 추정해 고정했다. 8월 1일~10월 20일의 별도 매칭 조합에서 처치군−대조군 실측 차이를 구해 예측과 대조했다.
학습·평가 사이에 같은 방송이나 온라인 행사를 중복시키지 않았고, 학습에 비교 가능한 품목이 없으면 그 품목 예측은 보류했다.</p>
{transfer_table(historical)}<p>수량과 이익은 모두 2단계와 같은 결과 단위다. 조합별 MAE는 먼저 각 조합의 절대오차를 계산한 뒤 처치 행 수로 가중했다.
TV의 LIVE는 이 기간에 5% 쿠폰 대조 조합이 없고 ONETV는 단 한 조합이다. 평가 대상은 관측된 두 집단의 차이다.</p>
<details><summary>5% 과거 추정치의 최소·중앙 오차 사례와 실제 식별자</summary>{transfer_examples(historical)}
<p>두 결과의 절대오차를 학습기간 같은 채널·중분류의 각 결과 절댓값 평균으로 나눠 동일 가중했다. 분포에는 평가 조합마다 같은 비중을 주었다.</p></details>
<details><summary>운영상 O/X의 과거 추정치 복원</summary>{transfer_table([r for r in past['summaries'] if r['contrast']=='promo'])}
<p>TV의 실현 카드 조건을 포함한 이 비교는 과거 관측 차이의 재현성 점검이다.</p></details></section>
<section id="scenarios"><h2>기획안 복원 · 같은 콘텐츠에 5% 쿠폰을 붙였을 때</h2>
<p>후속 기간에 실제 쿠폰을 편성한 콘텐츠의 사전 조건을 고정해 5% 쿠폰을 등록한 안과 등록 행사가 없는 안을 각각 예측한다.
TV는 두 안에 같은 기획 판매예상수량(<code>SALE_EXPT_CQTY</code>)을 입력했다. EC·ETV는 기존 모델의 방문·판매 이력을 사용했다.
예측한 차이와 해당 조합의 실제 쿠폰군−미등록군 차이를 대조한다. TV의 1단계 수량은 취소·반품 전 총주문수량이므로 이 표의 방송 실측도 총수량으로 맞췄다.
온라인 수량은 표본 순수량이며 이익은 양쪽 모두 공헌이익이다. <a href="홈쇼핑_1단계예측과_2단계증분_연결.html#support">품목 규모로 정규화한 오차와 0원·0개 증분 기준선 비교</a></p>{scenario_table(matched["channels"])}
{highlight(matched["channels"])}<h3>콘텐츠별 종합오차가 가장 작은 매칭 조합</h3>{best_scenarios(matched["channels"])}
<p>수량·이익의 증분 절대오차를 각 목표의 학습기간 규모로 나눈 비율을 50%씩 합쳐 선정했다. 각 조합의 분모에는 두 군의 평균 학습 규모를 동일 비중으로 반영했다.
최소·중앙·90백분위는 조합별 분포다. 같은 결과를 본 기간을 모델 검토에도 사용했으므로 전향적 검증은 이후 기간이 필요하다.</p>
<details><summary>실제 오차를 보지 않고 대조·처치 표본 수로 고르면</summary>
<p>두 군 중 작은 쪽의 표본 수가 가장 많은 조합을 고르고, 동점이면 두 군의 합이 큰 조합을 쓴다.</p>
{overlap_examples(matched["channels"])}</details></section>
<section id="individual"><h2>개별 방송·판매일의 실제 실적 복원</h2>{render_factual(factual)}</section>
<section><h2>발표에서 사용할 근거</h2><p>유형별 효과는 전체 매칭 표본의 추정치·범위·매칭률을 제시한다. 예측 성능에는 후속 기간 전체의 MAE와 비교 조합 수를 사용한다.
최소오차 사례는 계산을 재현하는 예시로 제시한다. 실제 지원 효과를 검증하려면 사례 선택과 모델을 먼저 고정하고, 새로운 유사 편성에서 고객 고지 전 기본안과 쿠폰안을 배정해 결과를 비교한다.</p>
<p><a href="stage2_multi_offer_replay.json">9개 등록 조건의 후속 매칭 전 조합</a> · <a href="stage2_planning_cards.json">대시보드용 기획안</a> ·
<a href="stage2_content_att.json">유형별 44개 관측 비교</a> · <a href="stage2_historical_att.json">과거 증분 복원과 표본 식별자</a> ·
<a href="stage2_matched_replay.json">채택 모델의 기획안 복원 전 조합과 개별 입력</a> · <a href="{ADOPTED_MODEL}">1단계 모델 선택과 성능</a> ·
<a href="{escape(ledger, quote=True)}">채택 모델의 평가 행별 예측과 실적</a> ·
<a href="{TREE}#stage2-matched">기존 통합 TV 결과와 추정 기준</a></p>
<details><summary>원천 패널에서 이 보고서를 재현하는 순서</summary><ol>
<li><a href="../../../tools/homeshop_content_att_results.py">콘텐츠 유형·요율별 실측 추정치 계산</a></li>
<li><a href="../../../tools/homeshop_historical_att.py">과거 추정치의 후속 기간 검증</a></li>
<li><a href="../../../tools/homeshop_matched_replay.py">채택 모델의 동일 콘텐츠 쿠폰 시나리오 복원</a></li>
<li><a href="../../../tools/homeshop_replay_report.py">행별 예시 검산 및 HTML 생성</a></li>
</ol></details></section>
</main><footer><div><a href="{FLOW}">1단계 모델·피처 선택 과정</a></div></footer></body></html>"""
    target=directory / REPORT
    with NamedTemporaryFile(mode="w",encoding="utf-8",dir=directory,delete=False) as f:
        f.write(html)
    Path(f.name).replace(target)
    return target


if __name__=="__main__":
    opts=ArgumentParser(description=__doc__)
    opts.add_argument("--data",type=Path,default=DATA)
    opts.add_argument("--source",type=Path,default=SOURCE)
    args=opts.parse_args()
    print(build(args.data,args.source))
