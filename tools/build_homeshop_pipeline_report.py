"""Build the single-file Korean report covering source data, modeling and the deployed demo."""
from argparse import ArgumentParser
from contextlib import closing
import gzip
import hashlib
from html import escape
import json
from math import isclose
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

from build_homeshop_stage1_eda import table
from homeshop_pipeline_data_chapter import render_data
from homeshop_pipeline_effect_chapter import render_effects, render_interaction_limits
from homeshop_pipeline_model_chapter import render_models


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homeshop_runtime.predictor import Predictor


DATA = ROOT / "data/processed/homeshop"
OUTPUT = "홈쇼핑_전처리부터_최종모델까지.html"
STEPS = [
    ("source", "원천과 품질 점검"), ("panel", "패널과 대조군"), ("eda", "EDA와 변수 설계"),
    ("training", "학습과 모델 비교"), ("features", "피처 검증과 채택"),
    ("performance", "채널별 예측 성능"), ("effects", "프로모션 증분 추정"),
    ("replay", "과거 실적 복원"), ("interaction-limits", "복수 혜택 효과의 한계"),
    ("build", "최종 모델 빌드와 시연"), ("lineage", "재현 경로와 원기록"),
]

STYLE = """
:root{--ink:#20322c;--mid:#476053;--green:#175642;--paper:#fff;--soft:#edf4ed;--line:#d9e2d8;--page:#f5f5ef}
*{box-sizing:border-box}html{scroll-padding-top:18px}body{margin:0;color:var(--ink);background:var(--page);
font:16px/1.72 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans CJK KR",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
.frame{max-width:1430px;margin:0 auto;padding:0 3.5%}.mast{background:#193f34;color:#fff;border-bottom:5px solid #a9bd75}
.mast .frame{padding-top:30px;padding-bottom:28px}.mast h1{font-size:clamp(1.9rem,3.5vw,3rem);letter-spacing:-.06em;line-height:1.25;margin:0 0 10px}
.mast p{margin:5px 0;color:#e0eae1;max-width:82ch}.layout{display:grid;grid-template-columns:minmax(170px,206px) minmax(0,1fr);gap:24px;padding-top:24px;align-items:start}
.toc{position:sticky;top:14px;padding:15px 12px 16px;background:#fff;border:1px solid var(--line);border-radius:10px;max-height:95vh;overflow:auto;font-size:.88rem}
.toc strong{display:block;padding:4px 8px 7px}.toc a{display:block;padding:4px 8px;text-decoration:none;color:var(--mid);border-radius:4px}
.toc a:hover,.toc a:focus-visible{background:var(--soft);color:var(--green)}.toc ol{margin:0;padding-left:1.85em}.toc li{padding-left:0;margin:0}.toc li::marker{color:#6e8476;font-variant-numeric:tabular-nums}
main{min-width:0}main>section{margin:0 0 20px;padding:clamp(17px,2.4vw,33px);background:var(--paper);border:1px solid var(--line);border-radius:10px}
h2{margin:0 0 14px;font-size:clamp(1.4rem,2.3vw,1.85rem);letter-spacing:-.045em;line-height:1.35}h3{font-size:1.1rem;line-height:1.5;margin:24px 0 8px}h4{margin:18px 0 4px}
p{margin:8px 0 13px}strong,b{font-weight:700}a{color:#146544;text-underline-offset:.2em}
ul,ol{padding-left:1.45em}li{margin:.25em 0}p,li{max-width:107ch}
.callout,.meeting,.note,.decision{background:#f1f6ed;border-left:3px solid #5e855b;border-radius:3px;padding:11px 15px;margin:13px 0}
.sources,.source,.meta,figcaption{font-size:.88rem;color:var(--mid)}.tablewrap,.table-scroll{margin:10px 0 20px;overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.89rem;line-height:1.5;font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:650;color:var(--mid);padding:0 0 6px}th,td{padding:8px 10px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
thead th{background:#eaf0e8;color:#294636}tbody th{font-weight:650}tbody tr:nth-child(even){background:#fafbf7}
code,pre{font-family:Consolas,"Courier New",monospace}code{font-size:.9em;background:#eef1ec;border-radius:3px;padding:1px 4px}
pre{white-space:pre-wrap;background:#edf1eb;border-radius:6px;padding:12px 16px;overflow:auto;font-size:.86rem}
details{margin:12px 0;padding:8px 0;border-top:1px solid var(--line)}summary{color:var(--green);cursor:pointer;font-weight:650}
summary:hover,a:hover{text-decoration:underline}summary:focus-visible,a:focus-visible{outline:3px solid #b18042;outline-offset:2px}
figure{margin:15px 0}img,svg{max-width:100%;height:auto}.tile-grid,.branches{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
.tile-grid>div,.branches>div{padding:12px 15px;border:1px solid var(--line);border-radius:6px}.tile-grid h3,.branches h3{margin:0}
footer{padding:10px 0 26px;font-size:.9rem}.file-list li{margin:.4em 0}.file-list span{color:var(--mid)}
.pipeline-map{--accent:#cf1733;--accent-ink:#861333;--accent-soft:#fff2f4;--connector:#bf586c;--gap:20px}
.pipeline-map figure{margin:18px 0 26px}
.pipeline-map figcaption{margin:0 0 10px;color:var(--ink);font-weight:700;font-size:1.04rem}
.pipeline-node{min-width:0;padding:12px 15px;border:1px solid #ead8dd;border-radius:6px;background:#fff;font-size:.9rem;line-height:1.52;color:#404951}
.pipeline-node>strong,.pipeline-node>a{display:block;margin:0 0 4px;color:var(--accent-ink);font-size:1rem;font-weight:700}
.pipeline-node p{margin:4px 0 0}
.pipeline-shared{max-width:68ch;margin:0 auto;text-align:center;background:var(--accent-soft);border-top:3px solid var(--accent)}
.pipeline-channels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--gap)}
.pipeline-lane{display:grid;grid-template-rows:minmax(0,1fr) 25px minmax(0,1fr);min-width:0}
.pipeline-lane .pipeline-node:first-child{border-top:3px solid var(--accent)}
.pipeline-summary{color:var(--accent-ink);font-weight:700}
.pipeline-arrow,.pipeline-junction{position:relative;height:25px;color:var(--connector)}
.pipeline-arrow::before,.pipeline-junction::before,.pipeline-junction::after,.pipeline-junction span{position:absolute;content:"";background:currentColor}
.pipeline-arrow::before{top:0;bottom:5px;width:1px;left:50%}
.pipeline-arrow::after{position:absolute;content:"";width:7px;height:7px;left:50%;bottom:5px;border:solid currentColor;border-width:0 1.5px 1.5px 0;transform:translateX(-50%) rotate(45deg)}
.pipeline-junction::before{left:calc(25% - var(--gap)/4);right:calc(25% - var(--gap)/4);top:50%;height:1px}
.pipeline-junction::after{left:50%;top:0;width:1px;height:50%}
.pipeline-junction span{top:50%;bottom:0;width:1px}
.pipeline-junction span:first-child{left:calc(25% - var(--gap)/4)}
.pipeline-junction span:last-child{right:calc(25% - var(--gap)/4)}
.pipeline-junction--merge{transform:rotate(180deg)}
@media(max-width:950px){.layout{grid-template-columns:1fr;gap:14px;padding-top:16px}.toc{position:static;max-height:none}.toc ol{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));column-gap:21px}}
@media(max-width:650px){.frame{padding-left:12px;padding-right:12px}.tile-grid,.branches{grid-template-columns:1fr}.toc ol{grid-template-columns:1fr 1fr}
.pipeline-channels{grid-template-columns:1fr;gap:14px;margin-block:14px}.pipeline-lane{grid-template-rows:auto 25px auto}
.pipeline-shared{max-width:none;text-align:left}.pipeline-junction{display:none}
.tablewrap table,.table-scroll table{min-width:610px}th,td{padding:6px 8px}.mast .frame{padding-top:20px;padding-bottom:20px}}
@media print{body{font-size:10pt;background:#fff}.mast{background:white;color:#17291c}.mast p{color:#324f3a}
.frame{padding:0;max-width:none}.layout{display:block}.toc,footer{display:none}main>section{border:0;margin:0;padding:14px 0}
.tablewrap,.table-scroll{overflow:visible}table{font-size:8pt}.tablewrap table,.table-scroll table{min-width:0}thead{display:table-header-group}tr,figure,.callout{break-inside:avoid}h2,h3,summary{break-after:avoid}a{color:#234f37}}
"""


def pipeline_diagrams(source_count, effects, adopted):
    tv_reference = effects["tv_reference"]["promo"]
    tv_rows = tv_reference["eligible_control"] + tv_reference["eligible_treated"]
    online_rows = sum(
        estimate["eligible_control"] + estimate["eligible_treated"]
        for estimate in effects["estimates"]
        if estimate["contrast"] == "promo" and estimate["channel"] in ("EC", "ETV")
    )
    arrow = '<div class="pipeline-arrow" aria-hidden="true"></div>'
    return f"""
<section id="pipeline-diagram" class="pipeline-map"><h2>데이터 전처리와 모델링 구조도</h2>
<figure aria-labelledby="preprocessing-caption">
  <figcaption id="preprocessing-caption">원천 데이터에서 채널별 분석 패널까지</figcaption>
  <div class="pipeline-node pipeline-shared">
    <a href="#source">원천 {source_count}개 테이블과 품질 점검</a>
    <p>편성·상품·방송 실적, 행사·사은품, 온라인 방문, 주문·결제, 월 정산</p>
    <p>키의 유일성, 결합 전후 행 수·수량·금액, 정산 합계를 대조</p>
  </div>
  <div class="pipeline-junction" aria-hidden="true"><span></span><span></span></div>
  <div class="pipeline-channels">
    <div class="pipeline-lane" role="group" aria-label="TV 전처리 경로">
      <div class="pipeline-node">
        <strong>TV · LIVE / ONETV</strong>
        <p>방송 ID로 편성·대표 SKU·전수 실적 결합. 등록 행사와 상품 속성을 붙여 회차별 한 행 구성</p>
      </div>
      {arrow}
      <div class="pipeline-node">
        <a href="#panel">TV 회차 패널</a>
        <p>40·60분 방송 중 반품 추적 21일을 확보한 <b>{tv_rows:,}회</b></p>
        <p class="pipeline-summary">예측 정답 · 총주문상품수량과 전수 공헌이익</p>
      </div>
    </div>
    <div class="pipeline-lane" role="group" aria-label="온라인 전처리 경로">
      <div class="pipeline-node">
        <strong>온라인 · EC / ETV</strong>
        <p>혜택 사용·사은품을 주문행 키로 먼저 집계. 주문 실적을 채널×중분류×판매일로 합산해 방문·행사 원장에 결합</p>
      </div>
      {arrow}
      <div class="pipeline-node">
        <a href="#panel">온라인 판매일 패널</a>
        <p>주문 표본 0건인 셀도 유지. 반품 추적 21일을 확보한 <b>{online_rows:,}행</b></p>
        <p class="pipeline-summary">예측 정답 · 표본 순판매수량과 표본 공헌이익</p>
      </div>
    </div>
  </div>
</figure>
<figure aria-labelledby="modeling-caption">
  <figcaption id="modeling-caption">기획안 예측과 실제 집행 기록이 만나는 지점</figcaption>
  <div class="pipeline-channels">
    <div class="pipeline-lane" role="group" aria-label="모델 학습과 예측 증분 경로">
      <div class="pipeline-node">
        <a href="#training">1단계 · 기획안 실적 예측 모델 학습</a>
        <p>기획 시점 이전 이력으로 <a href="#eda">피처를 구성</a>하고 시간순으로 학습·평가. 기존식과 트리 7종을 비교한 뒤 입력을 검증</p>
        <p><b>TV</b> 수량·마진 분해식에 <a href="#features">판매예상수량</a> 추가</p>
        <p><b>온라인</b> EC 수량은 릿지, ETV 수량은 규모 보정 부스팅, 공헌이익은 두 채널 모두 릿지</p>
      </div>
      {arrow}
      <div class="pipeline-node">
        <a href="#effects">예측 경로 · 같은 콘텐츠의 두 기획안</a>
        <p>상품·편성·사전 이력은 고정하고 등록 혜택과 그 혜택에 따라 달라지는 피처를 바꿔 수량·이익을 두 번 예측</p>
        <p class="pipeline-summary">예상 증분 = 적용안 예측 − 미등록안 예측</p>
      </div>
    </div>
    <div class="pipeline-lane" role="group" aria-label="실제 집행 기록과 매칭 차이 경로">
      <div class="pipeline-node">
        <a href="#panel">관측 경로 · 채널별 실적 패널</a>
        <p>실제로 혜택을 등록한 행과 미등록 행을 찾음. 등록 혜택을 비교할 때 두 집단 모두 카드할인 실현을 허용</p>
        <p>전체 기간의 매칭은 정산 순수량·공헌이익의 평균 차이 추정에 사용</p>
      </div>
      {arrow}
      <div class="pipeline-node">
        <a href="#effects">실측 경로 · 후속 기간 적용군과 대조군 매칭</a>
        <p><b>TV</b> SKU·채널·시작 시·길이·생재방·연도분기</p>
        <p><b>온라인</b> 채널·중분류·요일·연도분기</p>
        <p class="pipeline-summary">관측 차이 = 적용군 실적 평균 − 미등록군 실적 평균</p>
      </div>
    </div>
  </div>
  <div class="pipeline-junction pipeline-junction--merge" aria-hidden="true"><span></span><span></span></div>
  <div class="pipeline-node pipeline-shared">
    <a href="#effects">2단계 · 예상 증분을 매칭 실측과 검증</a>
    <p>{adopted["test_start"]} ~ {adopted["test_end"]}의 실제 집행 조건 9개에서 매칭이 있는 조합의 수량·이익 증분 오차 계산</p>
  </div>
  {arrow}
  <div class="pipeline-node pipeline-shared">
    <a href="#build">대시보드 · TV 기획안 비교</a>
    <p>채택 TV 모델과 대조 회차 DB를 연결해 두 기획안의 예측·증분과 관측 근거를 표시</p>
  </div>
</figure></section>
"""


def serving_chapter(directory, runtime):
    db_path = runtime / "artifacts/demo_pairs.sqlite"
    model_path = runtime / "artifacts/tv_model.json.gz"
    bundle = json.loads(gzip.decompress(model_path.read_bytes()))
    predictor = Predictor(model_path)
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        paired = db.execute("SELECT * FROM demo_pair ORDER BY stability_rank").fetchall()
        if len(paired) != 10 or set(predictor.plan_ids) != {p["treated_broadcast_id"] for p in paired}:
            raise ValueError("Packaged model and paired demo database disagree")
        comparisons = db.execute("SELECT * FROM tv_scenario JOIN historical_plan USING(plan_id)").fetchall()
        historical = db.execute("SELECT * FROM historical_effect").fetchall()
        actual_keys = {(row["broadcast_id"], row["setting"]) for row in comparisons}
        required_keys = {(bid, setting) for bid in predictor.plan_ids for setting in predictor.settings if setting != "factual"}
        if actual_keys != required_keys or len(comparisons) != len(required_keys):
            raise ValueError("Scenario ledger is incomplete")
        if {row["broadcast_id"] for row in historical} != predictor.plan_ids or len(historical) != len(paired):
            raise ValueError("Historical ledger is incomplete")
        for row in [*comparisons, *historical]:
            scenario = "setting" in row.keys()
            pred = predictor.predict(row["broadcast_id"], row["setting"] if scenario else "factual")
            expected = [row["predicted_units"] if scenario else row["on_units"],
                        row["predicted_profit_krw"] if scenario else row["on_profit_krw"],
                        row["delta_units"], row["delta_profit_krw"]]
            if not all(isclose(pred[k], val, abs_tol=1e-5, rel_tol=1e-10) for k, val in zip(
                       ("predicted_units","predicted_profit_krw","delta_units","delta_profit_krw"), expected, strict=True)):
                raise ValueError(f"Portable model mismatch for broadcast {row['broadcast_id']}")
        case = max(historical, key=lambda r: r["delta_profit_krw"])
        controls = {row["treated_broadcast_id"]: row["control_broadcast_id"] for row in paired}

    for file, expected in bundle["source_sha256"].items():
        with (directory / file).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Packaged model and archived source differ: {file}")
    bid = case["broadcast_id"]
    if bid != 198805:
        raise ValueError("Review worked example when the deployed ten plans change")
    prediction = predictor.predict(bid, "points5")
    contexts = bundle["plans"][str(bid)]["contexts"]
    idx = {k: i for i,k in enumerate(bundle["features"])}
    example = []
    for label, key in (("같은 편성·혜택 유형의 과거 기준수량", "historical_slot_units"),
                       ("SKU 이력을 반영한 기준수량", "historical_unit_estimate")):
        example.append([label, f'{contexts["none"][idx[key]]:,.2f}개', f'{contexts["points"][idx[key]]:,.2f}개'])
    example += [["예상 총주문상품수량", f'{prediction["baseline_units"]:.2f}개', f'{prediction["predicted_units"]:.2f}개'],
                ["예상 공헌이익", f'{prediction["baseline_profit_krw"]:,.0f}원', f'{prediction["predicted_profit_krw"]:,.0f}원']]
    case_table = table(["기획 시점 기준", "미등록안", "구매적립 5%안"], example, "같은 기획 X에서 혜택을 바꿨을 때의 이력 피처와 모델 출력")
    num_trees = {k: len(val["trees"]) for k,val in bundle["components"].items() if val}
    schema = [
        ("상품·편성·시점", "CHANNEL MGROUP LIVE_YN weekday start_hour EXPT_RUN_MTIME BASE_PRICE month_sin month_cos SALE_EXPT_CQTY",
         "채널·상품군·생재방·편성 시간·예정 길이·기준가·계절·사전 예상수량"),
        ("현재 혜택 조건", "registered_benefit coupon_class offer_rate_pct offer_cap_krw effective_unit_benefit_rate",
         "등록 유형·쿠폰 구분·명목 요율·상한·기준가에 한도를 적용한 실효 혜택률"),
        ("편성 및 상품 이력", "prior_airings prior_units prior_profit previous_offer_kind days_since_product_airing previous_offer_rate_pct recent_units_change goal_history_net_sales",
         "이전 방송 횟수·수량·이익·직전 행사·편성 간격과 변화·유사 편성의 과거 순매출"),
        ("편성·SKU 기준수요와 마진", "historical_slot_units historical_unit_estimate historical_margin sku_prior_n sku_units_relative_to_slot",
         "과거 편성의 기준수량, SKU 보정수량·관측수·상대 체급과 이익률. 혜택에 의존하는 이력은 해당 기획안에 맞게 반영"),
    ]
    schema_fields = [name for _, fields, _ in schema for name in fields.split()]
    if sorted(schema_fields) != sorted(idx):
        raise ValueError("Revise the input dictionary for the current TV model")
    inputs = table(["입력 묶음", "배포 모델 열 이름", "의미"], [[group, ", ".join(fields.split()), meaning]
                   for group, fields, meaning in schema], "실제 TV 모델 입력 28열")
    return f"""<section id="build"><h2>최종 모델 빌드와 대시보드 연결</h2>
<p>오프라인에서 평가한 콘텐츠는 LIVE·ONETV·EC·ETV다. 대시보드의 실모델 모드에는 방송 원본 목표와 실제 대조 회차가 확보된 TV {len(paired)}쌍을 담았다.
모델은 {bundle["training_n"]:,}개 방송에서 학습했다. 시연용 {len(paired)}쌍은 서버에서 조회하고 조건을 변경할 수 있는 방송 범위다.</p>
<ol><li><strong>채택식 재학습.</strong> 학습 종료와 반품 추적 기준을 고정한 뒤 판매예상수량을 포함한 입력 {len(idx)}개로 TV 수량·마진 분해식을 적합했다.
직접 수량 {num_trees["units"]}개, 과거 기준수량의 배율 {num_trees["multiplier"]}개, 공헌이익률 {num_trees["margin"]}개로 구성된 총 {sum(num_trees.values())}개 트리를 저장했다. 이 학습 표본에서 무판매 회차 보정항은 0이다.</li>
<li><strong>서버용 파일 생성.</strong> 분할값·범주 분기·결측 방향·잎 값을 압축 JSON으로 내보냈다. 방송별로 미등록·쿠폰·적립·사은품의 기획 이력을 고정하고, 요청에서 선택한 설정의 요율·한도·쿠폰 구분을 적용한다.
<code>demo_pairs.sqlite</code>에는 대상·대조 회차와 원본 목표, 정산 실적, 비교 근거를 넣었다.</li>
<li><strong>같은 예측인지 대조.</strong> 서버 추론 코드로 {len(historical)}개의 실제 집행안과 {len(comparisons)}개의 공통 시나리오를 실행해 두 목표의 예측값과 증분이 검증 원장과 일치하는지 이 문서 생성 시 확인했다.
서버 모델 버전은 <code>{escape(predictor.model_version)}</code>이다.</li></ol>
<details><summary>실제 모델에 들어가는 TV {len(idx)}열과 온라인 채택식 입력</summary>{inputs}
<p><strong>온라인 공통 입력.</strong> 채널×중분류, 요일과 연중 계절, 행사 유형·요율·상한·쿠폰 구분·사은품 고지가를 쓴다. 릿지는 콘텐츠와 요일·혜택의 상호작용도 학습한다.</p>
<p><strong>목표별 이력.</strong> EC 수량에는 최근 7일 세션 평균, 최근 4주 동일 요일 세션, 7일 대 28일 세션 변화가 추가된다.
EC·ETV 이익은 여기에 28일 정산 수량·이익, 7일 대 28일 수량 변화, 최근 등록·쿠폰 빈도와 등록 후 경과일을 결합한다.
ETV 수량은 유입·정산·혜택 이력에 채널×중분류 규모 보정을 적용한 포아송 부스팅으로 예측한다. 온라인 금액·수량은 주문 표본 단위다.</p>
<p class="sources"><a href="../../../tools/homeshop_content_online_features.py">온라인 이력 산식</a> · <a href="../../../tools/homeshop_online_demand_candidates.py">ETV 수량 설계</a></p></details>
<h3>원천값이 하나의 시연 응답이 되는 예시</h3>
<p>방송 {bid}는 {escape(case["starts_at"][:16].replace("T"," "))} 편성된 {case["channel"]}의 {escape(case["product"])}다.
대표 SKU <code>{escape(case["sku"])}</code>의 기준가 {case["price_krw"]:,}원, 편성 판매예상수량 {case["planned_units"]:,}개,
매출목표 {case["target_net_sales_krw"]:,}원을 방송 ID로 조회한다. 8월 1일을 이력 기준일로 고정한다. 두 기획안에 같은 상품·편성·판매예상수량이 들어가며, 혜택 유형을 바꾸면 그 유형의 과거 판매 이력도 다시 반영된다.</p>
{case_table}<p class="callout"><strong>구매적립 5%의 예측 증분은 {prediction["delta_units"]:+.2f}개, {prediction["delta_profit_krw"]:+,.0f}원이다.</strong>
이 방송이 실제로 집행한 혜택은 {case["rate_pct"]:.0f}% 쿠폰이므로 적립 5%안의 실적은 미관측이다. 실제 쿠폰안과 대조 방송 {controls[bid]}의 비교는 <a href="#replay">과거 복원 사례</a>에 있다.</p>
<h3>대시보드 요청과 반환</h3>
<p>‘최종 모델 시연 방송 10개’에서 자연어로 기획안을 찾으면 시연 DB의 일치하는 방송이 대화 안의 카드로 표시된다. 카드를 선택하면 같은 대화가 오른쪽에 붙고 기존 프로모션 시뮬레이터에 해당 방송의 원본 매출목표, 집행안과 모델 예측을 표시한다.
선택한 방송의 혜택을 화면이나 채팅에서 변경할 수 있다. 채팅에서는 대회 게이트웨이의 <code>gpt-6-sol</code>이 조회·예측 도구를 선택한다.
서버는 읽기 전용 DB에서 기획안을 가져온 뒤 모델을 실행해 미등록안, 선택안, 두 안의 차이, 매칭 근거를 반환한다. 같은 조건의 실제 집행 기록이 있는 경우에 실측과 오차를 표시한다.
매출목표는 원본을 자동 입력한다. 예상 목표 달성률을 제공하려면 분자에 해당하는 순매출을 별도 예측해야 한다.</p>
<p><strong>조작 가능한 혜택.</strong> 즉시할인 0~15%, 구매적립 0~7%, 사은품 표시가 0~7,000원, 카드할인 0~10%를 함께 조정할 수 있다. 쿠폰·적립 단일 조건에서는 선택한 요율을 트리에 직접 입력한다. 나무가 같은 구간으로 분기하면 가까운 두 요율의 예측값이 같을 수 있다. 사은품의 수요 반응은 제공 유무로 추정하고 가액은 구매당 총혜택에 반영한다. 쿠폰·적립·사은품 복합안은 단일안의 증분을 더한 가정 시나리오다. 카드할인을 포함하면 구매당 청구액과 총혜택을 계산하고 비교용으로 카드를 뺀 같은 구성의 수량·이익을 표시한다. 카드 제시율별 수요와 비용은 최종 TV 모델의 학습 범위 밖이다.</p>
<p>상단 권고는 현재 조합과 미등록안 사이의 예상 공헌이익 차이에 따른다. 하단의 공헌이익·판매수량 그래프는 각 지표별로 현재안의 추정 증분과 유사 사례의 집행·대조 방송 간 정산 차이를 비교한다. 유사 사례는 시연 DB에서 채널·상품 중분류와 혜택 유형으로 찾고 동일 SKU를 우선한다. 현재안과 실제 요율이 다르면 차이를 표시한다. 중간 요율의 예측력을 검증하려면 특정 관측 요율을 학습에서 제외한 뒤 해당 요율의 집행 실적 및 매칭 증분 오차를 따로 측정할 수 있다.</p>
<details><summary>검증 범위를 넓히려면 어떤 자료가 필요한가</summary><ul>
<li>편성안 작성·수정 시각과 당시 혜택 제안 이력을 연결하면 판매예상수량이 혜택 결정 전에 고정됐는지 확인할 수 있다.</li>
<li>카드사별 제시 요율·한도·대상과 미사용 기록, 재고·노출 계획을 확보하면 카드 제공과 실제 사용을 구분할 수 있다. 온라인 콘텐츠 ID와 주문 0건인 노출까지 연결하면 중분류·판매일보다 세밀한 분석이 가능하다.</li>
<li>검토에 사용하지 않은 새 기간의 실적을 확보해 같은 잣대로 재평가한다. 반복 가능한 편성에서는 기본안과 혜택안을 사전에 무작위 배정하면 MD의 배정 판단에 따른 교란을 줄일 수 있다.</li>
</ul></details>
<p class="sources"><a href="../../../tools/homeshop_export_runtime_model.py">학습 모델 내보내기</a> ·
<a href="../../../homeshop_runtime/predictor.py">서버 추론 산식</a> · <a href="../../../dashboard/md-promo-site/dist/model-architecture.html">서비스 구조와 배포 안내</a></p></section>"""


def lineage_chapter():
    rows = [
        ("원천 품질", "원천 Parquet 20개 · 테이블별 키와 기간", "행수·해시·무결성 점검 결과", "stage1_integrity.json", "profile_homeshop_raw.py", "check_homeshop_integrity.py"),
        ("분석 패널", "원천 테이블과 품질 점검 결과", "방송 실적 패널·주문 표본·열 사전", "stage2_manifest.json", "../src/homeshop_panel.py", "homeshop_content_online.py"),
        ("EDA", "방송·주문·판매일 패널", "대조군 지지 범위, 결과변수 분포와 피처 가설", "stage3_design_eda.json", "homeshop_design_eda.py", "homeshop_outcome_eda.py"),
        ("식과 피처 비교", "시점 제한 이력과 기획 조건", "기존식, 기본 트리 비교, 추가 피처 실험", "stage1_tree_comparison.json", "homeshop_forecast_improvement.py", "homeshop_tree_study.py"),
        ("최종 기획 입력", "기존 채택식과 피처 추가 실험", "TV·온라인 입력 선택과 평가행별 예측", "stage1_adopted_model.json", "homeshop_tv_plan_ablation.py", "homeshop_online_plan_ablation.py", "homeshop_adopted_model.py"),
        ("매칭과 과거 복원", "실제 집행안·미등록안과 정산 실적", "전체 기간 효과 및 후속 9개 설정의 예측·관측 차이", "stage2_multi_offer_replay.json", "homeshop_content_att_results.py", "homeshop_historical_att.py", "homeshop_matched_replay.py"),
        ("사례 선정", "후속 매칭 적용 행과 채택 모델", "실적 오차가 작은 기획안 및 시연용 안정성 상위 방송", "stage2_dashboard_demo_cases.json", "homeshop_planning_cards.py", "homeshop_dashboard_demo_cases.py"),
        ("배포용 빌드", "선정 방송 ID, 학습 원장과 정산 대조", "10쌍 DB·학습 트리·Linux 배포 묶음", "homeshop-demo-ncp.tar.gz", "homeshop_dashboard_demo_db.py", "export_homeshop_demo_pairs.py", "homeshop_export_runtime_model.py", "package_homeshop_runtime.py"),
    ]
    items = []
    for title, inputs, outputs, artifact, *scripts in rows:
        links = " · ".join(f'<a href="../../../tools/{escape(s,quote=True)}">{escape(Path(s).name)}</a>' for s in scripts)
        items.append(f'<tr><th scope="row">{title}</th><td>{inputs}</td><td>{outputs}<br><a href="{artifact}">{artifact}</a></td><td>{links}</td></tr>')
    return f"""<section id="lineage"><h2>재현 경로와 원기록</h2><p>각 행은 위 결정에 사용한 입력과 산출물을 연결한다. 파일명의 <code>stage0</code>~<code>stage3</code>는 저장 당시의 작업 이름이다. 본문의 1단계는 기획안 실적 예측, 2단계는 프로모션 증분 추정·검증을 뜻한다.</p>
<div class="tablewrap"><table><thead><tr><th>작업</th><th>입력</th><th>산출물</th><th>구현 파일</th></tr></thead><tbody>{''.join(items)}</tbody></table></div>
<details><summary>현재 산출물에서 다시 검증하고 이 문서를 갱신하는 방법</summary>
<p>프로젝트 루트의 분석용 Python 환경에서 실행한다. 첫 명령은 시연 API와 추론 모델을 임시 서버에서 점검하고, 두 번째 명령은 저장된 실험 결과와 모델을 읽어 이 HTML을 재생성한다.</p>
<pre><code>python deploy/homeshop/check.py --self-test
python tools/build_homeshop_pipeline_report.py</code></pre></details>
<p class="sources">세부 원기록 · <a href="홈쇼핑_원천데이터_탐색기.html">원천 열 사전</a> · <a href="홈쇼핑_1단계_인자별_EDA.html">인자별 가설과 그래프</a>
· <a href="홈쇼핑_1단계_모델선택과_피처개선.html">기존식과 트리 비교</a> · <a href="홈쇼핑_1단계예측과_2단계증분_연결.html">단계별 연결과 추가 실험</a> · <a href="홈쇼핑_대시보드_모델연결과_시연기획안.html">시연 후보 비교</a></p></section>"""


def build(directory=DATA):
    profile = json.loads((directory / "stage0_profile.json").read_text(encoding="utf-8"))
    adoption = json.loads((directory / "stage1_adopted_model.json").read_text(encoding="utf-8"))
    effects = json.loads((directory / "stage2_content_att.json").read_text(encoding="utf-8"))
    reference = effects["tv_reference"]["promo"]
    qty, profit = [next(r["nmae"] for r in adoption["scores"] if r["channel"] == "TV" and r["target"] == t) for t in ("units","profit")]
    navigation = "".join(f'<li><a href="#{k}">{v}</a></li>' for k,v in STEPS)
    sections = "".join([render_data(directory), render_models(directory), render_effects(directory),
                        render_interaction_limits(directory), serving_chapter(directory, ROOT / "homeshop_runtime"),
                        lineage_chapter()])
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>홈쇼핑 프로모션 예측 · 전처리부터 최종 모델까지</title><style>{STYLE}</style></head><body>
<header class="mast" id="top"><div class="frame"><h1>홈쇼핑 프로모션 예측 모델</h1>
<p>원천 데이터 전처리부터 모델 설계·학습, 프로모션 증분 검증, 대시보드용 모델 빌드까지</p>
<p>대상 채널　LIVE · ONETV · EC · ETV　｜　후속 평가　{adoption["test_start"]} ~ {adoption["test_end"]}</p></div></header>
<div class="frame layout"><nav class="toc" aria-label="목차"><strong>문서 순서</strong><a href="#overview">전체 흐름</a><a href="#pipeline-diagram">전처리·모델링 구조도</a><ol>{navigation}</ol></nav><main>
<section id="overview"><h2>기획에서 알고 싶은 두 값</h2>
<p><strong>이 기획에서 얼마나 팔리고 얼마를 남길까? 같은 기획에 혜택을 넣으면 그 값은 얼마나 달라질까?</strong>
첫 질문은 기획안별 수량과 공헌이익을 예측한다. 두 번째 질문은 같은 콘텐츠에서 혜택을 바꾼 예측 차이를 구하고, 실제 적용군과 미등록 대조군의 정산 차이로 검증한다.</p>
<p class="callout"><strong>TV에서 무엇을 대조했나.</strong> 전체 프로모션 유무를 볼 때는 등록 행사와 실제 카드할인이 모두 없는 40·60분 방송이 대조 후보다. 무이자 수수료만 발생한 방송도 여기에 포함한다.
대조 후보 {reference["eligible_control"]:,}회 중 같은 SKU·중분류와 편성 조건에서 혜택 회차가 확인된 것은 대조 {reference["n_control"]:,}회, 적용 {reference["n_treated"]:,}회다.
쿠폰·적립·사은품 각각의 효과를 볼 때는 카드할인이 양쪽에서 발생할 수 있는 등록 행사 미등록군과 비교한다. <a href="#panel">대조군 정의와 표본 수</a></p>
<p>TV의 후속 수량·이익 정규화 오차는 각각 <strong>{qty:.2f}% · {profit:.2f}%</strong>였다. 이 값은 개별 방송의 실적 예측 오차다.
혜택을 바꿀 때의 증분 오차는 양쪽 집단이 모두 관측되는 방송·판매일만으로 별도 평가한다. 아래 표와 사례는 프로젝트의 합성 홈쇼핑 데이터에서 계산했다.</p></section>
{pipeline_diagrams(len(profile["tables"]), effects, adoption)}
{sections}</main></div><footer class="frame"><a href="#top">문서 처음으로</a></footer>
<script>
const printFolded = new Set();
window.addEventListener('beforeprint', () => {{document.querySelectorAll('details:not([open])').forEach(el => {{printFolded.add(el); el.open=true;}});}});
window.addEventListener('afterprint', () => {{for (const el of printFolded) el.open=false; printFolded.clear();}});
</script></body></html>"""
    target = directory / OUTPUT
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as dest:
        dest.write(html)
    Path(dest.name).replace(target)
    return target


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(build(parser.parse_args().data))
