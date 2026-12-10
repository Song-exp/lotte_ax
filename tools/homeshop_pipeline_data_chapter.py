"""Render the preprocessing and EDA chapters from the current home-shopping artifacts."""

from html import escape
import json
from pathlib import Path

from bs4 import BeautifulSoup
import polars as pl


def _json(directory, filename):
    return json.loads((directory / filename).read_text(encoding="utf-8"))


def _table(headers, rows):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in rest)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{cells}</tr>')
    return f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _studies(directory):
    """Keep each archived graph, its cohort and its interpretation together inside the new file."""
    source = directory / "홈쇼핑_1단계_인자별_EDA.html"
    doc = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    groups = []
    count = 0
    for section in doc.select("section.features"):
        cards = []
        for article in section.select("article"):
            title = article.h3.get_text(" ", strip=True)
            hypothesis = article.select_one(".hypothesis").get_text(" ", strip=True)
            figure = article.figure
            img = figure.img
            if not img["src"].startswith("data:image/png;base64,"):
                raise ValueError(f"Expected an embedded EDA figure for {title}")
            img["style"] = "display:block;max-width:100%;height:auto"
            img["loading"] = "lazy"
            figure.table.wrap(doc.new_tag("div", attrs={"class": "tablewrap"}))
            results = []
            for heading in article.select(".reading h4"):
                label = heading.get_text(strip=True)
                if label == "모델 반영":
                    label = "이 후보를 검토했을 때의 판단"
                value = heading.find_next_sibling("p").get_text(" ", strip=True)
                results.append(f"<p><strong>{escape(label)}</strong>　{escape(value)}</p>")
            cards.append(
                f'<details id="factor-{escape(article["id"])}"><summary>{escape(title)}</summary>'
                f'<p>{escape(hypothesis)}</p>{figure}{"".join(results)}</details>'
            )
        group = escape(section.h2.get_text(" ", strip=True))
        groups.append(f'<details><summary>{group} · {len(cards)}개</summary>{"".join(cards)}</details>')
        count += len(cards)
    if count == 0:
        raise ValueError("Missing archived EDA evidence")
    return count, "".join(groups)


def render_data(directory):
    directory = Path(directory)
    profile = _json(directory, "stage0_profile.json")
    integrity = _json(directory, "stage1_integrity.json")["checks"]
    manifest = _json(directory, "stage2_manifest.json")
    att = _json(directory, "stage2_content_att.json")
    proxy = _json(directory, "stage1_candidate_study.json")["eda"]["goal"]["planning_proxy"]
    plan = _json(directory, "stage1_tv_plan_ablation.json")
    scores = {(r["target"], r["variant"]): r["nmae"] for r in plan["scores"]
              if r["period"] == "final" and r["channel"] == "TV"}

    raw = profile["tables"]
    source_inventory = _table(
        ("원천 묶음", "테이블과 행 수", "식별 단위와 쓰임"),
        [(label, " · ".join(f"{key} {raw[key]['rows']:,}" for key in keys), role) for label, keys, role in [
            ("편성과 방송 실적", ["broadcasts", "broadcast_products", "broadcast_results"],
             "BD_PRGM_ID로 기획·대표 상품·방송 전수 실적을 연결"),
            ("상품과 방송 계약", ["products", "broadcast_contracts"],
             "GOODS_CODE의 중분류·기준가·공급사를 연결. 계약은 편성 조건의 원천"),
            ("온라인 유입", ["online_daily_traffic"],
             "DATE × CHANNEL × MGROUP의 일별 방문 세션과 등록 행사. 온라인 패널의 모집단"),
            ("등록 행사", ["promotions", "promotion_types", "promotion_channels", "promotion_targets", "promotion_benefits"],
             "PROMO_CODE의 기간·채널·적용 대상·쿠폰/적립 유형·요율·상한"),
            ("등록 사은품", ["promotion_gifts", "gifts"], "행사별 지정 사은품과 품목별 제안가"),
            ("주문과 결제 표본", ["orders", "order_payments", "order_promotions", "order_gifts", "customers"],
             "4개 채널 주문 표본의 주문 상태·수량·공헌이익·결제·실제 혜택과 고객"),
            ("정산", ["supplier_settlements_by_product", "supplier_settlement_totals"],
             "월별 상품·공급사 정산 총액 대조. 방송별 예측에는 해당 방송의 실적 집계 사용"),
        ]],
    )
    frame = pl.read_parquet(directory / "stage2_broadcast_panel.parquet", columns=[
        "EXPT_RUN_MTIME", "return_observed", "registered_benefit", "CARD_RQT_DC_AMT",
        "NORS_FEE_AMT", "GOODS_CODE"])
    long = frame.filter(pl.col("EXPT_RUN_MTIME").is_in([40, 60]))
    mature = long.filter(pl.col("return_observed"))
    unregistered = mature.filter(pl.col("registered_benefit") == "none")
    strict = unregistered.filter(pl.col("CARD_RQT_DC_AMT") == 0)
    card = unregistered.filter(pl.col("CARD_RQT_DC_AMT") > 0).height
    installment = strict.filter(pl.col("NORS_FEE_AMT") > 0).height
    window = manifest["refund_window"]
    reference = att["tv_reference"]["promo"]
    channels = {r["channel"]: r for r in att["estimates"] if r["contrast"] == "promo"}
    online = sum(channels[ch]["eligible_control"] + channels[ch]["eligible_treated"] for ch in ("EC", "ETV"))
    short = frame.filter(pl.col("EXPT_RUN_MTIME") == 5).height
    exc = next(r for r in integrity if r["check"] == "ETV 참조 방송 종료 전 주문")
    if any(item["stage1"] != item["stage2"] for item in manifest["totals"].values()):
        raise ValueError("The order or broadcast totals differ across preprocessing stages")
    if strict.height != reference["eligible_control"] or mature.height != strict.height + reference["eligible_treated"]:
        raise ValueError("TV control counts disagree with the saved treatment analysis")
    segment = _table(("채널", "관측 단위", "성숙 모집단", "대조 후보", "혜택 후보"), [
        (ch, "방송 1회" if ch in ("LIVE", "ONETV") else "날짜 × 상품 중분류 1셀",
         f'{r["eligible_control"] + r["eligible_treated"]:,}', f'{r["eligible_control"]:,}',
         f'{r["eligible_treated"]:,}') for ch in ("LIVE", "ONETV", "EC", "ETV") for r in [channels[ch]]
    ])
    n_studies, studies = _studies(directory)
    source = f"""
<section id="source"><h2>원천 데이터에서 분석 단위까지</h2>
<p>이 분석은 롯데홈쇼핑 챌린지의 합성 데이터로 TV와 온라인 판매 콘텐츠를 다룬다. TV는 회차별 전수 실적을 제공한다. 온라인은 채널·날짜·상품 중분류까지만 방문과 행사 노출을 함께 확인할 수 있어, 같은 단위로 주문 표본을 합산했다. TV의 ONETV와 온라인의 ETV는 별도 채널이다.</p>
<p>원천 {len(raw)}개 테이블의 파일·해시·행 수·키를 목록으로 남겼다. 주문 표본 기간은 {profile["sample_order_period"][0][:10]}부터 {profile["sample_order_period"][1][:10]}까지다. 시각은 한국 표준시, 화폐는 원이다.</p>
{source_inventory}
<h3>행을 늘리거나 잃기 쉬운 세 가지 결합</h3>
<ol><li><strong>TV 방송.</strong> 편성과 편성 상품을 방송 ID로 1대1 결합하고 대표 SKU로 상품 속성을 붙였다. 편성의 <code>ELIGIBLE_PROMO_CODE</code>로 등록 조건을, 방송 ID로 전수 실적을 왼쪽 결합했다. 상품·채널별 시간순으로 직전 편성 간격과 직전 등록 행사를 만든 뒤 실적이 있는 방송을 추렸다. 실적 없는 과거 참조 편성은 일정 이력으로만 사용했다.</li>
<li><strong>표본 주문.</strong> 주문에 고객을 <code>CUST_NO</code>로, 결제를 <code>ORD_NO</code>로 연결했다. 실제 행사 사용과 사은품 지급은 주문번호·상품순번·상품상세순번·배송순번 네 키로 각각 먼저 집계했다. 이를 한 주문 행에 붙여 복수 혜택이 수량·이익을 중복시키지 않게 했다. 지급·사용 기록이 없는 행의 건수는 0, 목록은 빈 목록이다.</li>
<li><strong>온라인.</strong> 방문 원장의 날짜·채널·중분류를 기준으로 적격 행사와 사은품 제안가를 연결했다. 주문 상품 코드를 중분류로 바꾸고, 모든 표본 주문의 등록 행사 코드가 방문 셀과 일치하는지 검사했다. 날짜·채널·중분류별 주문 집계를 방문 원장에 왼쪽 결합했다. 주문 표본이 없는 셀도 유지하고 표본 실적 합계에만 0을 넣었다. 세션과 등록 정보를 추정해 채우지 않았다.</li></ol>
<p>{len(integrity)}개 무결성 검사에서 {sum(r["status"] == "통과" for r in integrity)}개가 통과했고, ETV 주문 {exc["exceptions"]}건은 참조 방송이 끝나기 전에 발생한 것으로 확인됐다. ETV의 방송 참조 ID는 유입 연결 정보이므로 해당 주문은 ETV 실적으로 집계했다. 결합 전후에 TV 전수와 주문 표본의 행 수·수량·금액 총계도 각각 일치했다.</p>
<p class="source"><a href="홈쇼핑_원천데이터_탐색기.html">원천 컬럼 사전</a> · <a href="stage0_profile.json">원천별 행 수와 기간</a> · <a href="stage1_integrity.json">무결성 검사 내역</a> · <a href="../../../src/homeshop_panel.py">TV·주문 결합 코드</a> · <a href="../../../tools/homeshop_content_online.py">온라인 결합 코드</a></p></section>"""

    panel = f"""
<section id="panel"><h2>분석 표본, 비교 대상과 목표값</h2>
<h3>실적이 확정될 시간을 확보한 표본</h3>
<p><strong>TV</strong>　편성 {raw["broadcasts"]["rows"]:,}회에서 실적 없는 참조 편성 {raw["broadcasts"]["rows"] - frame.height:,}회를 제외했다. 실적이 있는 {frame.height:,}회에서 5분 재방송 {short:,}회를 제외하면 40·60분 방송 {long.height:,}회가 남는다. 그중 환불 관측 기간을 충족한 방송은 <strong>{mature.height:,}회</strong>다.</p>
<p><strong>온라인</strong>　EC·ETV 2개 채널 × 상품 중분류 7개 × 1,096일로 구성된 {raw["online_daily_traffic"]["rows"]:,}셀 중 <strong>{online:,}셀</strong>이 환불 관측 기간을 충족했다. <code>SESSION_CNT</code>는 그 셀의 방문 세션 수다. 온라인 실적은 약 10% 주문 표본의 수량과 이익으로 평가하며 전수 환산을 적용하지 않는다.</p>
<p>2025년까지의 표본 반품 주문 {window["calibration_sample_returns"]:,}건에서 주문부터 금전 환불까지 걸린 시간의 95백분위가 {window["historical_p95_days"]:.2f}일이었다. 이를 올림한 {window["window_days"]}일을 방송 종료 또는 온라인 일 마감 후 확보했다. 최종 환불 기록은 {window["cutoff"]}이며 양쪽 모두 {att["observations"]["TV"][1]}까지 성숙했다. 이 기준은 물류 반품 완료 여부와 구별한다.</p>
<h3>어떤 행을 무혜택 대조 후보로 두었나</h3>{segment}
<p><strong>TV 운영상 프로모션 O/X.</strong> 등록 행사가 없고 전수 청구할인액 <code>CARD_RQT_DC_AMT</code>이 0원인 {strict.height:,}회({strict["GOODS_CODE"].n_unique():,} SKU)가 대조 후보다. 이 중 무이자 수수료 <code>NORS_FEE_AMT</code>만 발생한 {installment:,}회도 포함한다. 미등록이면서 카드할인이 발생한 {card:,}회는 혜택군에 포함한다. 총 {unregistered.height:,}회인 등록 행사 없음은 별도의 쿠폰·적립·사은품 대조에서 사용하며, 이 경우 양쪽 모두 카드할인이 발생할 수 있다.</p>
<p><strong>공통 조건.</strong> TV는 같은 SKU·중분류, 채널, 시작 시각대(시), 예정 길이, 생방송 여부, 분기에 양쪽이 관측되어야 비교한다. 전체 기간 운영상 O/X 분석에서 이 조건을 충족한 TV 통합 표본은 {reference["blocks"]:,}개 블록의 대조 {reference["n_control"]:,}회와 혜택 {reference["n_treated"]:,}회다. 온라인은 같은 채널·중분류·요일·분기의 등록 행사 셀과 미등록 셀을 비교한다. 세션 자료와 결제 표본으로 온라인 전체 고객에 대한 카드 제공 여부를 확정하기 어려워, 온라인 O/X는 등록 행사 기준으로 정의했다.</p>
<h3>두 단계가 읽는 실적의 단위</h3>
{_table(("단위", "1단계 수량 Y", "2단계 실측 비교", "공헌이익 Y"), [
        ("TV 방송 1회", "ORD_CQTY · 취소/반품 전 총주문수량",
         "순수량은 (NET_SALE_AMT + DRT_SPAMT_COUPON_AMT) ÷ BASE_PRICE. TV 고정 단가·단일 상품 회차의 금액 항등식, 정수 여부와 수량 범위를 검증. 총주문수량도 별도 비교",
         "CONTB_PRFT_AMT · 방송 전수, 음수 유지"),
        ("온라인 채널·날짜·중분류 1셀", "sample_net_units · 주문 상태 OK의 ORD_CQTY 합",
         "같은 정의의 표본 순수량. 등록군과 미등록군의 셀당 실적을 비교",
         "sample_profit_krw · 모든 상태의 표본 주문 CONTB_PRFT_AMT 합, 음수 유지")])}
<p>TV 순주문건수(<code>ORDER_COUNT − CANCELLED_COUNT − RETURNED_COUNT</code>)와 순수량을 별도로 관리한다. 1건에 여러 개를 주문할 수 있어서 건수와 수량의 단위가 다르다.</p>
<p>EDA에서 TV 취소율의 분모는 총주문 건수, 반품률의 분모는 취소를 뺀 주문 건수다. 분모가 0인 회차는 비율을 결측으로 유지했다. TV 노출당 주문은 시청 노출이 양수인 회차의 전수 주문 건수 합을 시청 노출 합으로 나눴다. 온라인에서는 방문 세션이 전수이고 주문이 표본이므로 같은 방식으로 온라인 전수 구매전환율을 계산할 수 없다.</p>
<p class="source"><a href="stage2_manifest.json">패널 집계·환불 관측 검증</a> · <a href="stage2_content_att.json">전 기간 채널별 후보 및 공통 조건 표본</a> · <a href="../../../tools/homeshop_content_tv.py">TV 순수량 산식과 검증</a></p></section>"""

    eda = f"""
<section id="eda"><h2>EDA에서 기획 입력과 파생변수를 결정한 근거</h2>
<p>예측에 쓸 <strong>X</strong>는 기획 시 이미 아는 콘텐츠 속성과 과거 실적이다. 조작할 <strong>T</strong>는 현재 제시할 등록 혜택과 조건이다. 두 시나리오는 같은 상품·편성·기획 시점을 공유하고, 현재 혜택과 그 혜택을 조건으로 계산한 파생값을 함께 바꾼다. 실제로 혜택을 사용한 사람 수와 해당 회차의 매출은 방송 후 관측값이다.</p>
{_table(("입력군", "실제로 구성한 값", "검토 결과와 사용 범위"), [
        ("TV 편성·상품", "채널·중분류·시작 시·요일·예정 길이·생방송 여부·기준가·월의 계절성",
         "방송 단위 수요의 비교 기준. 방송 ID와 SKU는 이력 연결·정확 매칭·오차 집계에 사용"),
        ("TV 과거 수요와 수익성", "historical_slot_units, sku_units_relative_to_slot, 두 값의 곱 historical_unit_estimate, historical_margin",
         "혜택·채널·길이에서 시간과 중분류로 세분하며 상위 평균 8회분으로 보정. SKU 상대 실적은 적은 관측을 중립값 1로 보정. 공헌이익률은 과거 이익 합 ÷ 총주문금액 합"),
        ("온라인 과거 수요", "직전 7일 방문 평균, 같은 요일 4주 방문 평균, 7일/28일 방문 변화, 환불이 성숙한 수량·이익과 최근 행사 이력",
         "채널·중분류별로 산출. 과거 유입과 성숙 수요는 사전 입력. 당일 확정 방문 세션은 기획안 입력에서 제외"),
        ("등록 혜택과 카드", "쿠폰(즉시할인)·구매적립의 요율과 상한액, 사은품 지정 여부·제안가, 정산 원장의 실현 카드할인액",
         "5%는 숫자 5로 기록. 한 단위 유효혜택률은 min(등록요율, 100 × 상한액 ÷ 기준가). TV 모델의 사은품 입력은 등록 유형이며 온라인은 제안가를 붙일 수 있음. 실현 카드할인액은 운영상 O/X 분류에 쓴다. 제시 카드 요율은 별도 기획 데이터가 필요한 후보"),
        ("소비 심리", "액면 혜택률 = (즉시 절감액 + 적립액 + 사은품 제안가) ÷ 기준가 × 100, 잔여 비율은 100 − 액면 혜택률",
         "기획안에서 병행 가능한 혜택에만 합산. 개발 표본 39,204회 중 단일 등록 혜택 환산률 50% 이상은 0회. 반값 문구·인지·문턱에서의 판매 증가량은 관측 범위 밖"),
    ])}
<h3>판매예상수량과 시청 노출의 구분</h3>
<p>TV 성숙 방송 {proxy["n"]:,}회 중 {proxy["rounded_conversion_matches"]:,}회에서 <code>100 × SALE_EXPT_CQTY ÷ VIEWER_CNT</code>를 원천 전환율의 자릿수로 반올림하면 <code>EXPT_CONV_RATE</code>와 일치했다. 같은 방송의 예상전환율로 실제 시청자 수를 역산하면 결과 정보가 섞인다. 예상 노출 후보는 과거 슬롯 이력으로 별도 구성했다.</p>
<p>최종 TV 식에 <code>SALE_EXPT_CQTY</code>만 추가했을 때 최종 평가의 중분류 균등 정규화 절대오차가 총주문수량 {scores["units","current"]:.2f}% → {scores["units","planned_units"]:.2f}%, 공헌이익 {scores["profit","current"]:.2f}% → {scores["profit","planned_units"]:.2f}%로 낮아졌다. 판매예상수량은 혜택을 정하기 전에 확정한 값으로 간주하며, 기획안 수정 시각과 최초 버전은 원천에서 확인할 수 없다. 온라인 최종식에는 별도의 예상 노출 변수를 추가하지 않았다. <code>PSAL_GOAL_AMT</code>는 과거 기획안의 매출목표를 불러올 때 사용한다.</p>
<h3>미래 실적을 과거 이력에 섞지 않는 기준</h3>
<p>TV 이력을 계산하는 기준 시각은 해당 방송의 월초와 평가 시작일 중 이른 시각이다. 편성·등록 이력은 그때까지 종료된 방송, 판매·이익 이력은 거기서 21일 전까지 종료된 방송만 사용한다. 온라인은 등록 행사의 시작일에 이력 입력을 고정하고 미등록 셀은 그 날짜에 고정한다. 세션은 전날까지, 성숙 수량·이익은 기준일보다 22일 이상 앞선 일자까지만 사용한다.</p>
<h3>가설별 그래프와 원수치 {n_studies}개</h3>
<p>각 인자를 열면 발굴 당시의 가설, 구간별 관측 수·단위가 표시된 그래프와 수치표, 만든 피처, 당시 판단을 볼 수 있다. 예를 들어 TV의 편성 이력 기준수량이 20개 미만인 6,424회에서 실제 평균은 15.76개, 70개 이상인 8,691회에서는 88.13개였다. 온라인은 같은 채널·중분류 안에서 과거 7일 방문을 세 구간으로 나눴을 때 평균 표본 순수량이 5.47개, 5.85개, 6.47개였다. 이 구간 차이는 관측된 연관성이며, 각 피처의 최종 채택과 예측력은 다음 절의 시계열 비교에서 확인한다.</p>
{studies}
<p class="source"><a href="홈쇼핑_1단계_인자별_EDA.html">인자별 EDA 원본</a> · <a href="stage1_candidate_study.json">전환율·시청자 대리변수 감사</a> · <a href="stage1_tv_plan_ablation.json">TV 기획 변수 추가 검증</a> · <a href="../../../tools/homeshop_content_online_features.py">온라인 이력 기준일</a></p></section>"""
    return source + panel + eda
