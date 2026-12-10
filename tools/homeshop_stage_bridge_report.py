"""Report model selection, feature tests, multi-offer validation and real planning examples."""

from argparse import ArgumentParser
from datetime import datetime
from html import escape
import json
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

from build_homeshop_stage1_eda import table
from homeshop_content_tv import with_net_units
from homeshop_pipeline_effect_chapter import render_interaction_limits
from homeshop_planning_cards import planning_cards_html
from homeshop_tree_report import STYLE


DATA = Path(__file__).resolve().parents[1] / "data/processed/homeshop"
NAME = "홈쇼핑_1단계예측과_2단계증분_연결.html"
FLOW = "홈쇼핑_1단계_모델선택과_피처개선.html"
REPLAY = "홈쇼핑_2단계_콘텐츠별_증분과_과거복원.html"


def fmt(value, decimals=0, signed=False):
    return format(value, f"{'+' if signed else ''},.{decimals}f")


def model_flowchart():
    return """<section id="model-flowchart"><h2>모델링 순서도</h2>
<p>TV는 40·60분 방송, 인터넷은 EC·ETV의 채널×상품 중분류×판매일이 한 건이다. 두 목표는 수량과 공헌이익이다.</p>
<ol class="flow-start">
<li><a href="#models">모델 선택</a><p>학습 평균 기준선·기존식·트리 7종을 비교해 채널과 목표에 맞는 식을 고른다.</p></li>
<li><a href="#plan-feature-test">파생피처 검증</a><p>이력·예상 노출과 기획 피처를 비교한다. TV에 판매예상수량을 채택하고, 인터넷은 기존 입력을 사용한다.</p></li>
<li><a href="#level">모델별 오차</a><p>후속 기간 수량·이익 오차를 품목 규모로 정규화하고, 기준선 대비 감소율을 구한다.</p></li>
<li><a href="#multi-offer">프로모션 증분 검증</a><p>같은 기획의 혜택 ON−OFF 예측을 매칭된 적용군−미등록군의 실측 차이와 비교한다.</p></li>
<li><a href="#planning-cards">실제 기획안 선별</a><p>집행 조건의 예측과 실적이 가장 가까운 건을 고르고, 대조군과 증분 오차도 함께 기록한다.</p></li>
</ol>
<p>이전 순서도의 <b>G</b>는 전체 기간에 비슷한 조건으로 집행한 두 집단의 평균 실적 차이다(TV 사업효과표는 정산 후 순수량).
<b>H</b>는 후속 평가 기간에 매칭한 두 집단의 실측 차이다(TV 예측 검증은 총주문수량). 4번에서 모델의 예측 증분과 대조하는 값은 H다.
<a href="#effects">전체 기간 평균 증분</a></p></section>"""


def relationship_html():
    return """<div class="branches">
<div><h3>예측 경로 · 같은 콘텐츠의 두 기획안</h3>
<p>상품·편성·기획 시점의 이력 <b>X</b>를 고정한다. 실제 등록한 5% 쿠폰안과 미등록 기본안을 각각 1단계 모델에 넣는다.</p>
<p class="formula">예측 차이 = 예측(X, 5% 쿠폰) − 예측(X, 미등록)</p></div>
<div><h3>실측 경로 · 실제로 집행된 두 집단</h3>
<p>같은 상품·편성 조건에서 쿠폰을 등록한 회차와 미등록 회차를 찾는다. 두 집단이 있는 매칭 조합마다 실제 평균을 구한다.</p>
<p class="formula">관측 차이 = 쿠폰군 실측 평균 − 미등록군 실측 평균</p></div></div>
<p class="meeting"><strong>두 경로가 만나는 지점은 과거 복원 평가다.</strong> 매칭 조합 안에서 쿠폰 적용 콘텐츠들의 예측 차이를 평균하고, 그 값과 관측 차이 사이의 절대오차를 구한다.
채널 전체 오차는 각 조합의 실제 쿠폰 적용 건수로 가중한다. 같은 방송을 쿠폰 없이도 집행했을 때의 잠재 실적은 관측할 수 없다.</p>"""


def level_table(adopted):
    by_key = {(r["channel"], r["target"]): r for r in adopted["scores"]}
    rows = []
    for channel in ("TV","LIVE","ONETV","EC","ETV"):
        u, p = (by_key[channel, t] for t in ("units","profit"))
        rows.append(["TV 통합" if channel == "TV" else channel, fmt(u["n"]),
                     f'{u["pooled_nmae"]:.2f}% → {u["nmae"]:.2f}%',
                     f'{p["pooled_nmae"]:.2f}% → {p["nmae"]:.2f}%',
                     f'{u["relative_reduction_pct"]:.1f}% / {p["relative_reduction_pct"]:.1f}%'])
    return table(["콘텐츠", "평가 방송·판매일", "수량 NMAE · 전체평균 → 채택식",
                  "공헌이익 NMAE · 전체평균 → 채택식", "수량 / 이익 상대 오차 감소"], rows, "전체 방송과 판매일의 실적 예측")


def multi_offer_html(replay):
    families = {"coupon": "즉시할인", "points": "구매적립", "gift": "구매 사은품"}
    results = replay["channels"]
    rates, groups = [], {}
    for r in results:
        code = r["contrast"]
        family = code.rstrip("0123456789")
        label = families[family] if family == "gift" else f"{families[family]} {code[len(family):]}%"
        summary = groups.setdefault((r["channel"], families[family]), [])
        cells = r["all_cells"]
        summary.extend(cells)
        metric_cols = []
        if cells:
            for target, places in (("units", 2), ("profit", 0)):
                m = r["metrics"][target]
                metric_cols.extend([f'{fmt(m["scenario_delta"],places,True)} / {fmt(m["actual_delta"],places,True)}',
                                    fmt(m["scenario_abs_error_mean"],places),
                                    f'{m["zero_nmae_pct"]:.1f}% → {m["scenario_nmae_pct"]:.1f}%'])
        else:
            metric_cols = ["—"] * 6
        rates.append([r["channel"], label, f'{r["matched_treated"]:,} / {r["eligible_treated"]:,}',
                      r["matched_control"], len(cells), *metric_cols])

    rows = []
    for (channel, label), cells in groups.items():
        weight = sum(c["n_treated"] for c in cells)
        values = []
        if weight:
            for target, digits in (("units", 2), ("profit", 0)):
                def mean(field):
                    return sum(c["n_treated"] * c[target][field] for c in cells) / weight
                values.extend([f'{fmt(mean("scenario_delta"),digits,True)} / {fmt(mean("actual_delta"),digits,True)}',
                               fmt(mean("scenario_abs_error"), digits)])
        else:
            values = ["—"] * 4
        rows.append([channel, label, len(cells), weight, *values])
    by_type = table(["콘텐츠", "혜택", "매칭 조합", "적용 건수", "수량 증분 예측 / 실측(개)", "수량 MAE(개)",
                     "이익 증분 예측 / 실측(원)", "이익 MAE(원)"], rows, "유형별 후속 기간 증분과 오차")
    by_rate = table(["콘텐츠", "실행 조건", "매칭 / 전체 적용 건수", "매칭 대조 건수", "매칭 조합",
                     "수량 증분 예측 / 실측(개)", "수량 MAE", "수량 NMAE · 증분 0 → 모델",
                     "이익 증분 예측 / 실측(원)", "이익 MAE", "이익 NMAE · 증분 0 → 모델"],
                    rates, "각 채널·혜택 조건의 전체 실험 결과와 비교 가능 표본")
    overall = []
    for label in families.values():
        cells = [cell for (_, name), bucket in groups.items() if name == label for cell in bucket]
        weight = sum(c["n_treated"] for c in cells)
        entry = [label, len(cells), weight]
        for target in ("units", "profit"):
            zero = sum(c["n_treated"] * abs(c[target]["actual_delta"]) / c[target]["scale"] for c in cells)
            fitted = sum(c["n_treated"] * c[target]["scenario_abs_error"] / c[target]["scale"] for c in cells)
            if weight and zero:
                entry.extend([f"{zero / weight:.2%} → {fitted / weight:.2%}", f"{(1 - fitted / zero):+.2%}"])
            else:
                entry.extend(["—", "—"])
        overall.append(entry)
    pooled = table(["혜택", "요율별 매칭 조합", "고유 적용 건수", "수량 NMAE · 증분 0 → 모델", "수량 개선율",
                    "이익 NMAE · 증분 0 → 모델", "이익 개선율"], overall, "혜택 유형별 증분 0 기준선 대비 정규화 오차 개선")
    scored = sum(bool(r["cells"]) for r in results)
    n_cells = sum(r["cells"] for r in results)
    n_applied = sum(r["matched_treated"] for r in results)
    controls = {(r["channel"], row["DATE"], row["MGROUP"], row.get("BD_PRGM_ID"))
                for r in results for cell in r["all_cells"] for row in cell["control_rows"]}
    return f"""<section id="multi-offer"><h2>4. 프로모션 ON/OFF의 예측 증분과 실측 차이</h2>
<p>2026년 8월 1일~10월 20일에 집행된 즉시할인 5·7·10·12·15%, 구매적립 3·5·7%, 구매 사은품 제공을 검증했다.
채널×설정 {len(results)}개 중 <strong>{scored}개</strong>에 후속 대조군이 있었다. 서로 다른 적용 {n_applied:,}건과 대조 {len(controls):,}건에서
요율별 매칭 조합 {n_cells:,}개를 구성했다. TV는 총주문수량, 온라인은 표본 순수량을 비교한다.</p>
<div class="branches"><div><h3>같은 콘텐츠의 예측 증분</h3><p>적용 콘텐츠의 상품·편성·이력과 TV 판매예상수량을 고정한다.
실제 등록한 혜택 조건의 예측에서 등록 혜택을 제거한 안의 예측을 뺀다.</p></div><div><h3>매칭 집단의 실측 차이</h3><p>TV는 같은 SKU·채널·시작 시각대·예정 길이·생재방·분기,
온라인은 같은 채널·중분류·요일·분기 안에서 적용군의 실제 실적 평균에서 미등록군의 평균을 뺀다. 두 군 모두 실현 카드할인을 허용한다.</p></div></div>
{pooled}<p>채널을 합칠 때는 조합별 수량과 이익의 절대오차를 각각 학습기간 실적 규모로 나눈 뒤 적용 건수로 가중한다. 개선율이 음수이면 모델이 증분 0 기준선보다 오차가 크다.</p>
<h3>콘텐츠별 예측 증분과 실측 차이</h3>{by_type}
<p>유형별 표는 요율별 매칭 조합을 적용 건수로 가중한다. 한 대조 건이 여러 요율 비교에 쓰일 수 있다. MAE는 조합별 ‘예측 증분 − 실측 차이’의 절댓값을 같은 방식으로 가중한 값이다.</p>
<details id="offer-rates"><summary>9개 설정의 요율별 수치·매칭 건수·증분 0 기준선 오차</summary>{by_rate}
<p>정규화 분모는 각 조합의 학습기간 실적 규모다. TV는 이력이 충분한 SKU를 우선하고, 온라인은 채널·중분류를 쓴다. 대조군이 없는 설정은 대시로 표시했다.</p></details>
<p>사은품은 실제 등록된 구성을 미등록과 비교했다. TV는 등록 유형을, 온라인은 유형과 표시가를 입력한다.
카드 제시 요율은 현행 모델의 조작 입력에 없다. <a href="홈쇼핑_1단계_전환율_EDA.html#dose-validation">기존 카드 요율 EDA</a>에서 실적용률을 기획 요율로 인정했을 때
7%·10%가 모두 관측된 TV 조합은 4개였고, 방송마다 할인 주문이 2건 이상인 조건에서는 0개였다. TV에서 실제 카드할인만 발생한 방송의 <a href="#effects">관측 평균 차이</a>도 별도로 볼 수 있다.
실제 기획의 미집행안 실적은 관측할 수 없어 매칭 차이를 비교 기준으로 사용한다. 같은 조건 안에서도 MD의 수요 판단이나 재고가 다르면 그 영향이 남을 수 있다.</p>
<p><a href="stage2_multi_offer_replay.json">후속 매칭 전 조합의 예측·실측 원자료</a></p></section>"""


def matched_effect_table(att, main=True):
    names = {"promo": "프로모션 O/X", "registered": "등록 행사 / 미등록", "card_only": "카드할인 단독 / 무혜택",
             "gift": "구매 사은품 / 미등록", **{f"coupon{p}": f"즉시할인 쿠폰 {p}% / 미등록" for p in (5, 7, 10, 12, 15)},
             **{f"points{p}": f"구매적립 {p}% / 미등록" for p in (3, 5, 7)}}
    rows = []
    for r in att["estimates"]:
        if (r["contrast"] in ("promo", "coupon5")) != main:
            continue
        qty, profit = (r["outcomes"][k] for k in ("net_units", "profit"))
        rows.append([r["channel"], names[r["contrast"]],
                     f'{r["n_treated"]:,} / {r["n_control"]:,}', fmt(qty["att"], 2, True),
                     fmt(profit["att"], signed=True), f'{profit["lift_pct"]:+.1f}%'])
    return table(["콘텐츠", "비교", "매칭 적용 / 대조 행", "순수량 증분(개)", "공헌이익 증분(원)",
                  "대조군 실적 대비 이익 변화"], rows, "전체 관측 기간의 콘텐츠별 매칭 증분")


def transfer_score_table(history, contrast):
    rows = []
    for channel in history["summaries"]:
        if channel["contrast"] != contrast:
            continue
        row = [channel["channel"], channel["scored_blocks"]]
        for target in ("net_units", "profit"):
            values = channel["outcomes"][target]
            if not channel["scored_blocks"]:
                row.extend(["평가 불가", "—"])
                continue
            row.extend([f'{values["zero_nmae_pct"]:.2f}% → {values["nmae_pct"]:.2f}%', fmt(values["mae"], 2 if target == "net_units" else 0)])
        rows.append(row)
    return table(["콘텐츠", "평가 조합", "순수량 NMAE · 0 → 과거 효과", "순수량 MAE(개)",
                  "이익 NMAE · 0 → 과거 효과", "이익 MAE(원)"], rows, "후속 매칭 자료에서 과거 효과 재현 · " + contrast)


def scenario_comparison(replay, previous):
    rows = []
    prior = {r["channel"]: r for r in previous["channels"]}
    for ch in replay["channels"]:
        old = prior[ch["channel"]]
        if ch["cells"] != old["cells"] or ch["matched_treated"] != old["matched_treated"]:
            raise ValueError("Cannot compare models across different matched samples")
        if not ch["cells"]:
            rows.append([ch["channel"], "0", "—", "—", "—", "—"])
            continue
        quantities = []
        for outcome, places in (("units", 2), ("profit", 0)):
            v = ch["metrics"][outcome]
            quantities.extend([f'{fmt(v["scenario_delta"],places,True)} / {fmt(v["actual_delta"],places,True)}',
                               f'{fmt(old["metrics"][outcome]["scenario_abs_error_mean"],places)} → {fmt(v["scenario_abs_error_mean"],places)}'])
        rows.append([ch["channel"], fmt(ch["cells"]), *quantities])
    return table(["채널", "매칭 조합", "수량 증분 · 예측 / 실측(개)", "수량 MAE · 변경 전 → 후(개)",
                  "이익 증분 · 예측 / 실측(원)", "이익 MAE · 변경 전 → 후(원)"], rows,
                 "같은 후속 매칭 표본에서 TV 판매예상수량 도입 전후 비교")


def effect_error_and_support(replay):
    support, errors, normalized = [], [], []
    for r in replay["channels"]:
        fraction = 100 * r["matched_treated"] / r["eligible_treated"] if r["eligible_treated"] else None
        support.append([r["channel"], fmt(r["all_rows"]), fmt(r["eligible_treated"]), fmt(r["eligible_control"]),
                        fmt(r["cells"]), f'{r["matched_treated"]:,} / {r["matched_control"]:,}',
                        f"{fraction:.2f}%" if fraction is not None else "—"])
        cells = r.get("all_cells", [])
        if not cells:
            errors.append([r["channel"], "평가 불가", "—", "평가 불가", "—"])
            normalized.append([r["channel"], "평가 불가", "평가 불가"])
            continue
        assert len(cells) == r["cells"] and sum(c["n_treated"] for c in cells) == r["matched_treated"]
        vals = [r["channel"]]
        normalized_row = [r["channel"]]
        for outcome, digits in (("units",2),("profit",0)):
            den = r["matched_treated"]
            zero = sum(c["n_treated"] * abs(c[outcome]["actual_delta"]) for c in cells) / den
            model = sum(c["n_treated"] * abs(c[outcome]["scenario_delta"] - c[outcome]["actual_delta"])
                        for c in cells) / den
            if not isclose(model, r["metrics"][outcome]["scenario_abs_error_mean"], abs_tol=1e-8):
                raise ValueError(f"Archived replay MAE mismatch for {r['channel']} {outcome}")
            change = 100 * (model-zero) / zero if zero else None
            vals.extend([f"{fmt(zero,digits)} → {fmt(model,digits)}",
                         f"{abs(change):.1f}% {'감소' if change < 0 else '증가'}" if change is not None else "—"])
            zero_scaled = sum(c["n_treated"] * abs(c[outcome]["actual_delta"]) / c[outcome]["scale"] for c in cells) / den
            model_scaled = sum(c["n_treated"] * c[outcome]["scenario_abs_error"] / c[outcome]["scale"] for c in cells) / den
            normalized_row.append(f"{zero_scaled:.2%} → {model_scaled:.2%}")
        errors.append(vals)
        normalized.append(normalized_row)
    return (table(["유형","전체 평가 행","5% 쿠폰 행","미등록 행","두 조건이 있는 조합",
                   "매칭 쿠폰 / 미등록 행","쿠폰 매칭률"], support, "5% 쿠폰 매칭의 표본 축소"),
            table(["유형","수량 MAE(개) · 0 예측 → 모델","수량 오차 변화","이익 MAE(원) · 0 예측 → 모델","이익 오차 변화"],
                  errors,"5% 쿠폰 증분 복원 오차"),
            table(["유형", "수량 NMAE · 0 → 두 기획안 차이", "공헌이익 NMAE · 0 → 두 기획안 차이"], normalized,
                  "두 기획안 예측의 증분 오차 · 학습 실적 규모로 정규화"))


def onetv_example(directory, replay):
    subset = next(r for r in replay["channels"] if r["channel"] == "ONETV")
    if subset["cells"] != 1:
        raise ValueError("Review the case interpretation when ONETV has a different number of matched strata")
    e = subset["closest_scenario"]
    if e["n_control"] != 1 or e["n_treated"] != 1 or e["stratum"] != subset["all_cells"][0]["stratum"]:
        raise ValueError("The ONETV example must be the sole matched broadcast pair")
    c, t = e["control_rows"][0], e["treated_rows"][0]
    ids = [c["BD_PRGM_ID"], t["BD_PRGM_ID"]]
    raw = with_net_units(pl.read_parquet(directory/"stage2_broadcast_panel.parquet")
                         .filter(pl.col("BD_PRGM_ID").is_in(ids)))
    by_id = {r["BD_PRGM_ID"]:r for r in raw.to_dicts()}
    ref, offer = [by_id[x] for x in ids]
    for row in (ref,offer):
        assert row["FEE_PSAL_AMT"] - row["CONTB_TOT_COST_AMT"] == row["CONTB_PRFT_AMT"]
    u,p = e["units"],e["profit"]
    for metric, key in ((u, "ORD_CQTY"), (p, "CONTB_PRFT_AMT")):
        assert offer[key] - ref[key] == metric["actual_delta"]
        assert isclose(metric["treated_predicted"] - metric["treated_predicted_without_offer"], metric["scenario_delta"])
    assert offer["net_units_derived"] - ref["net_units_derived"] == e["observed_net_units_delta"]
    case_table = table(["어느 회차·조건인가", "수량 예측(개)","수량 실제(개)", "공헌이익 예측(원)","공헌이익 실제(원)"], [
        [f'{t["DATE"]} · 방송 {ids[1]} · 실제 5% 쿠폰',fmt(u["treated_predicted"],2),fmt(offer["ORD_CQTY"]),
         fmt(p["treated_predicted"]),fmt(offer["CONTB_PRFT_AMT"])],
        [f'{t["DATE"]} · 같은 방송 {ids[1]} · 미등록 가정',fmt(u["treated_predicted_without_offer"],2),"미관측",
         fmt(p["treated_predicted_without_offer"]),"미관측"],
        [f'{c["DATE"]} · 방송 {ids[0]} · 실제 미등록',fmt(u["control_predicted"],2),fmt(ref["ORD_CQTY"]),
         fmt(p["control_predicted"]),fmt(ref["CONTB_PRFT_AMT"])]
        ],"기획안 두 번의 예측과 두 회차의 실적")
    accounting = []
    for key, name in (("SALE_EXPT_CQTY","편성 당시 판매예상수량(개)"), ("ORD_CQTY","총주문상품수량(개)"), ("net_units_derived","순상품수량(개)"), ("DRT_SPAMT_COUPON_AMT","즉시할인액(원)"),
                      ("NET_SALE_AMT","순주문액(원)"), ("FEE_PSAL_AMT","수수료매출(원)"),
                      ("CONTB_TOT_COST_AMT","당사 공헌비용(원)"), ("CONTB_PRFT_AMT","실현 공헌이익(원)")):
        accounting.append([name, fmt(offer[key]), fmt(ref[key]), fmt(offer[key]-ref[key],signed=True)])
    ledger = table(["실적 항목", "쿠폰 회차", "미등록 회차", "쿠폰 − 미등록"], accounting, "ONETV 두 회차 정산 대조")
    return f"""<p>생활 SKU <strong>{escape(t["GOODS_CODE"])}</strong>, 기준가 {fmt(t["BASE_PRICE"])}원, 같은 분기의 토요일 15시 ONETV 60분 비생방송이다.
두 회차의 기획 이력 기준일은 2026년 8월 1일이다. 쿠폰 회차와 같은 매칭 조건의 미등록 회차는 일주일 뒤에 실제로 편성됐다.</p>{case_table}
<div class="branches"><div><h3>같은 회차의 두 안에서 예상한 차이</h3><p class="formula">
{fmt(p["treated_predicted"])} − {fmt(p["treated_predicted_without_offer"])} = {fmt(p["scenario_delta"],signed=True)}원</p>
<p>쿠폰 회차 {ids[1]}의 판매예상수량 {fmt(offer["SALE_EXPT_CQTY"])}개를 두 안에 고정했다. 총주문수량 예상 차이는 {fmt(u["scenario_delta"],2,True)}개였다.</p></div>
<div><h3>실제로 집행된 두 회차의 차이</h3><p class="formula">
{fmt(offer["CONTB_PRFT_AMT"])} − {fmt(ref["CONTB_PRFT_AMT"])} = {fmt(p["actual_delta"],signed=True)}원</p>
<p>서로 다른 두 회차의 최종 정산 실적을 비교했다. 총주문수량은 {fmt(u["actual_delta"],0,True)}개, 순상품수량 차이는 {fmt(e["observed_net_units_delta"])}개였다.</p></div></div>
<p class="meeting">이익 증분의 모델 절대오차는 <strong>{fmt(p["scenario_abs_error"])}원</strong>이다. 증분을 0원으로 두면 오차는 {fmt(abs(p["actual_delta"]))}원이다.
실제 미등록 회차의 판매예상수량은 {fmt(ref["SALE_EXPT_CQTY"])}개였다. 두 회차를 매칭하는 조건에 판매예상수량의 일치는 포함되지 않아 실측 차이에는 기획 당시 수요 차이도 반영될 수 있다.</p>
<h3>주문수량이 늘었는데 왜 관측 이익은 줄었나?</h3>{ledger}
<p>정산을 마친 수량은 양쪽이 같았다. 두 방송의 순주문액 차이는 쿠폰 회차의 즉시할인액과 일치한다. 수수료매출은 {fmt(ref["FEE_PSAL_AMT"]-offer["FEE_PSAL_AMT"])}원 줄었고
당사 공헌비용도 {fmt(ref["CONTB_TOT_COST_AMT"]-offer["CONTB_TOT_COST_AMT"])}원 줄어, 공헌이익은 {fmt(ref["CONTB_PRFT_AMT"]-offer["CONTB_PRFT_AMT"])}원 낮았다.
이는 두 정산표에서 차이가 난 위치를 보여준다. 8월 15일에 쿠폰을 빼면 정확히 그 금액만큼 이익이 변했을지는 관측할 수 없다.</p>"""


def competitor_examples(replay):
    """Document sourced merchandising alternatives for the fixed ONETV demo."""
    case = next(ch for ch in replay["channels"] if ch["channel"] == "ONETV")["closest_scenario"]
    demo = case["treated_rows"][0]
    if demo["GOODS_CODE"] != "G0003740":
        return ""
    cutoff = demo["planning_asof"][:10]
    public = DATA.parents[1] / "external/public_202311_202610"
    selected = [
        (13959, 853, "변기클리너", "리필 16팩과 체험분 12개입. 체험분의 별도 가액은 미기재.",
         "청소용품·T커머스·토요일 15시대·60분·같은 분기"),
        (12048, 17259, "차량용 방향탈취제", "방송 구매 구성에 리필 5개 추가.",
         "생활용품·T커머스·60분·같은 분기. 용도와 시작 시간대가 다름"),
        (9871, 5273, "탈취제", "패밀리 구성에 차량용 2개·쇼핑백·방송 중 적립금 표기. 적립액은 미기재.",
         "생활용품·토요일 15시대·같은 분기. TV 본채널의 50분 편성"),
    ]
    def source_rows(filename, wanted):
        with (public / filename).open(encoding="utf-8-sig") as source:
            return {n: json.loads(line) for n, line in enumerate(source, 1) if n in wanted}

    reports = source_rows("recent_reported_sales.jsonl", {row[0] for row in selected})
    schedules = source_rows("schedule_recent.jsonl", {row[1] for row in selected})
    rows, sources = [], []
    for report_id, schedule_id, item, terms, similarity in selected:
        r, s = reports[report_id], schedules[schedule_id]
        start = datetime.fromisoformat(s["broadcast_start"])
        end = datetime.fromisoformat(s["broadcast_end"])
        if not (r["native_channel"] == s["native_channel"] and r["broadcast_start"] == s["broadcast_start"]
                and r["source_broadcast_end_hhmm"] == end.strftime("%H:%M")
                and item in r["item_name"] and r["date"] < cutoff):
            raise ValueError(f"Review competitor reference {report_id} against its schedule and the planning date")
        name = f'{s["native_channel"]} · {item}'
        timing = f'{start:%Y-%m-%d %H:%M}~{end:%H:%M} · {int((end-start).total_seconds()/60)}분'
        rows.append([name, timing, f'{s["listed_price_krw"]:,}원', terms, similarity])
        sources.append(f'<li>{escape(name)} · <a href="{escape(r["upstream_report_url"])}">상품 구성 기록</a> · '
                       f'<a href="{escape(s["source_url"])}">날짜·시각·표시가 편성 원본</a></li>')
    cases = table(["경쟁 채널·상품", "방송 구간", "표시가", "상품명에 고지한 조건", "롯데와 비교할 수 있는 조건"],
                  rows, "ONETV 청소용품 기획안과 유사한 타 홈쇼핑 편성")
    return f"""<h3 id="case-references">같은 청소용품 기획에서 타사는 무엇을 제안했나</h3>
<p>롯데의 대표상품은 ‘청소용품 3740’이다. 쿠폰 회차와 미등록 회차가 공유하는 기획 이력 기준일({escape(cutoff)})보다
앞서 편성된 사례를 두 기획안의 공통 참고자료로 골랐다. TV 시작 시는 시간 단위로 비교하므로 15:00과 15:45가 같은 15시대에 속한다.
두 롯데 방송이 모두 토요일인 점도 참고했다. TV의 필수 매칭 키에 요일은 포함되지 않는다.</p>{cases}
<p>첫 사례는 내부 상품명이 가리키는 청소 용도와 판매 형식이 가장 가깝다. 롯데의 세부 구성, 타사의 생재방 여부·5% 쿠폰 사용·공헌이익은
이 기록에서 확인되지 않는다. 표는 당시 편성일을 기준으로 사후에 구성했다. 기획 시점에 각 자료가 공개되어 있었는지는 미확인이다.
증분과 오차는 위의 롯데 두 회차만으로 계산했다.</p><ul>{''.join(sources)}</ul>"""


def plan_feature_results(tv, online):
    variants = {
        "current": "기존 채택식", "planned_units": "예상수량", "expected_viewers": "예상 노출", "both": "두 피처",
    }
    targets = {"units": "수량", "profit": "공헌이익"}
    scores = {(r["channel"], r["target"], r["variant"]): r
              for archive in (tv, online) for r in archive["scores"] if r["period"] == "final"}
    rows = []
    for ch in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        for target, name in targets.items():
            cells = [scores[ch, target, variant] for variant in variants]
            rows.append([ch, name, fmt(cells[0]["n"]), *[f'{c["nmae"]:.2f}%' for c in cells]])
    final_table = table(["콘텐츠", "목표", "평가 행", "기존 채택식", "+ 예상수량", "+ 예상 노출", "+ 둘 다"],
                        rows, "채택식에 기획 피처만 추가한 후속 기간 NMAE")
    decisions = [*tv["decisions"], *online["decisions"]]
    category_scores = {(r["channel"], r["target"], r["variant"], r["category"]): r
                       for archive in (tv, online) for r in archive["categories"] if r["period"] == "final"}
    verdicts = []
    category_rows = []
    for d in decisions:
        ch, target, v = d["channel"], d["target"], d["variant"]
        ci = d["ci_vs_current_pp"]
        comparison = f'{ci[0]:+.2f} ~ {ci[1]:+.2f}' if v != "current" else "동일식"
        raw = [scores[ch, target, k]["mae"] for k in ("current", v)]
        precision, unit = (2, "개") if target == "units" else (0, "원")
        if v != "current":
            groups = sorted(g for c, t, variant, g in category_scores if (c, t, variant) == (ch, target, v))
            for group in groups:
                base = category_scores[ch, target, "current", group]
                candidate = category_scores[ch, target, v, group]
                category_rows.append([ch, targets[target], group, fmt(candidate["n"]), variants[v],
                                      f'{base["nmae"]:.2f}% → {candidate["nmae"]:.2f}%',
                                      f'{candidate["nmae"] - base["nmae"]:+.2f}'])
        verdicts.append([ch, targets[target], variants[v],
                         f'{d["dev_current_nmae"]:.2f}% → {d["dev_nmae"]:.2f}%',
                         f'{d["audit_current_nmae"]:.2f}% → {d["audit_nmae"]:.2f}%',
                         f'{d["final_current_nmae"]:.2f}% → {d["final_nmae"]:.2f}%',
                         comparison, f'{fmt(raw[0],precision)} → {fmt(raw[1],precision)}{unit}',
                         "교체 기준 충족" if d["adopt"] else "기존식 유지"])
    decisions_table = table(
        ["콘텐츠", "목표", "개발기간 선택안", "개발 3기간 평균", "별도 교차기간", "후속 기간",
         "후속 오차 차이 95% 구간(%p)", "후속 MAE · 기존 → 선택안", "판정"],
        verdicts, "개발기간에서 고른 입력 조합의 독립 교차기간 및 후속 기간 비교")
    by_category = table(["콘텐츠", "목표", "중분류 코드", "평가 행", "개발 선택 피처", "기존식 → 선택안", "차이(%p)"],
                        category_rows, "기획 피처의 중분류별 후속 정규화 오차")
    passed = [f'{d["channel"]} {targets[d["target"]]}({variants[d["variant"]]})' for d in decisions if d["adopt"]]
    conclusion = "기존 채택식 대비 교체 기준을 충족한 조합은 " + ", ".join(passed) + "이다." if passed else "여섯 목표에서 기존 채택식을 교체할 기준을 충족한 조합은 없었다."
    return f"""<section id="plan-feature-test"><h2>2. 파생피처 검증과 TV 판매예상수량 채택</h2>
<p>편성 이력·가격·혜택을 조합한 후보는 <a href="홈쇼핑_1단계_인자별_EDA.html">인자별 가설·EDA·검증 결과</a>에 기록했다. 여기서는 원천 기획값인 판매예상수량과 이력에서 파생한 예상 노출을 같은 절차로 검증했다.</p>
<p class="meeting"><strong>{escape(conclusion)}</strong> TV 수량·이익 분해식, EC 수량 릿지, ETV 수량 부스팅, 온라인 공헌이익 릿지를 고정했다.
각 식을 같은 행에 다시 학습하면서 기존 입력에 수량과 노출을 하나씩, 또는 함께 더했다. ‘기존 채택식’ 열에는 이전 보고서의 행별 예측을 재현한 결과를 표시했다.</p>
<ul><li><strong>TV 방송.</strong> 예상수량은 혜택 결정 전에 정한다는 업무 정의에 따라 방송상품 편성의 판매예상수량(개)을 사용했다.
예상 노출은 기획 기준일까지 끝난 40·60분 방송 중 같은 채널·시작 시각대·예정 길이의 평균 시청 노출(회)이다.
같은 편성 이력이 없으면 이전 방송 전체 평균을 쓴다. 해당 회차의 실제 시청 노출은 사용하지 않았다.</li>
<li><strong>온라인 EC·ETV.</strong> 중분류별 일일 기획수량이나 방송 시청 노출에 해당하는 직접 입력은 제공되지 않는다.
대신 같은 채널·중분류·요일의 이전 최대 8회에서 정산된 표본 순판매수량(개)과 방문 세션(회)을 각각 평균했다.
행사 시작일(미등록은 판매일)을 기준으로 세션은 전날까지, 판매수량은 22일 전까지의 기록을 사용했다. 같은 요일 이력이 3회 미만이면 각각 최근 확정 28일 수량과 직전 7일 세션 평균으로 보완한다.
기존 온라인 모형에도 방문 이력이 들어 있어 이번 실험은 같은 요일의 이력을 더했을 때의 추가 효과를 측정한다. ETV 주문의 참조 방송 ID는 구매 후에 연결되므로 이 실험의 온라인 기획수량을 만드는 데 쓰지 않았다.</li></ul>
<h3>같은 후속 기간에서 네 가지 입력 비교</h3>
<p>2026년 8월 1일~10월 20일. 각 행의 절대오차를 학습자료의 실적 규모로 정규화하고 7개 중분류를 동등하게 평균했다(NMAE, 낮을수록 좋음).
TV 통합은 LIVE와 ONETV를 포함한다. TV 수량은 총주문, 온라인 수량은 표본 순판매수량이다.</p>{final_table}
<h3>어떤 입력 조합이 검증을 통과했나?</h3>
<p>목표마다 세 개발기간 평균 NMAE가 가장 낮은 입력을 먼저 골랐다. 교체 기준은 개발 평균과 별도 2025년 2~4월의 교차기간에서 기존식을 앞서고,
후속 기간 ‘선택안 − 기존식’ 오차 차이의 95% 구간 상한이 0보다 작은 것이다. TV는 SKU, 온라인은 판매 주 단위로 쌍을 재표집했다.</p>
{decisions_table}<details><summary>개발기간에서 추가 피처를 선택한 목표의 중분류별 후속 오차</summary>{by_category}</details>
<p>이 결과는 실제 집행 조건의 수량·공헌이익 예측 성능이다. 같은 후속 기간이 이전 모델 검토에도 사용됐다.
최종 적용에서는 TV 수량·이익에 예상수량만 추가했다. ETV 이익의 예상 노출 대리지표도 실험 기준을 통과했으나 온라인 두 채널은 기존 입력을 유지하기로 했다.
이 선택으로 두 기획안을 다시 예측한 결과는 <a href="#scenario-error">후속 매칭 조합별 증분 오차</a>에서 확인할 수 있다.</p>
<p><a href="stage1_tv_plan_ablation.json">TV 기간·중분류별 점수</a> · <a href="stage1_online_plan_ablation.json">온라인 기간·중분류별 점수</a> ·
<a href="../../../tools/homeshop_tv_plan_ablation.py">TV 실험 재현</a> · <a href="../../../tools/homeshop_online_plan_ablation.py">온라인 실험 재현</a></p></section>"""


def model_roadmap():
    data_rows = [
        ["방송 결정 이력과 MD 편성안", "기존 편성값의 작성·변경 시각과 당시 반영한 혜택안, 진행자, 준비 재고, 알림·광고 계획. MD가 노출을 따로 예측하는 경우 그 수치와 작성 시각",
         "당시 편성안을 복원하고 MD가 예상한 노출을 기존 방송 이력으로 추정한 노출과 비교한다."],
        ["제공한 혜택과 선택 과정", "방송·판매 콘텐츠별 제시안과 최종 선택안, 결정 시각·선택 이유. 즉시할인·적립의 요율과 상한, 사은품의 품목·고지가·원가, 카드사·제시 요율·한도·최소 결제액·중복 조건·비용 분담",
         "카드 사용자가 없던 회차도 제시 요율을 복원한다. 미제공, 제공 후 미사용, 실제 할인을 구별하고 대안별 고객 혜택과 당사 비용을 계산한다."],
        ["온라인 콘텐츠와 노출", "EC·ETV 콘텐츠 ID, 노출 위치·시작/종료 시각, 사전 상품 구성과 가격, SKU, 주문이 0건인 노출 기록, 노출·주문·반품을 잇는 키",
         "현재 채널×중분류×판매일 비교를 콘텐츠·상품 단위로 세분한다. 노출 분모를 확보하면 구매전환율도 검증한다."],
        ["반복 편성과 정산", "같은 SKU·편성의 미등록/혜택 회차, 온라인의 반복 판매 구간, 앞뒤 행사·동시 행사 이력. 주문·취소·반품·혜택 부담금의 최종 정산과 온라인 전수 집계",
         "비교 가능한 요율과 기간을 늘리고 순수량·공헌이익을 같은 기준으로 확인한다. 재고 소진 시각과 실제 노출·사용은 사후 진단에 쓴다."],
    ]
    data_table = table(["확보할 자료", "연결할 필드와 기록", "가능해지는 비교"], data_rows, "모델 고도화에 필요한 추가 데이터와 활용")
    return f"""<section id="roadmap"><h2>현행 모델 세팅과 후속 실험 계획</h2>
<p class="meeting"><strong>현재 데이터 기준으로 홈쇼핑 1·2단계 모델 세팅과 과거 복원 평가를 완료했다.</strong>
기획자는 같은 콘텐츠의 등록 혜택안을 바꿔 예상 수량·공헌이익과 기본안 대비 차이를 볼 수 있다. 이번 후속 평가에는 즉시할인·구매적립·구매 사은품의 실제 집행 조건을 사용했다.
함께 제시하는 근거는 유사 조건에서 실제로 집행한 적용군·대조군의 평균 차이, 매칭 건수, 후속 기간 오차다.
<a href="#multi-offer">유형·요율별 기획안 증분 오차</a> · <a href="#transfer-error">과거 효과 적용 오차</a></p>
<p>예측식에서 혜택만 바꾼 차이는 기획안의 예상 증분이다. 매칭 차이를 인과효과로 해석하는 범위는 두 안이 모두 관측되고,
같은 조건 안에서 혜택 배정과 잠재 실적을 함께 좌우하는 누락 요인이 없다고 볼 수 있는 콘텐츠까지다.
매출 기대가 높은 상품에 MD가 좋은 시간대와 쿠폰을 함께 배정했다면, 등록·미등록군의 실적 차이에는 편성 판단의 영향도 들어갈 수 있다.</p>
<h3 id="roadmap-data">이미 있는 편성값과 추가로 확보할 데이터</h3>
<p><strong>판매예상수량은 이미 확보했다.</strong> 방송상품 편성 원천의 <code>broadcast_products.SALE_EXPT_CQTY</code>는 상품 개수 단위이며,
편성 127,330건 모두에 값이 있다. 업무상 혜택 결정 전에 잡는 판매예상수량을 TV 수량·이익 식의 X로 채택했다. 같은 방송의 쿠폰안과 미등록안에 동일한 값을 넣었다.
<a href="#plan-feature-test">판매예상수량을 추가하기 전후의 실제 성능</a>을 같은 평가 방송에서 비교했다.</p>
<p>같은 원천에 예상전환율(<code>EXPT_CONV_RATE</code>)과 매출목표금액(<code>PSAL_GOAL_AMT</code>)도 있다.
실적이 연결된 127,136건에서는 예상전환율이 ‘100 × 판매예상수량 ÷ 해당 방송의 실제 시청 노출’을 소수 둘째 자리로 반올림한 값과 모두 일치했다.
따라서 편성표의 두 값으로 역산한 노출은 독립적인 사전 예상 노출로 쓰지 않는다. 과거 편성값의 변경 시각과 버전은 원천에 따로 기록돼 있지 않다.
<a href="홈쇼핑_원천데이터_탐색기.html#broadcast_products/SALE_EXPT_CQTY">원천 판매예상수량</a> · <a href="홈쇼핑_1단계_전환율_EDA.html#terms">편성 예상전환율 대조</a></p>
<h4 id="audience-input">사전 예상 시청 노출은 어느 모델에 쓰였나?</h4>
<p><strong>기존 데이터만으로 방송 전 예상 노출(회)을 계산할 수 있다.</strong> 전환율 EDA의 <code>expected_viewers</code>는 평가 월 이전 방송 중 같은 채널·시작 시각대·예정 길이의 시청 노출 평균이다.
같은 편성 이력이 없으면 학습 방송 전체 평균을 쓴다. 이를 예상 전환율에 곱해 주문 건수를 예측했다.
별도의 TV 실적 실험에서는 같은 채널·중분류·시각대·길이의 정산 완료 방송을 기준으로 계산한 90일 평균 노출(<code>slot_avg_views_90d</code>)을 편성 이력 피처 묶음에 넣어 비교했다.
기존 TV 총주문수량·공헌이익 식은 예정 방송 길이(<code>EXPT_RUN_MTIME</code>, 분)를 쓴다. 여기에 이력 기반 예상 노출과 판매예상수량을 더한 실험은 <a href="#plan-feature-test">기획 피처 비교표</a>에 있다.
<a href="../../../tools/homeshop_stage1_validation.py">전환율 EDA의 예상 노출 산식</a> · <a href="홈쇼핑_1단계_인자별_EDA.html#tv-slot-audience">90일 편성 노출 실험</a> · <a href="../../../tools/homeshop_tv_demand_candidates.py">최종 TV 식의 입력</a></p>
{data_table}
<h3 id="roadmap-tests">데이터가 쌓이면 어떤 순서로 실험할까</h3>
<ol><li><strong>다음 기간에서 피처 비교 결과를 재검증한다.</strong> 이번 비교에서 정한 입력을 고정한 채 이후 기간의 관측 결과와 대조한다.
예상 노출을 다시 실험할 때는 각 방송의 기획 기준일 이전 기록으로만 계산하고, 같은 방송의 쿠폰안과 미등록안에 동일하게 적용한다. 이후 결정 시점의 매출목표와 별도 MD 예상 노출·재고 계획의 추가 효과를 측정한다.
1단계는 TV의 SKU, 온라인의 채널·중분류 규모로 정규화한 수량·공헌이익 MAE를 기존 채택식과 비교한다. 같은 행사가 학습·평가 기간에 걸치지 않게 하고 취소·반품을 최소 21일 추적한다.</li>
<li><strong>혜택의 강도를 하나씩 바꾼다.</strong> 즉시할인·적립·카드는 제시 요율, 사은품은 고지가와 기준가 대비 가치 비율을 쓴다.
같은 콘텐츠와 나머지 혜택 조건에서 요율·가치 구간별 적용·대조 건수를 먼저 센다. 관측된 중간 요율 하나를 통째로 학습에서 빼고 예측해 보간 오차를 잰다.
실제 집행된 적 없는 값은 기획 시나리오로 표시하고 실측 평가 표본은 집행 기록으로 구성한다.</li>
<li><strong>매칭 추정치를 보정 모델과 비교한다.</strong> 실제 미등록과 등록이 반복된 조건에서 현재 매칭 효과, 유형 평균으로 축소한 효과 예측, 처치 확률과 실적을 서로 분리한 학습·평가 구간에서 추정하는 이중강건 ATT 모형을 비교한다.
후보인 이중 머신러닝(DML)은 관측된 입력에 대한 학습 오차가 효과 추정에 미치는 영향을 줄인다. MD의 선택 사유 기록과 양쪽 배정 사례는 별도로 확보한다.
동일 대상의 반복 사전·사후 자료가 있는 경우에만 차분의 차분(DiD)도 비교한다. 이때 혜택 전 추세, 동시 행사와 이전 혜택의 이월을 점검한다.
새 기간의 매칭 조합에서 증분 0과 과거 평균 효과를 기준선으로 삼아 증분 MAE·정규화 MAE, 방향 일치율, 비교 가능 비율과 불확실성 구간을 함께 보고한다.</li>
<li><strong>반복 가능한 편성에서 사전 배정으로 검증한다.</strong> TV는 같은 SKU의 유사 40·60분 편성 안에서, EC·ETV는 같은 채널·중분류의 비교 가능한 판매 구간 안에서
기본안과 혜택안을 고지 전에 무작위 배정한다. 다른 혜택·재고·노출 조건을 맞추고, 같은 고객이 두 안에 동시에 노출되거나 직전 행사가 영향을 주는 구간을 구분한다.
배정 전 최소 검출 효과와 필요한 반복 수를 정하고, 배정된 전체 회차의 정산 순수량·공헌이익 차이와 예측 증분을 비교한다.</li></ol>
<details><summary>편의점 POS에서 앞서 검토한 방법과 홈쇼핑 적용 범위</summary>
<p>편의점에서는 행사 전후 변화와 대조 상품의 변화를 비교한 DiD 효과를 학습 라벨로 썼다. 최종식은 직전 28일 기준수요에 유형 평균 쪽으로 축소한 GBM 효과를 결합했다.
동일 SKU의 혜택이 바뀐 연속 POS 행사 113쌍에서 다음 행사의 효과를 직전 관측 추정치와 비교한 방향 일치율은 81%였고, 두 행사의 모델 예측끼리 비교한 방향 일치율은 75%였다.
이 수치는 POS 검증 결과다. 홈쇼핑의 방향·오차는 위의 방송·판매일 매칭 자료와 향후 사전 배정 실적에서 측정한다.
<a href="../../../docs/실험결과_기록.md">POS 실험 기록 · A2</a> · <a href="../../../docs/작업현황.md">POS 최종 예측식</a></p></details></section>"""


def build(directory=DATA):
    def read(name):
        return json.loads((directory/name).read_text(encoding="utf-8"))
    adopted = read("stage1_adopted_model.json")
    replay = read("stage2_matched_replay.json")
    multi = read("stage2_multi_offer_replay.json")
    previous_replay = read("stage2_matched_replay_before_tv_plan.json")
    historic = read("stage2_historical_att.json")
    att = read("stage2_content_att.json")
    feature_test = plan_feature_results(read("stage1_tv_plan_ablation.json"), read("stage1_online_plan_ablation.json"))
    support, errors, normalized_scenarios = effect_error_and_support(replay)
    old = next(x for x in historic["summaries"] if x["channel"]=="ONETV" and x["contrast"]=="coupon5")
    broad = att["tv_reference"]["coupon5"]
    observed = broad["outcomes"]
    units, profit = old["outcomes"]["net_units"], old["outcomes"]["profit"]
    onetv = next(r for r in replay["channels"] if r["channel"] == "ONETV")["metrics"]["profit"]
    css = """.branches{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:16px 0}
.branches>div{padding:16px 18px;background:#eef4ee;border:1px solid #c6d7c8;border-radius:8px}.branches>div+div{background:#f0f3f6;border-color:#cfdae1}
.branches h3{margin-top:0}.formula{font-weight:700;font-variant-numeric:tabular-nums}.meeting{border-left:4px solid #437351;background:#f2f6ef;padding:12px 16px}
.more{margin:34px 0 10px}.flow-start{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:16px;list-style-position:inside;padding:0}.flow-start a{font-weight:700}.flow-start li p{font-size:.9rem;margin:.4em 0 0}.flow-start li{background:#f5f6f1;border:1px solid #d5dfd0;border-radius:8px;padding:14px 16px}
@media(max-width:960px){.flow-start{grid-template-columns:1fr 1fr}}@media(max-width:720px){.branches,.flow-start{grid-template-columns:1fr}.tablewrap{max-width:100%}}"""
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>콘텐츠별 최종 모델과 프로모션 증분</title><style>{STYLE}{css}</style></head><body>
<header><div><a href="{FLOW}">1단계 모델 선택 보고서</a><h1>콘텐츠별 최종 모델과 프로모션 증분</h1>
<p>LIVE·ONETV·EC·ETV · 전체 기간 효과 추정 및 2026년 8월 1일~10월 20일 후속 평가</p></div></header>
<nav aria-label="목차"><div><a href="#model-flowchart">순서도</a><a href="#models">모델 선택</a><a href="#plan-feature-test">파생피처 검증</a><a href="#level">기준선 대비 성능</a><a href="#multi-offer">유형별 증분 검증</a><a href="#planning-cards">실제 기획안</a><a href="#effects">전체 기간 효과</a><a href="#interaction-limits">복수 혜택 효과의 한계</a><a href="#roadmap">고도화 계획</a></div></nav><main>
{model_flowchart()}<section id="models"><h2>1. 기준선·기존식·트리 비교와 모델 선택</h2>
<p><strong>1단계는 TV 방송과 온라인 판매를 나눠 학습한다.</strong> 한 학습 집단 안에서는 기획 시점에 확보할 수 있는 X와 결과의 단위가 같다.
TV는 LIVE·ONETV 방송 {replay['training']['TV']['n']:,}회, 온라인은 EC·ETV의 채널×상품 중분류×판매일 {replay['training']['online']['n']:,}행을 함께 학습했다.</p>
{table(["학습 데이터 → 적용 채널","기획 시점의 주요 입력 X와 혜택 조건 T","수량 예측식","공헌이익 예측식"],[
    ["TV → LIVE·ONETV","SKU별 이전 판매·마진, 채널, 생방송 여부, 시작 시각, 길이, 기준가, 등록 혜택·요율·상한","공통 총주문수량 부스팅 · 직접 예측과 과거 수량 보정의 평균","공통 수량·가격·마진 분해식"],
    ["온라인 → EC","채널×중분류, 요일·계절, 등록 혜택과 요율, 직전 방문 이력. 이익에는 과거 판매·행사 이력도 사용","방문 이력 릿지 · 표본 순수량","방문·판매·행사 이력 릿지"],
    ["온라인 → ETV","EC와 같은 관측 단위. 수량에는 채널·중분류별 과거 규모로 보정한 방문·판매·행사 이력을 사용","규모 보정 포아송 히스토그램 부스팅 · 표본 순수량","EC와 같은 계수의 이력 릿지"]], "학습 집단·채널별 입력·목표별 최종 예측식")}
<p>최종 채택표의 여섯 칸은 TV·EC·ETV 각각에 대해 수량과 이익에 쓸 식을 고른 결과다. LIVE·ONETV는 같은 식에 편성 조건을 달리 넣고,
EC·ETV는 같은 온라인 학습 자료로 추정한 식 중 수량에 쓸 식을 달리 선택한다. 두 온라인 채널의 이익 식에는 채널×중분류와 혜택의 상호작용이 있어 같은 요율에도 예측은 달라질 수 있다.</p>
<p>각 학습 집단의 기본 피처로 트리 7종을 비교한 뒤, 목표별 1위 후보에 이력 피처 묶음을 추가했다. 6개 목표 중 5개에서 추가안의 개발 오차가 줄었다.
앞서 채택한 예측식을 교체할 검증 기준까지 통과한 후보는 0개였다. <a href="{FLOW}#ranking">기본 피처 비교</a> · <a href="{FLOW}#addition">피처 추가 효과</a> · <a href="{FLOW}#retained">기존식과 최종 비교</a></p>
<p><strong>2단계는 각 채널 안에서 매칭한다.</strong> LIVE와 ONETV도 따로 비교한다. EC·ETV는 동일 중분류의 판매일끼리 비교하며 이를 SKU별 효과로 세분할 수 없다.
<a href="../../../tools/homeshop_forecast_improvement.py">1단계 예측 실행 코드</a> · <a href="../../../tools/homeshop_content_att_results.py">2단계 매칭 코드</a></p></section>
{feature_test}
<section id="level"><h2>3. 모델별 오차와 학습 평균 기준선 대비 개선폭</h2>
<p>각 행의 상품·채널·편성·과거 실적 등 기획 시점에 아는 정보를 X, 제안할 등록 혜택의 유형·요율·상한을 T로 둔다.
확정 실적은 최소 21일 추적이 끝난 과거분을 사용한다. 이 평가에서 TV 학습 방송은 {replay['training']['TV']['n']:,}회, 온라인 학습 판매일·중분류 행은 {replay['training']['online']['n']:,}개다.
당회 실제 시청자, 당일 실세션, 실현 카드 할인과 결과값은 해당 행의 수요 예측 입력에서 제외했다.</p>
<ol><li><strong>TV 총수량.</strong> 과거 채널·길이·시작 시각·상품군·등록 혜택에서 편성의 기준수량을 구하고, SKU의 이전 상대 실적으로 보정한다.
히스토그램 부스팅이 직접 예측한 수량과 ‘보정 기준수량 × 학습한 수량 배율’을 평균해 기대 총주문수량을 얻는다.</li>
<li><strong>TV 공헌이익.</strong> 예상 총수량 × 상품 기준가 × 예상 이익률에 무판매 회차의 예상 이익 기여분을 더한다. 이익률은 판매수량을 가중치로 학습한다.
이 과정의 정답은 회차 정산의 수수료매출에서 당사 공헌비용을 뺀 공헌이익이다.</li>
<li><strong>온라인.</strong> EC 수량은 방문 이력 릿지, ETV 수량은 채널·중분류 학습 규모로 보정하는 부스팅을 사용한다.
EC·ETV 이익은 방문·판매·행사 이력 릿지를 쓴다. 등록일에는 행사 시작 직전까지, 미등록일에는 판매일 직전까지의 이력을 쓴다. 출력은 중분류·일당 표본 순수량과 표본 공헌이익이다.</li></ol>
<p><strong>기준선 대비 개선폭 = 100 × (1 − 채택식 NMAE ÷ 학습 평균 기준선 NMAE).</strong> 각 행의 절대오차를 품목 규모로 나눈 뒤 중분류 7개에 같은 가중치를 줬다.</p>{level_table(adopted)}<p>TV 통합에는 LIVE와 ONETV가 포함된다. TV의 기준선은 학습 방송의 수량 평균 45.89개와 이익 평균 824,047원을 모든 편성에 똑같이 부여한다.
정규화 분모는 학습기간의 실적 절댓값 평균이다. TV는 같은 SKU의 유효 이력이 3회 이상이면 SKU별 기준을 쓰고, 부족하면 상품 중분류로 보완한다. 온라인은 채널·중분류 기준이다.</p></section>
{multi_offer_html(multi)}
{planning_cards_html(directory)}
<h2 class="more">매칭 근거와 추가 분석</h2>
<section id="effects"><h2>2단계 결과 · 매칭된 적용군의 순수량과 공헌이익은 얼마나 달랐나</h2>
<p>2023년 11월 1일~2026년 10월 20일. 같은 채널·조건 안에서 실적을 비교하고 적용 건수로 가중했다. 단위는 TV 방송 1회, 온라인 중분류 판매일 1행의 완료 주문 표본이다.</p>
{matched_effect_table(att)}
<details><summary>다른 등록 혜택·요율과 TV 카드할인의 실측 증분</summary>
{matched_effect_table(att, main=False)}
<p>카드할인 단독은 등록행사 없이 카드할인액이 발생한 TV 방송을 같은 조건의 무혜택 방송과 비교했다. 카드 제시 요율별 효과와 사은품 가치별 효과는 이 비교에서 식별되지 않는다.</p></details>
<p>운영상 프로모션 O/X는 TV에서 등록 혜택이나 실현 카드할인을 포함하고, 온라인에서는 등록 행사 유무를 뜻한다. 5% 쿠폰 대 미등록은 양쪽에서 카드할인을 허용한 비교다.
TV O/X 공헌이익의 SKU 재표집 95% 구간은 LIVE·ONETV 모두 0을 포함한다. 5% 쿠폰 이익 구간은 LIVE에서 0보다 높고 ONETV에서는 0을 포함한다.
온라인의 불확실성은 분기를 하나씩 제외하는 민감도 분석으로 점검했다. <a href="{REPLAY}#overall">효과 구간과 세부 매칭 결과</a></p></section>
<section id="bridge"><h2>계산 예시 · 5% 쿠폰의 예측 차이와 관측 차이</h2>{relationship_html()}
<p><strong>기획안 변경.</strong> 기본안에서는 쿠폰 등록·요율·상한을 함께 제거한다. TV의 혜택 유형별 과거 기준수량과 실효 혜택률은 바뀐 안에 맞춰 다시 계산한다.
다른 상품이나 다른 편성의 기본 수요를 대입하면 ‘같은 콘텐츠에서 혜택만 변경’한다는 조건이 깨진다.</p>
<p><strong>실측 효과 추정.</strong> TV는 40·60분 회차 중 같은 SKU·채널·시작 시각대(시 단위)·예정 길이·생재방·연도분기, 온라인은 같은 채널·중분류·요일·연도분기 안에서 비교한다.
5% 쿠폰 대 미등록의 두 군 모두 실현 카드 할인을 허용한다. TV의 별도 ‘모든 프로모션 유무’ 분석에서는 미등록·카드할인 방송도 프로모션군으로 잡고, 미등록에 무이자 수수료만 발생한 방송은 대조군에 남긴다.</p>
<p>조합별 실적 차이를 쿠폰 적용 건수로 가중한 값이 매칭된 적용군의 평균 증분 추정치(ATT)다.
이 차이를 인과효과로 해석하려면 같은 조합에서 쿠폰 배정과 실적에 함께 영향을 주는 누락 요인이 없어야 한다.
1단계 예측을 붙이지 않아도 계산되며 미관측 요율의 예측값은 실측 표본에 더하지 않는다.</p>
<h3 id="transfer-error">과거에 관측한 평균 효과를 다음 기간에 적용한 오차</h3>
<p>학습기간의 채널·중분류별 매칭 효과를 미리 고정하고, 이후 같은 채널·중분류의 실측 차이와 대조하는 방법도 실행했다.
같은 ONETV 한 쌍에서 이 방법은 순수량 {fmt(units["predicted"],2,True)}개, 이익 {fmt(profit["predicted"],signed=True)}원을 예측했고
후속 순수량 차이는 {fmt(units["observed"])}개, 이익 차이는 {fmt(profit["observed"],signed=True)}원이었다. 이 방식의 이익 오차는 {fmt(profit["mae"])}원이었다.
아래 ‘ONETV 한 쌍의 계산’에서 구하는 {fmt(onetv["scenario_abs_error_mean"])}원은 같은 쌍에 대해 1단계 모델로 두 기획안을 예측했을 때의 오차다.</p>
{transfer_score_table(historic, "coupon5")}
<p>두 예측(증분 0, 과거 평균 증분) 모두 같은 후속 조합의 관측 차이와 비교했다. 조합별 절대오차를 <strong>같은 채널·중분류의 학습기간 적격 두 군 실적 절댓값 평균</strong>으로 나누고, 후속 조합의 처치 건수로 가중한 것이 이 표의 정규화 오차(NMAE)다. 분모가 증분 자체보다 클 수 있으므로 이는 실제 효과에 대한 퍼센트 오차와 다르다.</p>
<details open><summary>운영상 프로모션 O/X 과거 효과의 후속 정규화 오차</summary>{transfer_score_table(historic, "promo")}</details>
<p><a href="{REPLAY}#transfer">채널별 과거 효과와 후속 기간 실측 차이</a></p></section>
<section id="support"><h2>전체 평가 행에서 5% 쿠폰 대조군까지 남는 표본</h2>{support}
<p>TV 평가 방송 중 5% 쿠폰 방송은 249회다. 그중 위 조건을 만족하는 대조 회차가 있던 쿠폰 방송은 1회(0.40%)였다.
이는 예측에 성공한 비율이 아니라 <strong>실측 차이를 평가할 수 있는 비율</strong>이다.
전체 관측 기간(2023년 11월 1일~2026년 10월 20일)에는 TV 쿠폰 {broad['n_treated']}회와 미등록 {broad['n_control']}회가 매칭됐다.
이 {broad['clusters']}개 SKU에서 회차당 관측 평균 증분은 순수량 {fmt(observed['net_units']['att'],2,True)}개, 공헌이익 {fmt(observed['profit']['att'],signed=True)}원이다.
이는 전체 기간의 매칭 효과 추정치다. 8~10월 예측을 검증할 때 그 밖의 기간까지 표본에 더하면 동일한 후속 평가가 되지 않는다.</p>
<h3 id="scenario-error">기획안에서 예측한 5% 쿠폰 증분과 실제 매칭 차이 사이의 오차</h3>
<p>같은 콘텐츠의 쿠폰안과 미등록안을 각각 예측해 차이를 낸 뒤, 해당 매칭 조합에서 관측한 쿠폰군과 미등록군의 평균 실적 차이를 뺀다.
조합별로 구한 절대오차를 쿠폰 적용 건수로 가중한 값이 MAE다. TV는 총주문수량, EC·ETV는 표본 순수량 기준이다.</p>
{scenario_comparison(replay, previous_replay)}
<p><a href="stage2_matched_replay_before_tv_plan.json">판매예상수량 추가 전 복원 결과</a> · <a href="{REPLAY}#scenarios">최종식의 매칭 조합별 복원 상세</a></p>{normalized_scenarios}
<p>여기서는 각 조합에서 양 군의 1단계 학습 실적 규모 평균을 분모로 사용했다. TV는 총주문수량, 온라인은 표본 순수량을 예측한다. 조합별 정규화 후 실제 쿠폰 건수로 가중했다.</p>
{errors}<p>기준선의 절대오차는 각 조합에서 관측 차이의 절댓값이다. 채널의 평균 차이를 먼저 구해 절댓값을 취하면 서로 다른 조합의 오차가 상쇄되므로 위 지표와 달라진다.</p></section>
<section id="meaning"><h2>TV 성능이 뒤집힌 것처럼 보이는 이유</h2>
<p><strong>TV 3,562회의 개별 실적은 잘 예측했다. 같은 기간에 5% 쿠폰의 이익 차이를 평가할 수 있었던 TV 사례는 ONETV 한 쌍뿐이었다.</strong>
첫 평가는 어떤 방송에서 얼마나 팔릴지 묻고, 두 번째는 정해진 방송에서 쿠폰 하나를 바꿀 때 이익이 얼마나 달라지는지 묻는다.
상품과 편성이 만드는 기본 수요를 잘 예측해도, 같은 방송의 두 안에서 공통인 기본 수요는 차이를 낼 때 상쇄된다.</p>
<p>ONETV 한 쌍의 이익 증분 오차 {fmt(onetv["scenario_abs_error_mean"])}원은 <b>1단계 모델로 예상한 쿠폰 증분</b>을 2단계 매칭 자료에서 확인한 결과다.
2단계에서 과거에 관측한 평균 증분을 다음 기간에 적용한 검증은 아래에서 별도로 살펴본다.</p>
{table(["구분","개별 실적 예측","5% 쿠폰 증분 복원"],[
    ["비교값","실제 집행 조건을 넣은 예상 수량·이익 ↔ 그 방송·판매일 실적","같은 콘텐츠에서 예상한 두 안의 차이 ↔ 매칭된 두 집단의 실측 차이"],
    ["기준선","TV 전체 또는 온라인 전체의 학습 평균","쿠폰을 붙여도 수량·이익 변화가 0"],
    ["오차 집계","행마다 학습 실적 규모로 나눈 절대오차를 중분류별로 평균한 뒤 7개 중분류 동등 가중","각 매칭 조합의 증분 절대오차를 실제 쿠폰 건수로 가중(개·원)"],
    ["TV 수량의 단위","전수 총주문상품수량","예측 복원은 총수량. 2단계 사업 효과표는 정산 후 순수량도 별도 산출"]],
    "실적 예측과 증분 복원의 지표·기준선 비교")}</section>
<section id="case"><h2>ONETV · 한 방송의 두 기획안에서 {fmt(onetv["scenario_abs_error_mean"])}원 오차까지</h2>{onetv_example(directory,replay)}{competitor_examples(replay)}</section>
{render_interaction_limits(directory)}
{model_roadmap()}
<section id="interpret"><h2>이 결과로 어디까지 판단할 수 있나</h2>
<p>TV는 이 기간 전체 방송의 수량·이익 예측에서 온라인보다 정규화 오차가 작았다. 쿠폰 5% 복원에서는 ONETV의 유일한 비교에서 수량 증가 방향은 맞았고 이익 방향은 어긋났다.
LIVE는 5% 쿠폰의 후속 대조군이 없었다. 다른 요율의 TV 비교도 설정당 1~2개 조합에 한정된다. EC와 ETV의 24개·34개 조합에서는 평균적으로 0원 증분 기준보다 모델 오차가 작았다.</p>
<p><a href="#roadmap-data">추가 데이터와 활용</a> · <a href="#roadmap-tests">후속 실험 순서와 평가 지표</a></p>
<p><a href="홈쇼핑_1단계_전환율_EDA.html#handoff">초기 전환율 EDA의 단계 연결 예시</a>는 예상 노출과 전환율로 추가 주문을 설명한다. 위 계산은 현재 채택한 수량·이익 모형과 실제 쿠폰 대조 자료를 따른다.</p>
<p><a href="{FLOW}">1단계 모델 선택·피처 개선 원기록</a> · <a href="{REPLAY}">2단계 콘텐츠별 증분과 복원 결과</a> ·
<a href="stage2_matched_replay.json">기획안·대조 방송별 예측 및 실측</a> · <a href="../../../tools/homeshop_stage_bridge_report.py">계산·보고서 생성 코드</a></p></section></main>
<footer><div><a href="#model-flowchart">처음으로</a></div></footer></body></html>"""
    target = directory / NAME
    with NamedTemporaryFile(mode="w",encoding="utf-8",dir=directory,delete=False) as fp:
        fp.write(html)
    Path(fp.name).replace(target)
    return target


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(build(parser.parse_args().data))
