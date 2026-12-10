"""Render observed promotion contrasts, holdout replay and historical plan selection."""

import json
from html import escape

from build_homeshop_stage1_eda import table
from homeshop_control_overlap import interaction_support_rows


def render_interaction_limits(directory):
    counts = interaction_support_rows(directory)
    full, train, test = (counts[period] for period in ("full", "training", "evaluation"))
    rows = [[label, f'{sample["combined"]:,}회', f'{sample["matched_registered_none"]:,}회',
             f'{sample["matched_clean"]:,}회', f'{sample["four_arm_cells"]:,}개']
            for label, sample in (("전체 분석 기간", full), ("최종 평가 기간", test))]
    support = table(["기간", "등록 혜택 + 카드할인 방송", "미등록 대조가 있는 방송", "무혜택 대조가 있는 방송",
                     "네 조건을 모두 관측한 편성 집단"], rows, "TV 복수 혜택 방송의 실제 비교 가능 범위")
    return f"""<section id="interaction-limits"><h2>모델 한계 · 두 혜택을 함께 쓸 때의 추가 효과</h2>
<p class="meeting"><strong>동일 상품·편성 집단 {full["total_cells"]:,}개 중 무혜택, 등록 혜택만, 카드할인만, 두 혜택 동시 적용을 모두 관측한 집단은
{full["four_arm_cells"]:,}개다.</strong> 예를 들어 쿠폰과 카드를 함께 썼을 때 각 단독 효과의 합보다 판매수량이나 공헌이익이 얼마나 더 늘거나 줄어드는지는 현재 매칭 자료로 직접 검증할 수 없다.</p>
<p>반품을 21일 추적한 LIVE·ONETV 40·60분 방송 {full["total"]:,}회에서 같은 SKU·채널·시작 시간대·방송 길이·생재방·연도분기를 한 집단으로 묶었다.
1단계 학습 방송 {train["total"]:,}회 중 {train["combined"]:,}회에 등록 혜택과 카드할인이 함께 기록됐다. 카드 적용은 정산된 청구할인액이 양수인 경우로 판별했다.</p>
{support}
<p>대조가 있는 방송은 같은 편성 집단에서 비교 상대를 찾은 <strong>고유 집행 방송 수</strong>다. 미등록 대조는 카드할인을 허용하고, 그중 무혜택 대조는 카드할인 정산액도 0원이다.
카드할인액이 0원인 회차의 사전 제시 여부를 구분하려면 편성 당시의 혜택 기록이 필요하다.
최종 평가에서 무혜택 대조가 있는 {test["matched_clean"]:,}회로는 두 혜택을 함께 쓴 방송과 무혜택 방송의 실적 차이를 볼 수 있다.
카드가 있을 때 쿠폰을 추가한 차이와 카드가 없을 때 쿠폰을 추가한 차이를 비교해야 두 혜택의 상호작용을 구할 수 있다.</p>
<p><strong>대시보드 해석.</strong> 즉시할인·구매적립·사은품 가운데 둘 이상을 함께 등록한 방송은 관측되지 않았다. 이들을 조합한 판매수량·공헌이익은 단독 증분을 더한 가정값이다.
카드할인까지 포함하면 구매당 혜택과 결제 부담을 계산하며, 전체 조합의 판매수량·공헌이익은 미추정으로 표시한다.</p>
<p><strong>후속 검증.</strong> 반복 편성되는 SKU에서 쿠폰율·상한과 카드사·제시 요율을 고정하고, 네 조건을 유사 편성에 무작위로 나눠 반복 집행한다.
혜택을 제시했지만 사용하지 않은 회차도 기획 시점에 기록하고, 각 조건의 판매수량·공헌이익으로 상호작용과 불확실성을 평가한다.</p>
<p class="sources"><a href="stage2_broadcast_panel.parquet">방송별 등록 행사와 카드 정산</a> · <a href="stage2_multi_offer_replay.json">최종 평가 매칭 원장</a>
· <a href="../../../tools/homeshop_control_overlap.py">비교 가능 방송 집계식</a></p></section>"""


def render_effects(directory):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    observed = read("stage2_content_att.json")
    replay = read("stage2_multi_offer_replay.json")
    archive = read("stage2_planning_cards.json")
    demo = read("stage2_dashboard_demo_cases.json")
    estimates = observed["estimates"]
    period = observed["observations"]["TV"]
    all_rows, promo_rows = [], []
    for row in estimates:
        qty = row["outcomes"]["net_units"]
        profit = row["outcomes"]["profit"]
        tv = row["channel"] in ("LIVE", "ONETV")
        bounds = profit["ci95"] if tv else profit["sensitivity"]
        interval = " ~ ".join(f"{v:+,.0f}" for v in bounds) if bounds else "—"
        values = [row["channel"], row["label"], f'{row["n_treated"]:,} / {row["n_control"]:,}',
                  f'{row["coverage_pct"]:.2f}%', f'{qty["att"]:+.2f}', f'{profit["att"]:+,.0f}', interval]
        all_rows.append(values)
        if row["contrast"] == "promo":
            promo_rows.append([values[0], *values[2:]])
    cols = ["매칭 적용 / 대조", "적용군 매칭률", "순수량 차이(개)", "공헌이익 차이(원)", "이익 차이 구간(원)"]
    primary = table(["채널", *cols], promo_rows, "전체 기간의 프로모션 유무와 콘텐츠당 평균 차이")
    full = table(["채널", "비교", *cols], all_rows, "전체 기간 관측 비교 전 조건")

    estimates_by_channel = replay["channels"]
    categories = {"coupon": "즉시할인", "points": "구매적립", "gift": "구매 사은품"}
    summaries, rate_rows = [], []
    for code, name in categories.items():
        subset = [r for r in estimates_by_channel if r["contrast"].rstrip("0123456789") == code]
        assessed = [r for r in subset if r["matched_treated"]]
        applied = sum(r["matched_treated"] for r in assessed)
        summary = [name, sum(r["cells"] for r in assessed), applied]
        for target in ("units", "profit"):
            zero = sum(r["matched_treated"] * r["metrics"][target]["zero_nmae_pct"] for r in assessed) / applied
            model = sum(r["matched_treated"] * r["metrics"][target]["scenario_nmae_pct"] for r in assessed) / applied
            summary.extend([f"{zero:.2f}% → {model:.2f}%", f"{100 * (1-model/zero):+.2f}%"])
        summaries.append(summary)
        for r in subset:
            details = []
            if not r["cells"]:
                details = ["—"] * 4
            else:
                for target, places in (("units", 2), ("profit", 0)):
                    metric = r["metrics"][target]
                    details.extend([f'{metric["scenario_delta"]:+,.{places}f} / {metric["actual_delta"]:+,.{places}f}',
                                    f'{metric["scenario_abs_error_mean"]:,.{places}f}'])
            rate = r["contrast"][len(code):]
            rate_rows.append([r["channel"], f"{name} {rate}%" if rate else name, r["cells"],
                              f'{r["matched_treated"]:,} / {r["matched_control"]:,}', *details])

    aggregate = table(["혜택", "매칭 조합", "고유 적용 건", "수량 NMAE · 증분 0 → 모델", "수량 개선율",
                       "이익 NMAE · 증분 0 → 모델", "이익 개선율"], summaries, "후속 기간 혜택별 증분 복원 오차")
    rates = table(["채널", "등록 조건", "조합", "적용 / 대조", "수량 증분 예측 / 실측(개)", "수량 MAE(개)",
                   "이익 증분 예측 / 실측(원)", "이익 MAE(원)"], rate_rows, "후속 기간 채널·요율별 증분 예측과 매칭 실측")
    n_regimes = len(estimates_by_channel)
    n_supported = sum(bool(r["cells"]) for r in estimates_by_channel)
    n_cells = sum(r["cells"] for r in estimates_by_channel)
    controls = {(r["channel"], c.get("BD_PRGM_ID"), c["DATE"], c["MGROUP"])
                for r in estimates_by_channel for block in r["all_cells"] for c in block["control_rows"]}
    n_applied = sum(r["matched_treated"] for r in estimates_by_channel)
    coverage_rows = []
    for ch in ("LIVE", "ONETV", "EC", "ETV"):
        rows = [r for r in estimates_by_channel if r["channel"] == ch]
        coverage_rows.append([ch, f"{sum(bool(r['cells']) for r in rows)} / {len(rows)}", sum(r["cells"] for r in rows),
                              sum(r["matched_treated"] for r in rows), sum(key[0] == ch for key in controls)])
    coverage = table(["채널", "평가 가능 / 집행 설정", "요율별 매칭 조합", "고유 적용 건", "고유 미등록 건"],
                     coverage_rows, "후속 기간 채널별 매칭 표본")

    stable = set(demo["stability_top10"])
    selected = max((p for p in demo["plans"] if p["broadcast_id"] in stable),
                   key=lambda p: p["factual"]["delta_profit_krw"])
    plan_id = selected["broadcast_id"]
    control = selected["matched_controls"][0]
    f = selected["factual"]
    if len(selected["matched_controls"]) != 1:
        raise ValueError("The worked example needs one paired historical control")
    baseline = next(s for s in selected["scenarios"] if s["code"] == "none")
    plan_rows = []
    for name, unit, digits in (("총주문상품수량(개)", "units", 2), ("공헌이익(원)", "profit_krw", 0)):
        gap = f[f"observed_delta_{unit}"]
        effect = f[f"delta_{unit}"]
        plan_rows.append([name, f'{f[f"predicted_{unit}"]:,.{digits}f}', f'{baseline[f"predicted_{unit}"]:,.{digits}f}',
                          f"{effect:+,.{digits}f}", f'{f[f"actual_{unit}"]:,}', f'{control[f"actual_{unit}"]:,}',
                          f"{gap:+,.{digits}f}", f"{abs(effect - gap):,.{digits}f}"])
    example = table(["목표", "등록안 예측", "미등록안 예측", "예측 증분", "등록 회차 실적", "대조 회차 실적", "실측 차이", "증분 절대오차"],
                    plan_rows, "선택한 TV 기획의 예측 수준·증분과 실측 대조")
    best_fit = min(archive["cards"], key=lambda c: c["factual_joint_error_pct"])
    best_plan = best_fit["plan"]
    best_effect = best_fit["match"]["outcomes"]["profit"]
    by_tv = sorted((p for p in demo["plans"] if p["broadcast_id"] in stable), key=lambda p: p["stability_rank"])
    roster = table(["안정 순위", "콘텐츠", "방송 ID", "상품", "정규화 변동폭", "원안 이익 증분(원)"],
                   [[p["stability_rank"], p["channel"], p["broadcast_id"], p["product"], f'{p["variation"]["score_pct"]:.2f}%',
                     f'{p["factual"]["delta_profit_krw"]:+,.0f}'] for p in by_tv], "안정성 기준으로 선정한 방송 열 건")

    return f"""<section id="effects"><h2>프로모션의 예상 증분을 실제 집행 기록과 비교하기</h2>
<p>1단계가 “이 조건에서 얼마나 팔릴까?”를 다뤘다면, 2단계에서는 “같은 기획에 혜택을 얹으면 얼마나 달라질까?”를 묻는다.
실제 집행한 안은 한 가지다. 대조 회차를 찾는 이유는 집행하지 않은 안의 실적을 직접 볼 수 없기 때문이다.</p>
<h3>비교 목적에 따라 다른 대조군</h3>
<ul><li><b>운영상 프로모션 O/X.</b> TV의 적용군은 쿠폰·적립·사은품 등록 또는 카드할인액이 양수인 방송이다.
대조군은 등록행사가 없고 실현 카드할인액이 0원인 방송이다. 무이자 수수료만 발생하면 대조군에 남는다. EC·ETV에서는 등록행사 유무를 비교한다.</li>
<li><b>등록 혜택의 유형·요율 효과.</b> 해당 혜택을 등록한 방송·판매일을 등록행사 미등록군과 비교한다.
두 집단 모두 실현 카드할인을 허용한다. TV의 카드단독 효과는 등록행사 없는 방송에 한해 카드할인 실현 여부로 별도 집계한다.</li></ul>
<p><b>일치시킨 조건.</b> TV는 같은 SKU·채널·시작 시각대(시간 단위)·예정 길이·생재방·연도분기에서 양쪽 집단을 찾는다.
인터넷은 같은 채널·중분류·요일·연도분기에서 판매일을 비교한다. TV 판매예상수량은 한 기획안의 ON/OFF 예측에서 고정되며, 서로 다른 회차의 매칭 조건에는 들어가지 않는다.</p>
<h3>전체 기간의 관측 평균 차이</h3>
<p>{period[0]}~{period[1]}에 매칭된 조합별로 적용군 실적 평균에서 대조군 실적 평균을 뺀 뒤 적용 건수로 가중했다.
아래 수치는 매칭된 적용 방송 한 회 또는 중분류 판매일 한 건당 순수량·공헌이익 차이(ATT 추정치)다. 온라인에서는 완료 주문의 표본 순수량과 취소·반품을 포함한 전체 주문 표본의 공헌이익을 쓴다.</p>
{primary}
<p>매칭률의 분모는 해당 비교에 적격인 적용 행 전체다. TV 이익 구간은 SKU 묶음을 3,000회 복원추출한 95% 구간이고, 인터넷 이익 구간은 분기를 하나씩 제외했을 때의 최솟값과 최댓값이다.
같은 조건 안에서도 MD의 재고·수요 판단이 혜택 배정과 판매에 함께 작용하면 이 차이에는 선택 편향이 남는다.</p>
<details><summary>전체 기간의 채널·혜택 비교 {len(estimates)}개</summary>{full}</details>
<h3>후속 기간의 예측 증분 검증</h3>
<p>{replay["period"][0]}~{replay["period"][1]}에 실제 집행된 즉시할인 5·7·10·12·15%, 구매적립 3·5·7%, 사은품 등록을 평가했다.
같은 콘텐츠의 기획 입력 X를 고정해 <b>예측(X, 등록안) − 예측(X, 미등록안)</b>을 구한다. 이 값을 후속 조합 안에서 평균한 뒤
<b>같은 기간의 적용군 실적 평균 − 미등록군 실적 평균</b>과 대조한다. TV의 검증 수량은 1단계가 예측하는 총주문상품수량, 인터넷은 표본 순상품수량이다.</p>
<p>기존 설계도의 G는 위의 전체 기간 평균 차이, H는 후속 기간의 매칭 실측 차이였다. 실제 증분 오차를 계산할 때 참조한 값은 H다.
사례별 예측 오차에는 두 집단의 기획 조건이 완전히 같지 않은 데서 오는 차이도 반영된다.</p>
<p><strong>{n_regimes}개 채널×설정 중 {n_supported}개</strong>에 실제 대조군이 있었다. 고유 적용 {n_applied:,}건과 대조 {len(controls):,}건에서 요율별 매칭 조합 {n_cells:,}개를 구성했다.
같은 미등록 회차·판매일이 서로 다른 혜택의 대조로 재사용될 수 있다.</p>
{coverage}{aggregate}
<p>모든 조합의 오차를 같은 분모·가중치로 비교한다. 조합별 증분 절대오차를 해당 조합 양 군의 1단계 학습 실적 규모 평균으로 나누고 적용 건수로 가중한다.
기준선은 “혜택의 증분은 0”이라는 예측이다. 구매적립의 이익 개선율은 음수로, 기준선보다 오차가 컸다.
TV는 채널·설정당 0~2개 조합만 관측돼 요율별 결과가 개별 회차에 민감하다.</p>
<details><summary>후속 기간 채널×요율별 예측값·실측값·MAE {n_regimes}개</summary>{rates}</details>
<p>이와 별개로 전체 프로모션 O/X 및 5% 쿠폰은 학습기간 채널·중분류의 과거 평균 효과를 고정한 후 후속 매칭 실측과 대조했다.
카드 제시 요율·미관측 중간 요율·혜택의 동시 제공에 대한 복원 오차는 이 후속 다중혜택 검증에서 측정되지 않았다.</p>
<p class="sources"><a href="stage2_content_att.json">전체 기간 매칭 효과</a> · <a href="stage2_multi_offer_replay.json">후속 조합·예측·실측 원장</a> · <a href="stage2_historical_att.json">과거 평균 효과의 후속 적용</a></p></section>
<section id="replay"><h2>과거 기획안 복원과 시연 표본 선정</h2>
<p><b>실적을 잘 맞힌 사례.</b> 비교 가능한 적용 {n_applied:,}건에서 실제 집행안의 수량·공헌이익 절대오차를 각각 학습기간 품목 규모로 나눈 뒤 같은 비중으로 평균했다.
채널×혜택 유형마다 오차가 가장 작은 {len(archive["cards"])}건을 예시로 남겼다. 이 중 {escape(best_plan["date"])} {escape(best_plan["channel"])} {escape(best_plan["category"])}의
종합오차는 {best_fit["factual_joint_error_pct"]:.2f}%였다. 같은 사례의 이익 증분은 예측 {best_effect["predicted_increment"]:+,.0f}원, 매칭 실측 {best_effect["observed_difference"]:+,.0f}원이었다.
실적을 보고 선정한 최솟값이므로 전체 모델의 정확도를 판단할 때는 위의 전 조합 오차를 사용한다.</p>
<p><b>조건을 바꿔 보여줄 사례.</b> 후속 기간에 대조 회차와 원본 매출목표가 있는 TV 집행안 {demo["counts"]["eligible_matched_tv_plans"]}개 각각에
공통 {len(demo["grid"])}개 조건(미등록·쿠폰 5개 요율·적립 3개 요율·사은품)을 넣었다.
수량과 이익 각각의 예측 최댓값−최솟값을 학습 품목 규모로 나눈 비율을 50%씩 합쳐, 낮은 순서로 {len(stable)}개 방송과 각 대조 회차를 선정했다.
계산된 값은 조건 변경에 대한 예측 민감도다. 같은 매칭 조건에서 공통 설정 모두를 실제 관측한 방송은 {demo["counts"]["full_grid_observed_plans"]}개였다.</p>
<details><summary>선정된 TV 방송과 안정 순위 {len(stable)}건</summary>{roster}</details>
<h3>예시 · {escape(selected["channel"])} {escape(selected["product"])} 방송 {plan_id}</h3>
<p>안정성 상위 {len(stable)}건에서 실제 등록안의 예상 이익 증분이 가장 큰 방송이다. 방송일 {escape(selected["starts_at"][:10])}, 기준가 {selected["base_price_krw"]:,}원,
판매예상수량 {selected["planned_units"]}개, 매출목표 {selected["original_goal_krw"]:,}원이다. 당시에는 {f["rate_pct"]}% 쿠폰({escape(f["coupon_class"])}, 상한 {f["cap_krw"]:,}원)을 등록했다.</p>
{example}
<p>선택안·미등록안 예측은 이 방송의 판매예상수량 {selected["planned_units"]}개를 그대로 쓴다.
실측 차이의 대조 방송 {control["broadcast_id"]}는 같은 SKU와 편성 조건으로 실제 집행됐고, 당시 판매예상수량은 {control["planned_units"]}개였다.
쿠폰 구분이나 상한을 바꾸면 다른 기획 조건이 된다.</p>
<p class="sources"><a href="stage2_planning_cards.json">채널·혜택별 실적 복원 기획안</a> · <a href="stage2_dashboard_demo_cases.json">방송별 시나리오와 안정성 순위</a></p></section>"""
