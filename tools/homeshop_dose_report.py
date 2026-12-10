"""Render the held-out rate comparison and broadcast scenario in the Phase 1 EDA."""

from homeshop_card_rate_support import run as card_rate_support
from homeshop_dose_regression import BLIND_BOOST, fit_study
from homeshop_domain_design import render_domain_design
from homeshop_paired_scenarios import score_pair


METHODS = {
    "blind_ridge": "요율 없는 릿지",
    "endpoint_ridge": "인접 요율 보간 · 릿지",
    "continuous_ridge": "연속 요율 릿지",
    "boost_interp": "인접 요율 보간 · 부스팅",
    BLIND_BOOST: "요율 없는 부스팅¹",
}
ARMS = {"coupon": "쿠폰", "points": "적립"}


def accuracy_tables(result, table):
    summary, by_rate, choices = [], [], {}
    for period, period_name in [("development", "개발"), ("final", "최종")]:
        for arm, arm_name in ARMS.items():
            for method, name in METHODS.items():
                rows = [r for r in result["validation"] if
                        (r["period"], r["arm"], r["method"]) == (period, arm, method)]
                n = sum(r["n_test"] for r in rows)
                averages = [sum(r[field] * r["n_test"] for r in rows) / n
                            for field in ("net_mae", "profit_mae", "net_bias", "profit_bias")]
                summary.append([period_name, arm_name, name, f"{n:,}", f"{averages[0]:.2f}",
                                f"{averages[1]:,.0f}", f"{averages[2]:+.2f}", f"{averages[3]:+,.0f}"])
                if period != "final":
                    continue
                choices[arm, method] = (n, *averages)
                for row in rows:
                    by_rate.append([arm_name, f'{row["held_rate"]:g}%', name, f'{row["n_train"]:,}',
                                    row["n_test"], f'{row["net_mae"]:.2f}', f'{row["profit_mae"]:,.0f}'])
    metrics = table(["기간", "혜택", "모델", "평가 방송", "순주문 MAE(건)", "이익 MAE(원)",
                     "순주문 편향(건)", "이익 편향(원)"], summary, "개발·최종 기간별 회차당 평균 예측 오차")
    details = table(["혜택", "숨긴 요율", "모델", "학습 방송", "평가 방송", "순주문 MAE(건)", "이익 MAE(원)"],
                    by_rate, "최종 기간에 학습에서 제외한 요율별 결과")
    selected_rows = []
    for arm, targets in result["selected"].items():
        net, profit = choices[arm, targets["net"]], choices[arm, targets["profit"]]
        selected_rows.append([ARMS[arm], net[0], METHODS[targets["net"]], f"{net[1]:.2f}",
                              METHODS[targets["profit"]], f"{profit[2]:,.0f}"])
    winners = table(["혜택", "최종 방송", "순주문 모델", "순주문 MAE(건)", "공헌이익 모델", "이익 MAE(원)"],
                    selected_rows, "개발 기간에 선택한 모델의 최종 기간 오차")
    return winners, metrics, details


def render_scenario(result, zero, table):
    example = result["example"]
    x, counts = example["inputs"], example["local_training_counts"]["product_channel"]
    values = []
    for key, label in [("t0", "기본안 · 쿠폰 7%"), ("t1", "제안안 · 쿠폰 8%"), ("delta", "제안 − 기본")]:
        score = example[key]
        values.append([label, f'{score["net"]:+,.2f}' if key == "delta" else f'{score["net"]:,.2f}',
                       f'{score["profit"]:+,.0f}' if key == "delta" else f'{score["profit"]:,.0f}'])
    comparison = table(["같은 방송의 안", "예상 순주문(건)", "예상 공헌이익(원)"], values, "같은 방송에 두 쿠폰 요율을 적용한 예측")
    forecast = zero["broad_cohort_forecast"]
    split = forecast["decomposition"]
    scores = [(forecast["baseline"], "무프로모션 · 대조안"), (split["anchor_forecast"], "쿠폰 7% · 기존안"),
              (forecast["proposal"], "쿠폰 8% · 제안안"), (forecast["delta"], "무프로모션 → 8% 차이"),
              (split["offered_anchor_to_proposal"], "7% → 8% 차이")]
    comparison_zero = table(["같은 방송의 안", "예상 순주문(건)", "예상 공헌이익(원)"],
                            [[label, f'{score["net_orders"]:,.2f}', f'{score["contribution_profit_krw"]:,.0f}']
                             for score, label in scores], "세 안 모두 카드할인 실현 0원 집단에서 학습한 예측")
    return f"""<h3>같은 방송에서 쿠폰을 신설할 때와 증액할 때</h3>
<p>방송 {x['BD_PRGM_ID']} · {x['BD_START_DT'][:10]} · {x['CHANNEL']} {x['CATEGORY_NM']} ·
판매가 {x['BASE_PRICE']:,}원 · {x['COUPON_DIV_CODE']} 쿠폰 · 할인 상한 {x['MAX_DC_SAVU_AMT']:,}원입니다.
과거 학습기간에 같은 SKU·채널의 쿠폰 7% 방송은 {counts['7']}회, 10% 방송은 {counts['10']}회였습니다.
기획안을 비교할 때는 방송 조건을 한 번 구성하고, 요율만 바꾼 두 안에 개발 기간에서 선택한 모델을 적용합니다.</p>
<p><strong>무프로모션·쿠폰 7%·쿠폰 8%를 같은 카드 기준으로 비교합니다.</strong> 기존 대조군 정의에 따라 등록 행사 없음·카드할인 실현 0원인 과거 방송으로 기본안을 예측합니다.
두 쿠폰안은 모두 카드할인 실현 0원인 쿠폰 방송으로 다시 학습합니다. 해당 쿠폰 구분에서 0·7·10%를 모두 비교할 수 있는 과거 동일 상품·편성·분기 조합은
{zero['support']['historical_quarter_cells']}개입니다. 아래는 서로 다른 과거 집단의 모델이 같은 X에서 낸 예상치입니다.
카드 실현 0원은 방송 뒤 정산으로 확인한 조건입니다.</p>
{comparison_zero}
<details><summary>카드 사용에 제한을 두지 않으면 7%와 8%는 어떻게 비교되나요?</summary>
<p>동일한 방송의 쿠폰 7%와 8%를 실제 카드 사용 여부 전체를 포함한 등록 쿠폰 모델로 비교한 결과입니다.
위의 세 안과 다른 과거 집단을 대상으로 하므로 두 표의 증분을 합산할 수 없습니다.</p>{comparison}</details>
<p>각 안은 방송 한 건의 시나리오입니다. 공헌이익은 정산 공헌이익을 직접 학습한 예측값입니다.
미집행안 예측을 과거 대조·실험군 수에 더하지 않습니다. 현장 실험에서는 같은 SKU·편성에서 예측한 기본 수요가 비슷한 회차를 묶고,
묶음 안에서 기본안 유지와 제안 집행을 무작위로 배정합니다.</p>"""


def render_dose_validation(panel, directory, source, table):
    result, train, future, _ = fit_study(panel, all_rows=True)
    inputs = result["example"]["inputs"]
    case = future.filter(future["BD_PRGM_ID"] == inputs["BD_PRGM_ID"])
    zero = score_pair(train, case, "coupon", 0, 8, result["selected"]["coupon"],
                      coupon_division=inputs["COUPON_DIV_CODE"])
    winners, metrics, details = accuracy_tables(result, table)
    strict_validation = table(["카드할인 실현 0원 집단", "학습 방송", "평가 방송", "순주문 MAE(건)", "이익 MAE(원)"],
                              [[f'{ARMS[r["arm"]]} {r["held_rate"]:g}%' if r["arm"] in ARMS else "등록 행사 없음",
                                f'{r["n_train"]:,}', r["n_test"], f'{r["net_mae"]:.2f}', f'{r["profit_mae"]:,.0f}']
                               for r in result["strict_validation"]], "과거 대조군 정의를 적용한 집단별 미래 방송 오차")
    card = card_rate_support(directory=directory, source=source)
    strict = card["overlap"]["same_issuer_slot_quarter_offer_terms"]
    repeated = card["strict_with_at_least_two_positive_sample_orders_per_airing"]
    diagnostics = result["paired_final"]
    paired = table(["상품", "7% / 10% 방송 ID", "예측 순주문 차이(건)", "실제 두 방송 차이(건)",
                    "예측 이익 차이(원)", "실제 두 방송 차이(원)"],
                   [[d["sku"], f"{', '.join(map(str, d['baseline_broadcasts']))} / {', '.join(map(str, d['candidate_broadcasts']))}",
                     f"{d['net']['predicted_delta']:+.2f}", f"{d['net']['observed_delta']:+.2f}",
                     f"{d['profit']['predicted_delta']:+,.0f}", f"{d['profit']['observed_delta']:+,.0f}"]
                    for d in diagnostics["cells"]], "최종 기간 실제 쿠폰 10% 방송과 7% 방송의 차이")
    return f"""<section id="dose-validation"><h2>미관측 요율에서 어떤 예측모델이 잘 맞았나?</h2>
<p>등록 쿠폰 7·10·12%와 적립 5%를 하나씩 숨겨서 과거에 없던 요율처럼 다뤘습니다.
같은 혜택 유형의 나머지 요율로 학습한 뒤, 숨긴 요율을 실제 집행한 이후 방송에서 순주문과 정산 공헌이익을 대조했습니다.
유형·결과별로 개발 기간(2026년 5~7월 초)의 회차당 평균 절대오차(MAE)를 기준으로 모델을 선택하고, 2026년 8~10월의 성숙 방송에서 다시 평가했습니다.
각 학습 기준일보다 21일 이상 전에 끝난 방송의 결과만 사용했습니다. 입력은 채널·시작 시·요일·계절·예정 길이·상품군·기준가·특약·쿠폰 구분과
이전에 성숙한 미등록 방송의 SKU·채널별 실적입니다. 기획값 버전이 확인되지 않은 판매예상수량·목표액·예상전환율과 당회 실제 시청 노출은 이번 실험의 입력에서 제외했습니다.</p>
{winners}
<p>요율 없는 릿지는 편성 차이만 반영하는 비교 기준입니다. 연속 요율 릿지는 여러 관측 요율의 정보를 함께 사용합니다.
인접 요율 보간은 같은 X에서 양쪽 요율의 기대 실적을 구해 중간값을 계산합니다. 부스팅을 쓰면 상품·시간대·가격 등과 실적의 비선형 관계를 반영할 수 있습니다.</p>
<details><summary>개발·최종 기간의 모델별 평균 절대오차와 편향</summary>{metrics}</details>
<p class="note">편향은 예측 − 실적의 평균입니다. 오차의 단위는 방송당 건수와 원이며, 쿠폰 전체 오차는 숨긴 세 요율의 평가 방송 수로 가중했습니다.
¹ 요율 없는 부스팅은 부스팅의 성능이 요율 정보에서 오는지 확인하려고 선택 후 추가한 진단입니다.
한 회차에서 실측할 수 있는 실적은 집행안 하나입니다. 이 표가 검증한 것은 안별 실적 예측이며, 8%로 바꿨을 때의 순증 효과는 후속 실제 방송 비교에서 확인해야 합니다.</p>
<details><summary>혜택·요율별 평가 방송 수와 오차</summary>{details}</details>
<h3>무프로모션 대조군과 카드할인 실현 0원인 행사군에서의 오차</h3>
<p>실제 대조군은 요율 없는 부스팅으로 예측하고, 양수 요율은 위에서 선택한 모델을 카드할인 실현 0원 집단에서 다시 학습했습니다.
양수 요율별로 해당 요율을 학습에서 제외했습니다. 카드 실현 0원 집단은 전체 등록 집단과 방송당 실적 규모가 달라 두 표의 오차를 직접 비교하기 어렵습니다.</p>
{strict_validation}
{render_scenario(result, zero, table)}
<h3>실제 요율 차이를 설명했나?</h3>
<p>최종 기간에 동일 SKU·편성·분기·쿠폰 구분에서 7%와 10%를 모두 집행한 조합은 {diagnostics['n_cells']}개입니다.
7% 방송의 X를 그대로 두고 10%를 대입한 모델 예측 차이를 두 실제 방송의 차이와 대조했습니다.</p>
{paired}
<p>실제 두 방송에는 같은 요율로 방영해도 생겼을 수요 변동이 포함됩니다. 이 표본만으로 요율 효과의 크기나 방향을 판정할 수 없습니다.
8%의 증분을 검증하려면 비교 가능한 방송을 기본안 유지와 8% 제안에 미리 배정하고 실제 순주문·공헌이익을 비교합니다.</p>
<h3>카드에 같은 방식을 적용할 수 있는 범위</h3>
<p>선택된 카드의 실적용률을 기획 요율로 인정한 뒤, 완료 결제 표본에서 할인 카드사와 양수 요율이 하나씩 관측된 방송을 비교했습니다.
같은 카드사·SKU·편성·분기·등록 혜택 세부 조건에서 7%와 10%가 모두 관측된 조합은 {strict['shared_cells']}개(각 {strict['airings_7']}회·{strict['airings_10']}회)입니다.
이 중 {strict['airings_with_one_positive_order']}회는 할인된 주문 표본이 한 건입니다. 회차별로 할인 표본을 두 건 이상 요구하면 공통 조합은 {repeated['shared_cells']}개입니다.
쿠폰·적립 검증 결과를 카드에 전용할 근거가 부족합니다. 카드 8%는 약정 비용을 계산하고 수요 유지·손익분기 시나리오를 제시합니다.</p></section>""" + render_domain_design(panel, result["selected"], table)
