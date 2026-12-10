"""Render broadcast comparison design and precision diagnostics for the EDA report."""

from html import escape


ARMS = {"gift": "사은품", "coupon": "즉시할인 쿠폰", "points": "구매 적립"}
DESIGNS = {
    "product_channel": "같은 상품·채널",
    "product_channel_duration_live": "＋ 방송 길이·생방송 여부",
    "product_channel_hour_duration_live": "＋ 방송 시작 시",
    "product_channel_hour_duration_live_quarter": "＋ 같은 연도·분기",
}


def n(value):
    return format(value, ",d")


def pct(value):
    return format(value, ".1%")


def table(headers, rows):
    headings = "".join(f'<th scope="col">{escape(str(label))}</th>' for label in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f'<div class="tablewrap"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def support_table(index, arm):
    rows = []
    for design, label in DESIGNS.items():
        row = index[arm, design, 1]
        rows.append([label, n(row["products"]), n(row["product_channels"]), n(row["benefit_episodes"]),
                     n(row["reference_episodes"]), pct(row["benefit_retention"])])
    return table(["누적 일치 조건", "고유 상품", "상품×채널", "행사 회차", "등록 없음 회차", "전체 행사 중 남는 비율"], rows)


def offer_slice(d, index, arm):
    shared = index[arm, "product_channel", 1]
    repeated = index[arm, "product_channel", 5]
    week = index[arm, "product_channel_week", 1]
    categories = [r for r in d["selection_by_category_channel"] if r["benefit"] == arm]
    sorted_categories = sorted(categories, key=lambda r: (-r["hour_duration_live_both"], -r["matched_exposed"],
                                                           r["CHANNEL"], r["CATEGORY_NM"]))
    threshold_rows = []
    for threshold in (1, 2, 3, 5, 10):
        r = index[arm, "product_channel", threshold]
        threshold_rows.append([f"각 {threshold}회 이상", n(r["products"]), n(r["product_channels"]),
                               n(r["benefit_episodes"]), n(r["reference_episodes"])])
    category_rows = [[r["CATEGORY_NM"], r["CHANNEL"], n(r["both"]), n(r["hour_duration_live_both"]),
                      n(r["matched_exposed"]), n(r["matched_reference"])] for r in sorted_categories]
    examples = [r for r in d["example_product_channels"] if r["benefit"] == arm]
    example_rows = [[r["GOODS_CODE"], r["CATEGORY_NM"], r["CHANNEL"], n(r["matched_exposed"]),
                     n(r["matched_reference"])] for r in examples]
    return (
        support_table(index, arm)
        + '<p class="note">각 조건을 만족하는 셀에 행사·등록 없음이 각각 1회 이상 있어야 집계한다. '
        '시작 시는 시각의 정수 부분이 같다는 뜻이다. 한 상품이 두 채널에 모두 등장할 수 있다.</p>'
        + f'<p>같은 상품·채널에서 각각 1회 이상인 조합은 <strong>{n(shared["product_channels"])}개</strong>, '
        f'각각 5회 이상인 조합은 <strong>{n(repeated["product_channels"])}개</strong>다. '
        f'시기만 별도로 맞춰 같은 달력 주까지 제한하면 {n(week["product_channels"])}개 조합, '
        f'행사 {n(week["benefit_episodes"])}회·등록 없음 {n(week["reference_episodes"])}회가 남는다.</p>'
        + '<details><summary>반복 횟수 기준을 바꾼 결과</summary>'
        + table(["같은 상품·채널의 양쪽 최소 회차", "고유 상품", "상품×채널", "행사 회차", "등록 없음 회차"], threshold_rows)
        + '</details><details><summary>상품군·채널별 비교 범위와 사례 상품</summary>'
        + '<p>같은 상품·채널에서 시작 시, 방송 길이, 생방송 여부까지 일치시켰을 때 양쪽이 관측되는 상품 수 순이다. '
        '사례 상품은 이 조건에서 두 집단 중 작은 쪽 회차 수가 많은 상품이다.</p>'
        + table(["상품군", "채널", "양쪽 이력 상품", "편성까지 맞춘 상품", "행사 회차", "등록 없음 회차"], category_rows)
        + table(["예시 상품 코드", "상품군", "채널", "행사 회차", "등록 없음 회차"], example_rows) + '</details>'
    )


def share_table(d, column, first_label, levels=None, labels=None):
    grouped = d["distributions"][column]
    shares = {(r[column], r["registered_benefit"]): r["share_within_benefit"] for r in grouped}
    if levels is None:
        levels = sorted({r[column] for r in grouped})
    labels = labels or {}
    return table(
        [first_label, "등록 없음", *ARMS.values()],
        [[labels.get(level, level), *[pct(shares.get((level, arm), 0)) for arm in ["none", *ARMS]]]
         for level in levels],
    )


def render_design(d: dict) -> str:
    index = {(r["benefit"], r["design"], r["min_each"]): r for r in d["overlap"]}
    strict_gift = index["gift", "product_channel_hour_duration_live", 1]
    category = next(r for r in d["selection_by_category_channel"] if r["benefit"] == "gift")
    base_gift = index["gift", "product_channel", 1]
    q_gift = index["gift", "product_channel_hour_duration_live_quarter", 1]
    coverage = d["pair_coverage"]
    overlap = [
        '<section id="overlap"><h2>3단계 · 같은 상품에서 비교 가능한 방송은 몇 회인가?</h2>',
        f'<p>사은품 지정 회차와 등록 행사 없는 회차를 모두 가진 상품은 <strong>{n(base_gift["products"])}종</strong>이다. '
        f'방송 채널·길이·생방송 여부·시작 시까지 일치시키면 <strong>{n(strict_gift["products"])}종</strong>, '
        f'방송 연도·분기도 같아야 하면 <strong>{n(q_gift["products"])}종</strong>이 남는다.</p>',
        '<h3>사은품 지정과 등록 행사 없는 회차</h3>', offer_slice(d, index, "gift"),
        '<div class="callout"><strong>비교 대상을 고른다면</strong>'
        f'<p>사은품 회차와 비슷한 편성의 비교 회차를 모두 가진 상품이 가장 많은 조합은 '
        f'{escape(category["CHANNEL"])} {escape(category["CATEGORY_NM"])}이다. '
        f'{n(category["hour_duration_live_both"])}개 상품에서 사은품 {n(category["matched_exposed"])}회와 '
        f'등록 없음 {n(category["matched_reference"])}회를 비교 후보로 삼을 수 있다. '
        '실제 비교 때에는 같은 시작 시 안에서 기간·회차 배정 차이도 확인한다. 이 숫자는 비교 사례의 수를 나타낸다.</p></div>',
    ]
    for arm in ["coupon", "points"]:
        overlap.extend([f'<details><summary>{ARMS[arm]} 비교 범위 보기</summary>', offer_slice(d, index, arm), '</details>'])
    coverage_rows = [[f'{row["n_distinct_arms"]}종', n(row["pairs"])] for row in coverage["by_number_of_types"]]
    overlap.extend(['<details><summary>상품×채널마다 몇 가지 행사 유형이 있었나?</summary>',
                    table(["관측된 등록 유형 수 (등록 없음 포함)", "상품×채널 수"], coverage_rows),
                    f'<p>등록 행사 없는 방송만 관측된 조합은 {n(coverage["pairs_only_observed_in"]["none"])}개, '
                    f'회차 자체가 하나뿐인 조합은 {n(coverage["one_episode_pairs"])}개다. 두 수는 중복될 수 있다.</p></details></section>'])

    assign = {(r["benefit"], r["column"]): r for r in d["assignment_balance"]}
    duration = assign["gift", "duration_minutes"]
    early = next(r for r in d["distributions"]["daypart"] if r["registered_benefit"] == "none" and r["daypart"] == "00~06")
    five = next(r for r in d["distributions"]["duration_minutes"] if r["registered_benefit"] == "none" and r["duration_minutes"] == 5)
    dist = d["distributions"]
    balance = [
        '<section id="assignment"><h2>행사는 어떤 방송에 배정됐는가?</h2>',
        f'<p>등록 행사 없는 회차의 <strong>{pct(early["share_within_benefit"])}가 자정~오전 6시 전</strong>에 시작했고, '
        f'<strong>{pct(five["share_within_benefit"])}가 5분 방송</strong>이었다. '
        f'같은 상품·채널에 양쪽 이력이 있어도 평균 방송 길이는 사은품 회차 {duration["exposed_mean"]:.1f}분, '
        f'등록 행사 없는 회차 {duration["reference_mean"]:.1f}분이다. 전체 회차 평균을 그대로 비교하면 방송 기회의 차이가 섞인다.</p>',
        '<h3>행사 유형별 편성 분포</h3>',
        share_table(d, "daypart", "방송 시작 시간대"),
        share_table(d, "duration_minutes", "방송 길이", labels={r["duration_minutes"]: f'{r["duration_minutes"]:g}분' for r in dist["duration_minutes"]}),
        '<p class="note">분모는 각 등록 유형의 전체 회차다. 시간대의 시작은 포함하고 끝은 제외한다.</p>',
        '<details><summary>채널·생방송·상품군·가격·시즌 분포</summary>',
        share_table(d, "CHANNEL", "채널"), share_table(d, "LIVE_YN", "방송 형태", labels={"Y": "생방송", "N": "사전녹화·재방송"}),
        share_table(d, "CATEGORY_NM", "상품군"),
        share_table(d, "price_band", "상품 기준가", ["5만원 미만", "5만~10만원 미만", "10만~20만원 미만", "20만원 이상"]),
        share_table(d, "quarter", "방송 분기"),
        '</details><h3>회차 배정 당시의 차이</h3><p>각 행사의 비교는 해당 행사와 등록 없음이 모두 있는 상품·채널로 좁혔다. '
        '표준화 차이는 두 집단의 평균 차이를 집단 내 표준편차로 나눈 값이다. 값이 0에서 멀수록 그 변수의 평균 차이가 크다.</p>',
    ]
    names = {"BASE_PRICE": "기준가(원)", "duration_minutes": "방송 길이(분)", "start_hour": "시작 시(0~23)",
             "observed_airing_number": "관측 편성 차수", "previous_gap_days": "직전 방송 경과일", "previous_order_count": "직전 방송 총주문(건)"}
    for arm, label in ARMS.items():
        rows = []
        for var, var_label in names.items():
            row = assign[arm, var]
            smd = row["standardized_difference"]
            rows.append([var_label, f'{row["exposed_mean"]:,.1f}', f'{row["reference_mean"]:,.1f}',
                         f"{smd:+.2f}" if smd is not None else "미정",
                         n(row["exposed_valid"]), n(row["reference_valid"])])
        balance.extend([f'<details><summary>{label}와 등록 없음의 사전 변수 비교</summary>',
                        table(["변수", "행사 평균", "등록 없음 평균", "표준화 차이", "행사 유효 회차", "등록 없음 유효 회차"], rows),
                        '</details>'])
    transitions = {(r["previous_registered_benefit"], r["registered_benefit"]): r["episodes"] for r in d["history_transitions"]}
    order = ["none", *ARMS]
    arm_labels = {"none": "등록 없음", None: "이전 관측 없음", **ARMS}
    balance.extend(['<details><summary>같은 상품·채널의 직전 회차에서 이번 회차로의 행사 전환</summary>',
                    table(["직전 회차", *[arm_labels[x] for x in order]],
                          [[arm_labels[old], *[n(transitions.get((old, new), 0)) for new in order]] for old in [None, *order]]),
                    '</details><p class="note">직전 주문은 시점별 공개 지연을 알 수 있어야 실시간 예측에 쓸 수 있다. '
                    '쇼호스트, 사전 카드 제공 조건과 행사 결정 이유도 미관측이다.</p>'])
    precision = d["precision"]
    format_check = precision["registered_format_sensitivity"]
    precision_rows = [[f'{r["n_each"]}회', f'{r["mde_net_orders"]:.1f}건'] for r in precision["balanced_scenarios"]]
    balance.extend([
        '<h3>후속 실험은 몇 건의 차이를 구분할 수 있을까?</h3>',
        f'<p>첫 14일 동안 등록 행사 없는 방송을 반복한 상품×채널 {n(precision["repeated_pairs"])}개, '
        f'{n(precision["repeated_none_episodes"])}회에서 같은 상품·채널 내 순주문 표준편차는 '
        f'{precision["pooled_within_pair_sd_net_orders"]:.1f}건이었다. 모집단의 변동성이 이와 비슷하고 '
        '회차가 독립이라는 가정 아래 구분 가능한 평균 순주문 차이를 계산했다.</p>',
        table(["실험군·대조군 각각의 회차", "최소 검출 차이 (건/회차)"], precision_rows),
        f'<p>행사가 실제로 등록되는 길이인 40·60분 방송으로 좁히고 생방송 여부도 맞추면 '
        f'반복 셀 {n(format_check["repeated_cells"])}개, {n(format_check["repeated_none_episodes"])}회로 줄었다. '
        f'이때 각 50회에서 최소 검출 차이는 {format_check["n50_each_mde"]:.1f}건이다. 표본이 작아 설계에 민감하다.</p>',
        '<p class="note">양측 유의수준 5%, 검정력 80%, 두 집단의 분산이 같다는 정규근사다. '
        '상품·주 내 상관, 다중 비교, 배정 편향은 포함하지 않았다. 사전 계획의 카드 제공·무혜택·방송 후 7일 결과는 '
        '관측되지 않아 그 효과의 검정력을 이 표에서 읽을 수 없다.</p></section>',
    ])
    return "".join(overlap + balance)
