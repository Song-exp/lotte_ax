"""Explain the current dashboard using the same forecast and comparison as its renderer."""

from decimal import Decimal, ROUND_HALF_UP


TOPICS = ("overview", "profit", "sales", "comparison", "benefits", "goal")


def won(value, signed=False):
    amount = Decimal(str(value)).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return f"{amount:+,}원" if signed and amount else f"{amount:,}원"


def explain_dashboard(result, topics, goal):
    plan, proposal, econ = result["plan"], result["proposal"], result["economics"]
    if "overview" in topics:
        topics = list(dict.fromkeys(["profit", "sales", "comparison", *[t for t in topics if t != "overview"]]))
    lines = []
    change = result["delta"]["profit_krw"]
    if proposal["coupon_pct"]:
        offer = f'즉시할인 {proposal["coupon_pct"]:g}%'
    elif proposal["points_pct"]:
        offer = f'구매적립 {proposal["points_pct"]:g}%'
    elif result["method"] == "gift_presence":
        offer = "사은품 제공"
    elif proposal["card_pct"]:
        offer = f'카드 청구할인 {proposal["card_pct"]:g}%'
    else:
        offer = "혜택 미적용"
    for topic in topics:
        if topic == "profit":
            base = won(result["baseline"]["profit_krw"])
            if change is None:
                lines.append(f'{offer}의 구매당 청구할인액은 {won(econ["card_discount_krw"])}입니다. 방송 공헌이익에 미치는 효과는 모델의 추정 범위 밖이어서 화면에 ‘집행 보류’로 표시됩니다.')
            elif offer == "혜택 미적용":
                lines.append(f'혜택을 끈 기본안의 예상 공헌이익은 {base}입니다. 현재 선택이 기본안과 같아서 예상 증분은 0원입니다.')
            else:
                decision = "진행 권장" if change > 0 else "미적용 권장"
                lines.append(f'{offer} 적용 시 예상 공헌이익은 {won(result["forecast"]["profit_krw"])}입니다. 같은 방송의 혜택 미적용 기준은 {base}이고, 예상 차이는 {won(change, True)}입니다. 이 차이를 기준으로 화면에 ‘{decision}’을 표시합니다.')
        elif topic == "sales":
            sales = result["forecast"]["gross_order_value_krw"]
            if sales is None:
                lines.append("카드 청구할인은 예상 주문수량이 없어 예상 매출액도 미추정으로 표시합니다.")
            else:
                lines.append(f'예상 매출액 {won(sales)}은 방송 판매가 {won(plan["price_krw"])}에 모델의 예상 총주문수량을 곱한 금액입니다. 쿠폰 차감과 취소·반품 정산 전 기준입니다.')
        elif topic == "comparison":
            pair = result["comparable"]
            if pair:
                kind = "당시 집행안" if pair["match_kind"] == "exact" else "유사 사례"
                observed = won(pair["observed_delta"]["profit_krw"], True)
                lines.append(f'그래프의 ‘{kind} (실측)’ {observed}은 {pair["product"]}의 {pair["offer_label"]} 집행 방송({pair["broadcast_id"]})과 대조 방송({pair["control_id"]})의 정산 공헌이익 차이입니다. 현재 선택의 예상 증분은 같은 방송에서 혜택만 바꿔 계산하므로 두 막대의 비교 기준이 다릅니다.')
            else:
                lines.append("현재 설정과 비교할 실제 집행·대조 방송 쌍이 없어 그래프에 ‘비교 사례 없음’으로 표시됩니다.")
        elif topic == "benefits":
            face = econ["total_face_benefit_krw"]
            detail = (f'즉시할인 {won(econ["coupon_krw"])}, 구매적립 {won(econ["points_krw"])}, '
                      f'카드 청구할인 {won(econ["card_discount_krw"])}')
            gift = econ["gift_value_krw"]
            detail += "이며 사은품 가액은 미지정입니다." if gift is None else f', 사은품 표시가 {won(gift)}입니다.'
            total = "가액 미지정" if face is None else won(face)
            lines.append(f'상품 한 개 기준가는 {won(econ["price_krw"])}이고 청구할인까지 반영한 결제 부담은 {won(econ["cash_pay_krw"])}입니다. 혜택 구성은 {detail} 화면의 총 액면 혜택은 {total}이며 적립·사은품도 포함합니다.')
        elif topic == "goal":
            actual = plan["actual_net_sales_krw"]
            line = f'원본 기획의 매출목표는 {won(plan["target_net_sales_krw"])}입니다.'
            if actual is not None and goal:
                ratio = (Decimal(actual) * 100 / Decimal(goal)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                line += f' 당시 순매출 {won(actual)}을 화면에 입력한 목표 {won(goal)}으로 나눈 사후 달성률이 {ratio:,.2f}%입니다. 목표를 바꾸면 이 비율이 달라지고 방송의 예상 공헌이익은 그대로입니다.'
            elif actual is not None:
                line += f' 당시 순매출은 {won(actual)}입니다. 목표액을 입력하면 사후 달성률을 확인할 수 있습니다.'
            lines.append(line)
    return "\n\n".join(lines)
