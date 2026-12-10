"""Price one eligible purchase and define the four proposal controls for the TV demo."""

from decimal import Decimal, ROUND_DOWN
import math
from numbers import Integral


def won(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def benefit_amount(basis, rate_pct, cap):
    rate = Decimal(str(rate_pct))
    if not rate.is_finite() or not 0 <= rate <= 100:
        raise ValueError("The percentage must be finite and between 0 and 100")
    amount = int((basis * rate / 100).to_integral_value(rounding=ROUND_DOWN))
    return amount if cap is None else min(amount, won(cap, "cap_krw"))


def basket_benefit(list_price_krw, *, sale_price_krw=None,
                   coupon_pct=0, coupon_cap_krw=None,
                   card_pct=0, card_basis="after_coupon", card_cap_krw=None,
                   points_pct=0, points_basis="after_coupon", points_cap_krw=None,
                   gift_unit_value_krw=0, gift_quantity=0, stackable=False,
                   displayed_offer_pct=None, half_price_wording=None):
    """One eligible purchase of one item, in won and percentage points.

    Supply only the terms available to this buyer. A combined offer requires
    explicit stackability. The points and gift describe face value at delivery,
    not a reduction in the customer's cash payment. Record actual display and
    whether a half-price statement was shown separately from calculated values.
    """
    reference = won(list_price_krw, "list_price_krw")
    price = reference if sale_price_krw is None else won(sale_price_krw, "sale_price_krw")
    if reference == 0 or price == 0:
        raise ValueError("Both reference and selling prices must be positive")
    if displayed_offer_pct is not None:
        displayed = Decimal(str(displayed_offer_pct))
        if not displayed.is_finite() or displayed < 0:
            raise ValueError("A displayed percentage must be finite and non-negative")
        displayed_offer_pct = float(displayed)
    if half_price_wording is not None and not isinstance(half_price_wording, bool):
        raise ValueError("half_price_wording must be True, False, or None if unknown")
    if not isinstance(stackable, bool):
        raise ValueError("stackable must be True or False")
    gift = won(gift_unit_value_krw, "gift_unit_value_krw") * won(gift_quantity, "gift_quantity")
    coupon = benefit_amount(price, coupon_pct, coupon_cap_krw)
    charge = price - coupon
    bases = {"sale_price": price, "after_coupon": charge}
    if card_basis not in bases:
        raise ValueError("card_basis must be sale_price or after_coupon")
    card = benefit_amount(bases[card_basis], card_pct, card_cap_krw)
    if card > charge:
        raise ValueError("The card discount exceeds the amount charged")
    bases["after_card"] = charge - card
    if points_basis not in bases:
        raise ValueError("points_basis must be sale_price, after_coupon, or after_card")
    points = benefit_amount(bases[points_basis], points_pct, points_cap_krw)
    if sum(value > 0 for value in (coupon, card, points, gift)) > 1 and not stackable:
        raise ValueError("Multiple benefits require confirmed stackability")
    cash_saving = reference - charge + card
    total = cash_saving + points + gift
    cash_pct = 100 * cash_saving / reference
    face_pct = 100 * total / reference
    return {
        "reference_krw": reference, "sale_before_offers_krw": price, "markdown_krw": reference - price,
        "coupon_krw": coupon, "charged_after_coupon_krw": charge, "card_basis_krw": bases[card_basis],
        "card_krw": card, "cash_after_statement_credit_krw": charge - card,
        "points_basis_krw": bases[points_basis], "future_points_face_krw": points,
        "gift_face_krw": gift, "cash_saving_pct": cash_pct, "cash_remaining_pct": 100 - cash_pct,
        "total_face_equivalent_krw": total, "total_face_equivalent_pct": face_pct,
        "face_remaining_pct": 100 - face_pct,
        "reference_less_face_value_krw": reference - total,
        "cash_half_price_reached": 2 * cash_saving >= reference,
        "face_equivalent_half_reached": 2 * total >= reference,
        "displayed_offer_pct": displayed_offer_pct, "half_price_wording": half_price_wording,
        "cash_minus_50_pp": cash_pct - 50, "face_minus_50_pp": face_pct - 50,
        "displayed_minus_50_pp": None if displayed_offer_pct is None else displayed_offer_pct - 50,
    }


LIMITS = {"coupon_pct": 15, "points_pct": 7, "gift_value_krw": 7000, "card_pct": 10}
MIN_ACTIVE = {"coupon_pct": 5, "points_pct": 3, "gift_value_krw": 1000, "card_pct": 7}


def grid_code(benefit, rate):
    return benefit + str(int(rate)) if rate == int(rate) else None


def validate_proposal(raw):
    if not isinstance(raw, dict) or set(raw) - {"terms_basis"} != set(LIMITS):
        raise ValueError("즉시할인율, 적립률, 사은품 제안가, 카드할인율을 각각 입력해 주세요.")
    basis = raw.get("terms_basis", "standard")
    if basis not in ("standard", "factual"):
        raise ValueError("혜택 기준은 standard 또는 factual이어야 합니다.")
    proposal = {"terms_basis": basis}
    for field, maximum in LIMITS.items():
        value = raw[field]
        if type(value) not in (int, float) or not 0 <= value <= maximum or not math.isfinite(value):
            raise ValueError(f"{field} 값은 0~{maximum} 범위의 수치여야 합니다.")
        if 0 < value < MIN_ACTIVE[field]:
            raise ValueError(f"{field} 적용 범위는 {MIN_ACTIVE[field]}~{maximum}입니다. 미적용은 0입니다.")
        if field == "gift_value_krw" and int(value) != value:
            raise ValueError("사은품 제안가는 원 단위 정수로 입력해 주세요.")
        proposal[field] = int(value) if field == "gift_value_krw" else value
    if sum(proposal[field] > 0 for field in LIMITS) > 1:
        raise ValueError("한 번에 하나의 프로모션만 선택할 수 있습니다.")
    return proposal


def preset_proposal(code, plan):
    selected = plan["actual_offer"] if code == "factual" else code
    proposal = {k: 0 for k in LIMITS}
    proposal["terms_basis"] = "factual" if code == "factual" else "standard"
    if selected.startswith("coupon"):
        proposal["coupon_pct"] = float(selected.removeprefix("coupon"))
    elif selected.startswith("points"):
        proposal["points_pct"] = float(selected.removeprefix("points"))
    elif selected == "gift":
        # The generic gift preset specifies presence without a face value.
        proposal["gift_value_krw"] = plan.get("gift_value_krw") if code == "factual" else None
    return proposal


def unit_economics(price, proposal, terms):
    gift = proposal["gift_value_krw"]
    basket = basket_benefit(price, coupon_pct=proposal["coupon_pct"], coupon_cap_krw=terms["coupon"]["cap_krw"],
                            points_pct=proposal["points_pct"], points_cap_krw=terms["points"]["cap_krw"],
                            card_pct=proposal["card_pct"], gift_unit_value_krw=gift or 0,
                            gift_quantity=int(bool(gift)), stackable=True)
    return dict(price_krw=price, coupon_krw=basket["coupon_krw"], points_krw=basket["future_points_face_krw"],
                gift_value_krw=gift, card_discount_krw=basket["card_krw"],
                cash_pay_krw=basket["cash_after_statement_credit_krw"],
                total_face_benefit_krw=basket["total_face_equivalent_krw"] if gift is not None else None,
                face_benefit_pct=basket["total_face_equivalent_pct"] if gift is not None else None,
                coupon_class=terms["coupon"]["coupon_class"], coupon_cap_krw=terms["coupon"]["cap_krw"],
                points_cap_krw=terms["points"]["cap_krw"])


