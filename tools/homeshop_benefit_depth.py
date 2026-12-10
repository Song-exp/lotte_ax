"""Calculate the value of an eligible offer and check support for the half-price hypothesis."""

import json
from pathlib import Path
import sys

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homeshop_runtime.proposal import basket_benefit, benefit_amount, won


def run(panel, source):
    """JSON-ready coverage for registered terms only, at one unit of product base price."""
    c = pl.col
    frame = panel.filter(c("EXPT_RUN_MTIME").is_in([40, 60]) & c("return_observed"))
    if frame.is_empty() or frame["BD_PRGM_ID"].n_unique() != len(frame):
        raise ValueError("Expected a non-empty panel with one row per broadcast")
    if not frame.select((c("BASE_PRICE") > 0).fill_null(False).all()).item():
        raise ValueError("Every broadcast needs a positive base price")
    catalog = pl.read_parquet(source / "data/gifts.parquet", columns=["PROL_GIFT_CODE", "OPRI"])
    designated = pl.read_parquet(source / "data/promotion_gifts.parquet", columns=["PROMO_CODE", "GIFT_CODE"])
    gift_terms = designated.join(catalog, left_on="GIFT_CODE", right_on="PROL_GIFT_CODE",
                                 how="left", validate="m:1")
    frame = frame.join(gift_terms, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
    arm = c("registered_benefit")
    # Raw registered rates on this panel are integer percentage points.
    is_rate = arm.is_in(["coupon", "points"])
    if not frame.select(arm.is_in(["none", "coupon", "points", "gift"]).fill_null(False).all()).item():
        raise ValueError("Unrecognized registered offer")
    if not frame.filter(is_rate).select(
        (c("DC_SAVU_RATE").is_between(0, 100) & (c("MAX_DC_SAVU_AMT") >= 0)).fill_null(False).all()
    ).item():
        raise ValueError("Missing or invalid registered rate or cap")
    if not frame.filter(arm == "gift").select((c("OPRI") >= 0).fill_null(False).all()).item():
        raise ValueError("A registered gift is missing its reference value")
    amount_before_cap = c("BASE_PRICE") * c("DC_SAVU_RATE") // 100
    amount = pl.when(is_rate).then(pl.min_horizontal(amount_before_cap, "MAX_DC_SAVU_AMT")).when(
        arm == "gift").then(c("OPRI")).otherwise(0)
    frame = frame.with_columns(benefit=amount, capped=is_rate & (amount_before_cap > c("MAX_DC_SAVU_AMT")))
    # Integer comparisons make the displayed half-open boundaries exact.
    numerator, denominator = c("benefit") * 100, c("BASE_PRICE")
    pct = numerator / denominator
    groups = {"all": frame, **{name: frame.filter(arm == name) for name in ("none", "coupon", "points", "gift")}}
    summary = {}
    for name, rows in groups.items():
        summary[name] = rows.select(
            pl.len().alias("episodes"), c("GOODS_CODE").n_unique().alias("products"),
            pct.min().alias("min_pct"), pct.median().alias("median_pct"), pct.max().alias("max_pct"),
            c("capped").sum().alias("cap_reduces_amount"),
            (numerator < 40 * denominator).sum().alias("under_40"),
            ((40 * denominator <= numerator) & (numerator < 50 * denominator)).sum().alias("40_to_under_50"),
            ((50 * denominator <= numerator) & (numerator < 60 * denominator)).sum().alias("50_to_under_60"),
            (numerator >= 60 * denominator).sum().alias("60_or_more"),
        ).row(0, named=True)
    threshold_support = []
    for threshold in (10, 20, 30, 50):
        boundary = threshold * denominator
        counts = frame.select(
            ((numerator >= boundary - denominator) & (numerator < boundary)).sum().alias("below"),
            (numerator == boundary).sum().alias("exact"),
            ((numerator > boundary) & (numerator <= boundary + denominator)).sum().alias("above"),
        ).row(0, named=True)
        threshold_support.append({"threshold": threshold, **counts})
    examples = {
        "20pct_coupon_then_10pct_card": basket_benefit(100_000, coupon_pct=20, card_pct=10, stackable=True),
        "same_cash_with_gift_22k": basket_benefit(
            100_000, coupon_pct=20, card_pct=10, gift_unit_value_krw=22_000, gift_quantity=1, stackable=True
        ),
        "cash_half_price": basket_benefit(100_000, coupon_pct=37.5, card_pct=20, stackable=True),
        "regular_price_120k_selling_price_100k": basket_benefit(
            120_000, sale_price_krw=100_000, coupon_pct=20, card_pct=10, stackable=True
        ),
    }
    return {
        "summary": summary, "examples": examples, "threshold_support": threshold_support,
        "scope": "21일 이상 추적한 40·60분 방송, 회차당 본품 1개·적격 고객을 가정한 등록 조건",
        "historical_assumptions": "상품 기준가를 할인 전 판매가와 참조가격으로 사용. 쿠폰·적립은 등록 상한과 "
                                  "요율 적용. 사은품은 지정 품목 1개의 제안가. 실제 고지한 정가·카드 제공 메뉴는 미확인.",
        "interpretation": "포인트·사은품은 액면가 기준 환산치. 지급 시기, 이용·회수 조건, 고객의 주관적 가치와 "
                          "회사 매입비용은 별도. 고객에게 표시된 문구와 실제 인지한 혜택은 관측되지 않음.",
        "model_status": "현행 요율 보간은 명목 등록 요율을 사용. 상한을 반영한 단위 혜택액과 실효율은 "
                        "별도 예측 검증 후보. 카드와 사은품을 합산한 반값 문턱은 기술통계와 기획안 산식에 반영.",
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basket-json", type=Path, help="한 고객이 함께 사용할 수 있는 기획 혜택 입력 파일")
    args = parser.parse_args()
    if args.basket_json:
        result = basket_benefit(**json.loads(args.basket_json.read_text(encoding="utf-8-sig")))
    else:
        from build_homeshop_stage1_eda import DATA, SOURCE, load_panel
        broadcast_panel, _ = load_panel(DATA, SOURCE)
        result = run(broadcast_panel, SOURCE)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
