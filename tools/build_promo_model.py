"""Promotion planning model for the dashboard: sales, costs and profit per benefit level and card company.

Scope: ONETV x 패션 broadcasts (the dashboard's demo product). All money in won.
  base       net sales / orders per viewer by start hour, broadcasts with no promotion and no card discount
  levels     per benefit level (none, coupon 5-15%, points 3-7%, gift), broadcasts with no card discount:
             sales/orders multiplier vs the hour base, and cost ratios to net sales
  cards      per card company, broadcasts where the order sample shows only that card discounted:
             extra sales multiplier on top of the benefit level, our share of the card discount per 1% rate
Writes dashboard/md-promo-site/dist/promo-model.js (window.PROMO_MODEL).
"""

import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터/data"
OUT = ROOT / "dashboard/md-promo-site/dist/promo-model.js"
CHANNEL, CATEGORY, HOUR = "ONETV", "패션", 20
MIN_BROADCASTS = 30


def read(name, cols):
    path = DATA / name
    return pl.read_parquet(path / "*.parquet" if path.is_dir() else path.with_suffix(".parquet"), columns=cols)


def broadcasts():
    frame = (read("broadcasts", ["BD_PRGM_ID", "BD_START_DT", "CHANNEL", "ELIGIBLE_PROMO_CODE", "VIEWER_CNT", "PSAL_GOAL_AMT"])
             .join(read("broadcast_products", ["BD_PRGM_ID", "GOODS_CODE"]), on="BD_PRGM_ID")
             .join(read("products", ["GOODS_CODE", "CATEGORY_NM"]), on="GOODS_CODE")
             .join(read("promotion_benefits", ["PROMO_CODE", "PROMO_TYPE_CODE", "DC_SAVU_RATE"]),
                   left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left")
             .join(read("broadcast_results", None), on="BD_PRGM_ID")
             .filter((pl.col("CHANNEL") == CHANNEL) & (pl.col("CATEGORY_NM") == CATEGORY))
             .with_columns(type=pl.col("PROMO_TYPE_CODE").fill_null("none"), rate_pct=pl.col("DC_SAVU_RATE").fill_null(0),
                           hour=pl.col("BD_START_DT").dt.hour(),
                           net=pl.col("ORDER_COUNT") - pl.col("CANCELLED_COUNT") - pl.col("RETURNED_COUNT"),
                           card=pl.col("CARD_RQT_DC_AMT") > 0))
    return frame


def card_of_broadcast():
    """Broadcast -> the single card company the order sample shows with a card discount."""
    orders = read("orders", ["ORD_NO", "BD_PRGM_ID"])
    pay = read("order_payments", ["ORD_NO", "CARD_BANK_NM", "CARD_DC_RATE"]).filter(pl.col("CARD_DC_RATE") > 0)
    per = (orders.join(pay, on="ORD_NO").group_by("BD_PRGM_ID")
           .agg(pl.col("CARD_BANK_NM").unique().alias("cards"), pl.col("CARD_DC_RATE").mean().alias("card_rate"),
                pl.col("CARD_DC_RATE").unique().alias("applied_rates")))
    return per.filter(pl.col("cards").list.len() == 1).with_columns(card_name=pl.col("cards").list.first()).drop("cards")


def main():
    frame = broadcasts()
    plain = frame.filter(~pl.col("card"))
    base = (plain.filter(pl.col("type") == "none").group_by("hour")
            .agg(sales_rate=pl.col("NET_SALE_AMT").sum() / pl.col("VIEWER_CNT").sum(),
                 order_rate=pl.col("net").sum() / pl.col("VIEWER_CNT").sum()))
    frame = frame.join(base, on="hour", how="left")
    ratio = lambda col: pl.col(col).sum() / pl.col("NET_SALE_AMT").sum()
    levels = (frame.filter(~pl.col("card")).group_by("type", "rate_pct")
              .agg(pl.len().alias("n"),
                   sales_mult=pl.col("NET_SALE_AMT").sum() / (pl.col("VIEWER_CNT") * pl.col("sales_rate")).sum(),
                   order_mult=pl.col("net").sum() / (pl.col("VIEWER_CNT") * pl.col("order_rate")).sum(),
                   fee_ratio=ratio("FEE_PSAL_AMT"), points_ratio=ratio("DRT_SPAMT_SAVEAMT"),
                   gift_ratio=ratio("DRT_SPAMT_GIFT_AMT"), coupon_ratio=ratio("DRT_SPAMT_COUPON_AMT"),
                   installment_ratio=ratio("NORS_FEE_AMT"), profit_ratio=ratio("CONTB_PRFT_AMT"))
              .sort("type", "rate_pct"))
    # orders, not sales: products in a cell differ in price, so sales per viewer mostly tracks the price mix
    frame = frame.join(levels.select("type", "rate_pct", level_mult="order_mult"), on=["type", "rate_pct"], how="left")

    carded = frame.filter(pl.col("card")).join(card_of_broadcast(), on="BD_PRGM_ID")
    cards = (carded.group_by("card_name")
             .agg(pl.len().alias("n"),
                  order_mult=pl.col("net").sum() / (pl.col("VIEWER_CNT") * pl.col("order_rate") * pl.col("level_mult")).sum(),
                  ours_per_pct=pl.col("TCOM_BRDN_AMT").sum() / pl.col("NET_SALE_AMT").sum() / pl.col("card_rate").mean(),
                  rates=pl.col("applied_rates").explode().unique().sort())
             .sort("order_mult", descending=True))
    assert cards["n"].min() >= MIN_BROADCASTS, f"too few card broadcasts:\n{cards}"

    slot = frame.filter(pl.col("hour") == HOUR)
    gift_faces = (plain.filter(pl.col("type") == "GF")
                  .join(read("promotion_gifts", ["PROMO_CODE", "GIFT_CODE"]), left_on="ELIGIBLE_PROMO_CODE",
                        right_on="PROMO_CODE", validate="m:1")
                  .join(read("gifts", ["PROL_GIFT_CODE", "OPRI"]), left_on="GIFT_CODE",
                        right_on="PROL_GIFT_CODE", validate="m:1")["OPRI"])
    if len(gift_faces) != plain.filter(pl.col("type") == "GF").height or gift_faces.null_count():
        raise ValueError("Every gift broadcast in the planning cohort needs its catalog face value")
    payload = {
        "channel": CHANNEL, "category": CATEGORY, "hour": HOUR, "broadcasts": frame.height,
        "base": {"sales_per_viewer": round(float(base.filter(pl.col("hour") == HOUR)["sales_rate"][0]), 2),
                 "orders_per_viewer": round(float(base.filter(pl.col("hour") == HOUR)["order_rate"][0]), 5)},
        # goal as a multiple of the no-promo expectation, so it scales to the demo product's price
        "defaults": {"viewers": int(slot["VIEWER_CNT"].median()),
                     "goal_multiple": round(float((slot["PSAL_GOAL_AMT"] / (slot["VIEWER_CNT"] * slot["sales_rate"])).median()), 3),
                     "goal_hit_rate": round(float((slot["NET_SALE_AMT"] >= slot["PSAL_GOAL_AMT"]).mean()) * 100, 1)},
        "levels": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()} for row in levels.iter_rows(named=True)],
        "gift_face": {"median_krw": int(gift_faces.median()), "max_krw": int(gift_faces.max())},
        "cards": [{"name": r["card_name"], "n": r["n"], "order_mult": round(r["order_mult"], 4),
                   "ours_per_pct": round(r["ours_per_pct"], 5), "rates": [int(x) for x in r["rates"]]}
                  for r in cards.iter_rows(named=True)],
    }
    print(json.dumps({k: payload[k] for k in ("base", "defaults")}, ensure_ascii=False))
    print(levels)
    print(cards)
    OUT.write_text("window.PROMO_MODEL = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
