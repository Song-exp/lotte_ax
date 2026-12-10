"""Backtest: predict past broadcasts of similar products from earlier data, compare with actual, per broadcast.

Train on broadcasts before CUTOFF, predict each later broadcast of the same channel and category:
  net orders = viewers x base order rate (category x channel x hour, no-promo broadcasts)
               x benefit multiplier (category x channel x benefit level) x net ratio (after cancel/return)
Writes dashboard/md-promo-site/dist/backtest-data.js (window.BACKTEST): for each benefit level
(no promo, coupon 5-15%, points 3-7%, gift), the distribution of net orders per broadcast, actual vs predicted.
"""

import json
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터/data"
OUT = ROOT / "dashboard/md-promo-site/dist/backtest-data.js"
CUTOFF = date(2025, 11, 1)
CHANNEL, CATEGORY = "ONETV", "패션"  # same condition as the dashboard's demo product
TYPE_NAMES = {"none": "할인 없음", "DC": "즉시할인", "PT": "구매 적립", "GF": "구매 사은품"}
BINS = 14


def load():
    read = lambda name, cols=None: pl.read_parquet(DATA / f"{name}.parquet", columns=cols)
    return (read("broadcasts", ["BD_PRGM_ID", "BD_DATE", "BD_START_DT", "CHANNEL", "ELIGIBLE_PROMO_CODE", "VIEWER_CNT"])
            .join(read("broadcast_products", ["BD_PRGM_ID", "GOODS_CODE"]), on="BD_PRGM_ID")
            .join(read("products", ["GOODS_CODE", "CATEGORY_NM"]), on="GOODS_CODE")
            .join(read("promotion_benefits", ["PROMO_CODE", "PROMO_TYPE_CODE", "DC_SAVU_RATE"]),
                  left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left")
            .join(read("broadcast_results", ["BD_PRGM_ID", "ORDER_COUNT", "CANCELLED_COUNT", "RETURNED_COUNT"]), on="BD_PRGM_ID")
            .with_columns(type=pl.col("PROMO_TYPE_CODE").fill_null("none"), rate_pct=pl.col("DC_SAVU_RATE").fill_null(0),
                          hour=pl.col("BD_START_DT").dt.hour(),
                          net=pl.col("ORDER_COUNT") - pl.col("CANCELLED_COUNT") - pl.col("RETURNED_COUNT")))


def predict(frame):
    train, test = frame.filter(pl.col("BD_DATE") < CUTOFF), frame.filter(pl.col("BD_DATE") >= CUTOFF)
    cell = ["CATEGORY_NM", "CHANNEL"]
    base = (train.filter(pl.col("type") == "none").group_by(cell + ["hour"])
            .agg(rate=pl.col("ORDER_COUNT").sum() / pl.col("VIEWER_CNT").sum()))
    train = train.join(base, on=cell + ["hour"], how="left")
    level = ["type", "rate_pct"]
    lift = (train.group_by(cell + level)
            .agg(mult=pl.col("ORDER_COUNT").sum() / (pl.col("VIEWER_CNT") * pl.col("rate")).sum(),
                 keep=pl.col("net").sum() / pl.col("ORDER_COUNT").sum()))
    return (test.join(base, on=cell + ["hour"], how="left").join(lift, on=cell + level, how="left")
            .with_columns(pred=pl.col("VIEWER_CNT") * pl.col("rate") * pl.col("mult") * pl.col("keep")))


def option_name(code, rate):
    if code == "DC":
        return f"즉시할인 {rate}%"
    if code == "PT":
        return f"구매 적립 {rate}%"
    return TYPE_NAMES[code]


def summarize(rows):
    actual, pred = rows["net"].to_numpy(), rows["pred"].to_numpy()
    top = max(float(pl.Series(actual).quantile(0.98)), float(pl.Series(pred).quantile(0.98)))
    width = max(1, -(-top // BINS))                      # whole orders per bin
    share = lambda values: [round(100 * float(((values >= i * width) & (values < (i + 1) * width)).mean()), 2)
                            for i in range(BINS - 1)] + [round(100 * float((values >= (BINS - 1) * width).mean()), 2)]
    gap = abs(pred - actual) / actual.clip(min=1)
    return {
        "broadcasts": rows.height, "bin_width": int(width),
        "actual": share(actual), "pred": share(pred),
        "mean_actual": round(float(actual.mean()), 1), "mean_pred": round(float(pred.mean()), 1),
        # per 1,000 viewers: promo broadcasts get ~3x the viewers, so raw counts would mostly compare audience size
        "per1k_actual": round(1000 * float(actual.sum()) / rows["VIEWER_CNT"].sum(), 2),
        "per1k_pred": round(1000 * float(pred.sum()) / rows["VIEWER_CNT"].sum(), 2),
        "median_actual": float(pl.Series(actual).median()), "median_pred": round(float(pl.Series(pred).median()), 1),
        "within20": round(100 * float((gap <= 0.20).mean()), 1),
        "wape": round(100 * float(abs(pred - actual).sum() / actual.sum()), 1),
    }


def options(test):
    levels = test.select("type", "rate_pct").unique().sort("type", "rate_pct")
    order = {"none": 0, "DC": 1, "PT": 2, "GF": 3}
    out = []
    for code, rate in sorted(levels.iter_rows(), key=lambda row: (order[row[0]], row[1])):
        rows = test.filter((pl.col("type") == code) & (pl.col("rate_pct") == rate))
        out.append({"type": code, "rate": rate, "name": option_name(code, rate), **summarize(rows)})
    return out


def main():
    test = predict(load()).filter((pl.col("CHANNEL") == CHANNEL) & (pl.col("CATEGORY_NM") == CATEGORY))
    assert test["pred"].null_count() == 0, "a test broadcast has no similar training cell"
    payload = {"channel": CHANNEL, "category": CATEGORY, "train_until": str(CUTOFF),
               "test_until": str(test["BD_DATE"].max()), "options": options(test)}
    for o in payload["options"]:
        assert abs(sum(o["actual"]) - 100) < 0.5 and abs(sum(o["pred"]) - 100) < 0.5, o["name"]
        print(o["name"], o["broadcasts"], "per1k", o["per1k_actual"], o["per1k_pred"], "mean", o["mean_actual"], o["mean_pred"],
              "median", o["median_actual"], o["median_pred"], "within20", o["within20"], "WAPE", o["wape"])
    OUT.write_text("window.BACKTEST = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
