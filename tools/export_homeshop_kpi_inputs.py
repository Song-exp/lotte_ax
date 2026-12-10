"""Export the matched gift purchase prices and the model used for break-even units."""

import gzip
import json
from pathlib import Path
import sqlite3

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "homeshop_runtime/artifacts"


def export():
    with gzip.open(ARTIFACTS / "tv_model.json.gz", "rt", encoding="utf-8") as source:
        model = json.load(source)
    gifts = pl.read_parquet(ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터/data/promotion_gifts.parquet",
                            columns=["PROMO_CODE", "GIFT_CODE", "PUAMT"])
    db = sqlite3.connect((ARTIFACTS / "demo_pairs.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        costs = {}
        for bid, campaign, gift in db.execute(
            "SELECT broadcast_id, campaign_id, gift_id FROM historical_plan WHERE gift_id IS NOT NULL"
        ):
            prices = gifts.filter((pl.col("PROMO_CODE") == campaign) & (pl.col("GIFT_CODE") == gift))["PUAMT"].unique()
            if len(prices) == 1 and prices[0] is not None:
                costs[bid] = {"campaign": campaign, "gift": gift, "cost": int(prices[0])}
    finally:
        db.close()
    # Profit is units times a per-unit margin when the model has no fixed residual.
    data = {"proportionalProfitModel": model["model_version"] if not model["components"].get("zero_profit") else None,
            "giftCosts": costs}
    output = ROOT / "dashboard/md-promo-site/dist/plan-kpi-inputs.js"
    output.write_text("window.PLAN_KPI_INPUTS = " + json.dumps(data, indent=2) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    export()
