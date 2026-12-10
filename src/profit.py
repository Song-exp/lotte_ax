"""One incremental-profit definition for every benefit (docs/실험_검토기록.md 수정 5·8·9).

    incremental gross profit = Δrevenue − regular unit cost × Δunits + supplier share × benefit value

- Regular unit cost. An A7 cost and the cost of a post-settled registration are never cut, so an item that has either
  takes its highest cost on record. An item with pre-settled registrations only has no regular cost on record: its
  costs are already cut (about a third of the regular price, against about half for the other items). It takes
  regular price × the median cost ratio of the clean items in its mid category, never below its recorded cost.
  Left out one at a time, that fill reproduces the clean items' costs with a median absolute error of 4.5%.
- Benefit value: discount plus free units at the regular price = max(units × regular price − revenue, 0).
- Supplier share: per benefit, measured on pre-settled events as cost cut × units ÷ benefit value
  (tools/supplier_share.py → config/supplier_shares.json). A benefit with too few pre-settled events takes the
  default. Post-settlement reimbursements are not in the data; one value for every benefit can be passed instead.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

CONFIG = Path(__file__).resolve().parents[1] / "config/supplier_shares.json"
_config = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {"default": 0.5, "arms": {}}
DEFAULT_SHARE = float(_config["default"])
ARM_SHARES = {arm: float(value) for arm, value in _config["arms"].items()}
SUPPLIER_SHARE = None         # None = the per-benefit default above
SHARES = (None, 0.0, 0.5)     # the default, then two single values for comparison
MIN_CLEAN = 5                 # clean items a category needs before its cost ratio is used
FILLED = "중분류 원가율 추정"


def share_label(share):
    return "유형별" if share is None else f"{share:.0%}"


def supplier_shares(arms, share=None):
    """Supplier share of each benefit in `arms`: the per-benefit default, or `share` for all of them."""
    arms = np.asarray(arms, dtype=object)
    if share is not None:
        return np.full(arms.shape, float(share))
    return np.array([ARM_SHARES.get(arm, DEFAULT_SHARE) for arm in arms.ravel()], dtype=float).reshape(arms.shape)


def regular_costs(root, promo):
    """{item: regular unit cost} and {item: source label}."""
    from src.causal_experiment import _read_master

    rows = promo.select("item", cost=pl.col("promo_cost").cast(pl.Float64, strict=False),
                        list_price=pl.col("price").cast(pl.Float64, strict=False),
                        post=pl.col("settle").cast(pl.String).str.contains("사후정산").fill_null(False)).filter(pl.col("cost") > 0)
    b5 = rows.group_by("item").agg(b5=pl.col("cost").max(), post=pl.col("cost").filter(pl.col("post")).max(),
                                   price=pl.col("list_price").filter(pl.col("list_price") > 0).median())
    a7 = (pl.read_csv(Path(root) / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0)
          .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6),
                  a7=pl.col("ST_CPM_AMT").str.replace_all(",", "").cast(pl.Float64, strict=False))
          .filter(pl.col("a7") > 0).group_by("item").agg(pl.col("a7").max()))
    table = (b5.join(a7, on="item", how="full", coalesce=True)
             .join(_read_master(Path(root)).select("item", "category", "large_category"), on="item", how="left")
             .with_columns(cost=pl.max_horizontal("b5", "a7"),
                           clean=pl.col("a7").is_not_null() | pl.col("post").is_not_null()))
    clean = table.filter(pl.col("clean"), pl.col("price") > 0).with_columns(ratio=pl.col("cost") / pl.col("price"))
    overall = clean["ratio"].median()
    ratios = {key: dict(clean.filter(pl.col(key).is_not_null()).group_by(key)
                        .agg(n=pl.len(), ratio=pl.col("ratio").median())
                        .filter(pl.col("n") >= MIN_CLEAN).select(key, "ratio").iter_rows())
              for key in ("category", "large_category")}
    cost, source = {}, {}
    for r in table.iter_rows(named=True):
        value, label = r["cost"], "B5 최고 원가" if (r["b5"] or 0.0) >= (r["a7"] or 0.0) else "A7 원가"
        if not r["clean"] and r["price"] and overall:
            ratio = ratios["category"].get(r["category"], ratios["large_category"].get(r["large_category"], overall))
            if ratio * r["price"] > value:
                value, label = ratio * r["price"], FILLED
        cost[r["item"]], source[r["item"]] = float(value), label
    return cost, source


def benefit_value(units, revenue, price):
    return np.maximum(np.asarray(units, float) * np.asarray(price, float) - np.asarray(revenue, float), 0)


def incremental_profit(d_revenue, d_units, cost, benefit, share):
    return d_revenue - d_units * cost + share * benefit
