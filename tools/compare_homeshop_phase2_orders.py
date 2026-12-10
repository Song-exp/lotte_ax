"""Compare monthly forward forecasts of orders under the actually registered offer."""

import json

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from build_homeshop_stage1_eda import DATA, SOURCE, load_panel


BASE_GROUP = ["CHANNEL", "hour", "EXPT_RUN_MTIME"]
GROUPS = {
    "product": ["GOODS_CODE", *BASE_GROUP],
    "category": ["MGROUP", *BASE_GROUP],
    "slot": BASE_GROUP,
}
CATEGORIES = ["CHANNEL", "MGROUP", "LIVE_YN", "SPCOT_YN"]
NUMERIC = ["hour", "weekday", "BASE_PRICE", "EXPT_RUN_MTIME",
           *[f"{name}_{metric}" for name in GROUPS for metric in ("mean", "count")]]
OFFER_NUMERIC = ["DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "effective_rate"]


def add_history(frame):
    batches = []
    for month in sorted(frame["month"].unique()):
        history = frame.filter(pl.col("month") < month)
        current = frame.filter(pl.col("month") == month)
        for name, keys in GROUPS.items():
            aggregates = history.group_by(keys).agg(
                pl.col("ORDER_COUNT").mean().alias(f"{name}_mean"),
                pl.len().alias(f"{name}_count"),
            )
            current = current.join(aggregates, on=keys, how="left", validate="m:1")
        fallback = history["ORDER_COUNT"].mean()
        current = current.with_columns(
            pl.coalesce(*[f"{name}_mean" for name in GROUPS],
                        pl.lit(fallback, dtype=pl.Float64)).alias("historical_orders"))
        product_keys = ["GOODS_CODE", "CHANNEL", "EXPT_RUN_MTIME"]
        product_history = history.group_by(product_keys).agg(
            pl.col("ORDER_COUNT").mean().alias("product_other_hour_mean"))
        current = current.join(product_history, on=product_keys, how="left", validate="m:1")
        current = current.with_columns(
            pl.coalesce("product_mean", "product_other_hour_mean", "historical_orders")
            .alias("historical_orders_flexible_hour"))
        batches.append(current)
    return pl.concat(batches).with_columns(
        pl.when(pl.col("registered_benefit").is_in(["coupon", "points"]))
        .then(pl.min_horizontal(pl.col("DC_SAVU_RATE") / 100,
                                pl.col("MAX_DC_SAVU_AMT") / pl.col("BASE_PRICE")))
        .otherwise(0.0).alias("effective_rate"))


def make_model(categories, numeric):
    encoder = ColumnTransformer([
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         list(range(len(categories)))),
        ("numeric", "passthrough", list(range(len(categories), len(categories) + len(numeric)))),
    ])
    model = HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.08, max_iter=75, max_leaf_nodes=15,
        min_samples_leaf=60, l2_regularization=1.0, early_stopping=False,
        categorical_features=list(range(len(categories))), random_state=42)
    return make_pipeline(encoder, model)


def offer_gain_interval(block):
    """Bootstrap paired differences in WAPE by SKU; predictions stay fixed."""
    orders = pl.col("ORDER_COUNT")
    metrics = block.group_by("GOODS_CODE").agg(
        ((pl.col("tree_without_offer") - orders).abs()
         - (pl.col("tree_with_offer") - orders).abs()).sum().alias("gain"),
        orders.sum().alias("actual"),
    ).sort("GOODS_CODE")
    gain, actual = metrics["gain"].to_numpy(), metrics["actual"].to_numpy()
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        sku = rng.integers(len(gain), size=len(gain))
        differences.append(100 * gain[sku].sum() / actual[sku].sum())
    return np.quantile(differences, [0.025, 0.975]).tolist()


def run():
    frame, _ = load_panel(DATA, SOURCE)
    frame = add_history(frame)
    datasets = {}
    for name, categories, numeric in [
        ("tree_without_offer", CATEGORIES, NUMERIC),
        ("tree_with_offer", [*CATEGORIES, "registered_benefit"], [*NUMERIC, *OFFER_NUMERIC]),
    ]:
        datasets[name] = (frame.select(*categories, *numeric).to_numpy(),
                          categories, numeric)
    months = frame["month"].to_numpy()
    actual = frame["ORDER_COUNT"].to_numpy()
    all_results = []
    for month in sorted(frame["month"].filter(frame["month"] >= "2024-11").unique()):
        training, test = months < month, months == month
        rows = frame.filter(pl.col("month") == month).select(
            "month", "BD_PRGM_ID", "GOODS_CODE", "registered_benefit", "ORDER_COUNT",
            "historical_orders", "historical_orders_flexible_hour")
        for name, (x, categories, numeric) in datasets.items():
            model = make_model(categories, numeric).fit(x[training], actual[training])
            rows = rows.with_columns(pl.Series(name, model.predict(x[test])))
        all_results.append(rows)
    scored = pl.concat(all_results)
    for label, selected in [("development", scored.filter(pl.col("month") < "2026-08")),
                            ("final", scored.filter(pl.col("month") >= "2026-08"))]:
        for arm in ("all", "none", "coupon", "points", "gift"):
            block = selected if arm == "all" else selected.filter(pl.col("registered_benefit") == arm)
            y = block["ORDER_COUNT"].to_numpy()
            for name in ("historical_orders", "historical_orders_flexible_hour", *datasets):
                error = block[name].to_numpy() - y
                print(json.dumps(dict(period=label, offer=arm, model=name, n=len(y),
                                      mae=float(np.abs(error).mean()),
                                      wape=100 * float(np.abs(error).sum() / y.sum()),
                                      bias=float(error.mean()))))
            if label == "final" and arm in {"all", "coupon"}:
                print(json.dumps(dict(period=label, offer=arm,
                                      offer_feature_wape_gain_interval_pp=offer_gain_interval(block))))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
