"""One retrospective forecast of realized broadcast contribution profit under the recorded offer."""

import json
from datetime import date, timedelta

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from build_homeshop_stage1_eda import DATA, SOURCE, load_panel


FORECAST_DATE = date(2026, 8, 1)
LAST_REFUND_DATE = date(2026, 11, 10)
FOLLOWUP = timedelta(days=21)
PROFIT = "CONTB_PRFT_AMT"
CATEGORY = ["CHANNEL", "CATEGORY_NM", "price_band"]
PRODUCT = ["GOODS_CODE", "CHANNEL"]
CATEGORICAL = [*CATEGORY, "registered_benefit"]
NUMERIC = [
    "BASE_PRICE", "EXPT_RUN_MTIME", "hour", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT",
    "product_mean", "category_mean", "product_count", "reference_mean",
]
OFFER_FIELDS = {"registered_benefit", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT"}


def attach_history(past, episodes):
    category_means = past.group_by(CATEGORY).agg(pl.col(PROFIT).mean().alias("category_mean"))
    product_means = past.group_by(PRODUCT).agg(
        pl.col(PROFIT).mean().alias("product_mean"), pl.len().alias("product_count")
    )
    return (
        episodes.join(category_means, on=CATEGORY, how="left", validate="m:1")
        .join(product_means, on=PRODUCT, how="left", validate="m:1")
        .with_columns(
            reference_mean=pl.coalesce(
                "product_mean", "category_mean", pl.lit(past[PROFIT].mean(), dtype=pl.Float64)
            ),
            product_count=pl.col("product_count").fill_null(0),
        )
    )


def scores(predictions, actual):
    errors = predictions - actual
    return {"mae_krw": float(np.abs(errors).mean()), "bias_krw": float(errors.mean())}


def predict_tree(train_x, train_y, test_x, with_offer):
    fields = [*CATEGORICAL, *NUMERIC]
    keep = [i for i, field in enumerate(fields) if with_offer or field not in OFFER_FIELDS]
    model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.06, max_iter=100, max_leaf_nodes=15,
        min_samples_leaf=80, categorical_features=[fields[i] in CATEGORICAL for i in keep],
        early_stopping=False, random_state=42,
    )
    model.fit(train_x[:, keep], train_y)
    return model.predict(test_x[:, keep])


def run():
    panel, _ = load_panel(DATA, SOURCE)
    panel = panel.with_columns(end_date=pl.col("BD_END_DT").dt.date())
    train = panel.filter(pl.col("end_date") < FORECAST_DATE - FOLLOWUP)
    test = panel.filter(
        (pl.col("date") >= FORECAST_DATE) & (pl.col("end_date") <= LAST_REFUND_DATE - FOLLOWUP)
    )
    train_blocks = []
    for month in sorted(train["month"].unique()):
        cutoff = date.fromisoformat(f"{month}-01") - FOLLOWUP
        history = train.filter(pl.col("end_date") < cutoff)
        train_blocks.append(attach_history(history, train.filter(pl.col("month") == month)))
    fit = pl.concat(train_blocks).sort("BD_START_DT", "BD_PRGM_ID")
    evaluation = attach_history(train, test).sort("BD_START_DT", "BD_PRGM_ID")
    assert len(fit) == len(train) and len(evaluation) == len(test)

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    train_categories = encoder.fit_transform(fit.select(CATEGORICAL).to_numpy())
    test_categories = encoder.transform(evaluation.select(CATEGORICAL).to_numpy())
    train_x = np.column_stack([train_categories, fit.select(NUMERIC).to_numpy()])
    test_x = np.column_stack([test_categories, evaluation.select(NUMERIC).to_numpy()])
    train_y = fit[PROFIT].to_numpy()
    estimates = predict_tree(train_x, train_y, test_x, with_offer=True)
    no_offer = predict_tree(train_x, train_y, test_x, with_offer=False)
    reference = evaluation["reference_mean"].to_numpy()
    observed = evaluation[PROFIT].to_numpy()
    monthly = {}
    for month in sorted(evaluation["month"].unique()):
        mask = evaluation["month"].to_numpy() == month
        monthly[month] = {
            "episodes": int(mask.sum()), "reference": scores(reference[mask], observed[mask]),
            "tree_without_offer": scores(no_offer[mask], observed[mask]),
            "boosted_tree": scores(estimates[mask], observed[mask]),
        }
    return {
        "train_episodes": len(train), "train_last_end_date": str(train["end_date"].max()),
        "evaluation_episodes": len(test), "evaluation_first_date": str(test["date"].min()),
        "evaluation_last_end_date": str(test["end_date"].max()),
        "evaluation_with_product_history": int(evaluation["product_mean"].count()),
        "mean_observed_profit_krw": float(observed.mean()), "reference": scores(reference, observed),
        "tree_without_offer": scores(no_offer, observed),
        "boosted_tree": scores(estimates, observed), "by_month": monthly,
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(run(), indent=2))
