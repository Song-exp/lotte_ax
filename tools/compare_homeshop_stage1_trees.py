"""Compare preset boosted-tree conversion forecasts with the rolling stage 1 ridge."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from build_homeshop_stage1_eda import DATA, SOURCE, load_panel
from homeshop_stage1_features import prepare_features
from homeshop_stage1_validation import BASE, FIRST_FINAL, FIRST_TEST, inputs, make_fold, score


FEATURES = (*BASE, "hour")
TREE_LOSSES = ("squared_error", "absolute_error")


def forecast_trees(categories, orders, viewers, start, stop):
    # Unknown category levels pass through the histogram model's missing-value path.
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    train = encoder.fit_transform(categories[:start])
    test = encoder.transform(categories[start:stop])
    observed = orders[:start] / viewers[:start]
    weights = viewers[:start] / viewers[:start].mean()
    predictions = {}
    for loss in TREE_LOSSES:
        model = HistGradientBoostingRegressor(
            categorical_features=[True] * train.shape[1],
            loss=loss,
            learning_rate=0.08,
            max_iter=60,
            max_leaf_nodes=15,
            min_samples_leaf=100,
            early_stopping=False,
            random_state=42,
        )
        model.fit(train, observed, sample_weight=weights)
        predictions[loss] = np.clip(model.predict(test), 0, 1)
    return predictions


def summarize(folds, predictions):
    result = score(folds, predictions)
    order_errors = np.concatenate([
        prediction * fold.expected_viewers - fold.orders
        for fold, prediction in zip(folds, predictions, strict=True)
    ])
    return {
        "episodes": result["n"],
        "conversion_weighted_mae_pp": result["mae"],
        "order_wape_pct": result["wape"],
        "order_mae": float(np.abs(order_errors).mean()),
        "order_bias": float(order_errors.mean()),
        "monthly_conversion_mae_pp": result["months"],
    }


def run():
    panel, _ = load_panel(DATA, SOURCE)
    frame, categorical, numeric = inputs(prepare_features(panel, SOURCE))
    categories = np.column_stack([categorical[name] for name in FEATURES])
    months, starts, counts = np.unique(frame["month"].to_numpy(), return_index=True, return_counts=True)
    orders, viewers = frame["ORDER_COUNT"].to_numpy(), frame["VIEWER_CNT"].to_numpy()
    periods = {"validation": [], "final": []}
    all_predictions = {period: {name: [] for name in ("ridge", *TREE_LOSSES)} for period in periods}
    for month, start, count in zip(months, starts, counts, strict=True):
        if month < FIRST_TEST:
            continue
        stop = start + count
        fold = make_fold(frame, categorical, numeric, str(month), start, stop)
        predictions = forecast_trees(categories, orders, viewers, start, stop)
        predictions["ridge"] = fold.predict(FEATURES)
        period = "validation" if month < FIRST_FINAL else "final"
        periods[period].append(fold)
        for name, prediction in predictions.items():
            all_predictions[period][name].append(prediction)
    scores = {
        period: {name: summarize(folds, predictions) for name, predictions in all_predictions[period].items()}
        for period, folds in periods.items()
    }
    selected = min(TREE_LOSSES, key=lambda name: scores["validation"][name]["conversion_weighted_mae_pp"])
    return {"features": FEATURES, "tree_selected_on_validation_conversion": selected, "scores": scores}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(run(), indent=2))
