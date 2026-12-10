"""Predict future net orders and realized profit at a registration rate hidden in training."""

from datetime import datetime, timedelta
import json
import sys

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

C = pl.col
DEVELOPMENT = datetime(2026, 5, 1)
FINAL = datetime(2026, 8, 1)
END = datetime(2026, 11, 1)
MATURITY = timedelta(days=21)
DOSES = {"coupon": (5, 7, 10, 12, 15), "points": (3, 5, 7)}
METHODS = ("blind_ridge", "endpoint_ridge", "continuous_ridge", "boost_interp")
BLIND_BOOST = "blind_boost"
ZERO_METHOD = BLIND_BOOST
TARGETS = ("orders_net", "CONTB_PRFT_AMT")
CATEGORIES = ("CHANNEL", "CATEGORY_NM", "SPCOT_YN", "EXPT_RUN_MTIME",
              "channel_hour", "weekday", "coupon_class")
NUMERIC = ("log_price", "season_sin", "season_cos", "history_count", "history_net", "history_profit")
SLOT = ["GOODS_CODE", "CHANNEL", "start_hour", "EXPT_RUN_MTIME", "LIVE_YN"]


def add_history(frame, freeze, *, all_rows=False):
    """Use only unregistered, matured history. Hidden positive doses cannot enter the features."""
    frame = frame.with_columns(month_start=C("BD_START_DT").dt.truncate("1mo"))
    history = frame.filter((C("registered_benefit") == "none") & C("return_observed"))
    upcoming = frame if all_rows else frame.filter(C("registered_benefit").is_in(list(DOSES)))
    keys = ["GOODS_CODE", "CHANNEL"]
    batches = []
    for month in upcoming["month_start"].unique().sort():
        cutoff = min(month, freeze) - MATURITY
        means = history.filter(C("BD_END_DT") <= cutoff).group_by(keys).agg(
            pl.len().alias("history_count"), C("orders_net").mean().alias("history_net"),
            C("CONTB_PRFT_AMT").mean().alias("history_profit"),
        )
        batches.append(upcoming.filter(C("month_start") == month).join(means, on=keys, how="left", validate="m:1"))
    phase = 2 * np.pi * C("BD_START_DT").dt.month().cast(pl.Float64) / 12
    return pl.concat(batches).with_columns(
        log_price=C("BASE_PRICE").log1p(), season_sin=phase.sin(), season_cos=phase.cos(),
        history_count=C("history_count").fill_null(0).log1p(),
        channel_hour=pl.concat_str("CHANNEL", "start_hour", separator="-"),
        coupon_class=C("COUPON_DIV_CODE").fill_null("none"),
    )


def arrays(frame):
    cats = frame.select([C(k).cast(pl.String) for k in CATEGORIES]).to_numpy()
    nums = frame.select(NUMERIC).to_numpy()
    return cats, nums


def effective_rate(frame, nominal):
    """Return percentage points at the base price of one unit under the registered cap."""
    return np.minimum(nominal, 100 * frame["MAX_DC_SAVU_AMT"].to_numpy() / frame["BASE_PRICE"].to_numpy())


class DoseModels:
    """Shared pre-broadcast covariates, with a separate dose encoding for each specification."""

    def __init__(self, train, methods=None):
        methods = set((*METHODS, BLIND_BOOST) if methods is None else methods)
        cats, nums = arrays(train)
        self.onehot = OneHotEncoder(handle_unknown="ignore").fit(cats)
        self.ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(cats)
        self.scale = StandardScaler().fit(nums)
        x, tree_x = self.features(train)
        observed = train["DC_SAVU_RATE"].to_numpy()
        self.rates = np.unique(observed)
        self.rate_scale = StandardScaler().fit(effective_rate(train, observed).reshape(-1, 1))
        y = train.select(TARGETS).to_numpy().astype(float)
        self.ridge = {}
        for method in METHODS[:3]:
            if method not in methods:
                continue
            design = self.ridge_design(x, train, observed, method)
            self.ridge[method] = Ridge(alpha=20.0, solver="lsqr", tol=1e-7).fit(design, y)

        # Use the same pre-decision fields. The last feature is the observed nominal rate.
        # Predictions at unregistered intermediate rates are interpolated from trained endpoints.
        x_offer = np.column_stack((tree_x, observed))
        self.trees = {}
        for method, design in (("boost_interp", x_offer), (BLIND_BOOST, tree_x)):
            if method not in methods:
                continue
            self.trees[method] = []
            for target, loss in enumerate(("poisson", "squared_error")):
                tree = HistGradientBoostingRegressor(
                    loss=loss, learning_rate=.08, max_iter=75, max_leaf_nodes=15, min_samples_leaf=60,
                    l2_regularization=1, early_stopping=False, categorical_features=list(range(len(CATEGORIES))),
                    random_state=42)
                self.trees[method].append(tree.fit(design, y[:, target]))

    def features(self, frame):
        cats, nums = arrays(frame)
        z = self.scale.transform(nums)
        numeric = np.column_stack((np.nan_to_num(z), ~np.isfinite(nums)))
        linear = sparse.hstack((self.onehot.transform(cats), sparse.csr_matrix(numeric)), format="csr")
        tree = np.column_stack((self.ordinal.transform(cats), nums))
        return linear, tree

    def ridge_design(self, x, frame, rates, method):
        if method == "blind_ridge":
            return x
        dose = (self.rate_scale.transform(effective_rate(frame, rates).reshape(-1, 1))
                if method == "continuous_ridge" else (rates[:, None] == self.rates[None, :]).astype(float))
        return sparse.hstack((x, sparse.csr_matrix(dose)), format="csr")

    def predict(self, frame, rate):
        if not self.rates.min() <= rate <= self.rates.max():
            raise ValueError("A target rate outside the observed training range cannot be interpolated.")
        x, tree_x = self.features(frame)
        rates = np.full(frame.height, rate, dtype=float)
        predictions = {}
        if BLIND_BOOST in self.trees:
            predictions[BLIND_BOOST] = np.column_stack([tree.predict(tree_x) for tree in self.trees[BLIND_BOOST]])
        for method in ("blind_ridge", "continuous_ridge"):
            if method in self.ridge:
                predictions[method] = self.ridge[method].predict(self.ridge_design(x, frame, rates, method))

        low = self.rates[self.rates <= rate].max()
        high = self.rates[self.rates >= rate].min()
        fraction = (rate - low) / (high - low) if high > low else 0.0
        for method in ("endpoint_ridge", "boost_interp"):
            if method not in self.ridge and method not in self.trees:
                continue
            endpoints = []
            for endpoint in sorted({low, high}):
                nominal = np.full(frame.height, endpoint)
                if method == "endpoint_ridge":
                    yhat = self.ridge[method].predict(self.ridge_design(x, frame, nominal, method))
                else:
                    design = np.column_stack((tree_x, nominal))
                    yhat = np.column_stack([tree.predict(design) for tree in self.trees[method]])
                endpoints.append(yhat)
            predictions[method] = endpoints[0] + fraction * (endpoints[-1] - endpoints[0])
        for yhat in predictions.values():
            yhat[:, 0] = np.maximum(yhat[:, 0], 0)
        return predictions


def validate_labels(panel):
    monetary = C("TCOM_BRDN_AMT") + C("NORS_FEE_AMT") + C("DRT_SPAMT_SAVEAMT") + C("DRT_SPAMT_GIFT_AMT")
    valid = ((C("CONTB_TOT_COST_AMT") == monetary) &
             (C("CONTB_PRFT_AMT") == C("FEE_PSAL_AMT") - monetary) &
             (C("orders_net") == C("ORDER_COUNT") - C("CANCELLED_COUNT") - C("RETURNED_COUNT")) &
             (C("orders_net") >= 0))
    if panel["BD_PRGM_ID"].n_unique() != panel.height or not panel.select(valid.fill_null(False).all()).item():
        raise ValueError("Non-unique broadcast, inconsistent net orders, or unreconciled contribution profit.")
    for arm, rates in DOSES.items():
        offers = panel.filter(C("registered_benefit") == arm)
        if sorted(offers["DC_SAVU_RATE"].unique()) != list(rates) or offers["MAX_DC_SAVU_AMT"].n_unique() != 1:
            raise ValueError(f"Recheck observed {arm} inputs before validating interpolation.")


def split(frame, cutoff, end):
    training = frame.filter(C("return_observed") & (C("BD_END_DT") <= cutoff - MATURITY))
    evaluation = frame.filter(C("return_observed") & (C("BD_START_DT") >= cutoff) & (C("BD_END_DT") <= end))
    return training, evaluation


def evaluate_period(training, evaluation, period):
    rows = []
    for arm, rates in DOSES.items():
        for hidden in rates[1:-1]:
            train = training.filter((C("registered_benefit") == arm) & (C("DC_SAVU_RATE") != hidden))
            test = evaluation.filter((C("registered_benefit") == arm) & (C("DC_SAVU_RATE") == hidden))
            if train.is_empty() or test.is_empty():
                raise ValueError(f"No data for {period} {arm} {hidden}%")
            model = DoseModels(train)
            if hidden in model.rates:
                raise AssertionError("A hidden rate entered the training rows")
            actual = test.select(TARGETS).to_numpy()
            for method, prediction in model.predict(test, hidden).items():
                error = prediction - actual
                mae, bias = np.abs(error).mean(axis=0), error.mean(axis=0)
                rows.append(dict(period=period, arm=arm, held_rate=hidden, method=method, n_test=test.height,
                                 n_train=train.height, n_skus=test["GOODS_CODE"].n_unique(),
                                 net_mae=float(mae[0]), net_bias=float(bias[0]),
                                 profit_mae=float(mae[1]), profit_bias=float(bias[1])))
    return rows


def strict_validation(training, evaluation, selected):
    """Check the locked scenario algorithms on factual airings with zero realized card discounts."""
    rows = []
    card_zero = C("CARD_RQT_DC_AMT") == 0
    for arm in ("none", *DOSES):
        train_arm = training.filter(card_zero & (C("registered_benefit") == arm))
        test_arm = evaluation.filter(card_zero & (C("registered_benefit") == arm))
        methods = {"net": ZERO_METHOD, "profit": ZERO_METHOD} if arm == "none" else selected[arm]
        rates = (0,) if arm == "none" else DOSES[arm][1:-1]
        for rate in rates:
            # Unregistered airings form their own cohort. Zero is a state label,
            # and is never used as an endpoint of the within-offer dose curve.
            if arm == "none":
                labels = [pl.lit(0).alias("DC_SAVU_RATE"), pl.lit(0).alias("MAX_DC_SAVU_AMT")]
                train = train_arm.with_columns(labels)
                test = test_arm.with_columns(labels)
            else:
                train = train_arm.filter(C("DC_SAVU_RATE") != rate)
                test = test_arm.filter(C("DC_SAVU_RATE") == rate)
            if train.is_empty() or test.is_empty():
                raise ValueError(f"Empty card-zero validation cohort: {arm} {rate}%")
            model = DoseModels(train, methods=methods.values())
            predictions = model.predict(test, rate)
            estimated = np.column_stack((predictions[methods["net"]][:, 0], predictions[methods["profit"]][:, 1]))
            errors = estimated - test.select(TARGETS).to_numpy()
            mae, bias = np.abs(errors).mean(axis=0), errors.mean(axis=0)
            rows.append({"period": "final", "arm": arm, "held_rate": rate, "hidden_in_training": arm != "none",
                         "net_method": methods["net"], "profit_method": methods["profit"],
                         "n_train": train.height, "n_test": test.height, "n_skus": test["GOODS_CODE"].n_unique(),
                         "net_mae": float(mae[0]), "net_bias": float(bias[0]),
                         "profit_mae": float(mae[1]), "profit_bias": float(bias[1])})
    return rows


def select_methods(development):
    """One method per type and target, by pooled development absolute error. Stable tie-break by METHODS."""
    selected = {}
    for arm in DOSES:
        selected[arm] = {}
        for target in ("net", "profit"):
            def loss(method):
                rows = [r for r in development if r["arm"] == arm and r["method"] == method]
                return sum(r["n_test"] * r[target + "_mae"] for r in rows) / sum(r["n_test"] for r in rows)
            selected[arm][target] = min(METHODS, key=loss)
    return selected


def score_rates(model, case, selected_for_type, rate0, rate1):
    """Predict two positive supported rates using exactly the same single row's planning inputs."""
    if case.height != 1:
        raise ValueError("The scenario must contain a single broadcast")
    by_rate = {rate: model.predict(case, rate) for rate in (rate0, rate1)}
    by_method = {}
    for method in (*METHODS, BLIND_BOOST):
        values = [by_rate[rate][method][0] for rate in (rate0, rate1)]
        base, offer = values
        by_method[method] = {k: {"net": float(v[0]), "profit": float(v[1])}
                             for k, v in [("t0", base), ("t1", offer), ("delta", offer - base)]}
    result = {"rates": [rate0, rate1], "selected": selected_for_type, "by_method": by_method}
    for key in ("t0", "t1", "delta"):
        result[key] = {target: by_method[method][key][target] for target, method in selected_for_type.items()}
    return result


def example_x(training, evaluation, selected, model):
    train = training.filter(C("registered_benefit") == "coupon")
    # Prefer a product/channel with past observations at both interpolation endpoints.
    # Neither realized outcomes nor model predictions enter this choice.
    candidates = evaluation.filter((C("registered_benefit") == "coupon") & (C("DC_SAVU_RATE") == 7))
    if candidates.is_empty():
        raise ValueError("No future 7% coupon broadcast available for the example")
    history_keys = ["GOODS_CODE", "CHANNEL"]
    brackets = (train.filter(C("DC_SAVU_RATE").is_in([7, 10])).group_by(history_keys)
                .agg(C("DC_SAVU_RATE").n_unique().alias("levels")).filter(C("levels") == 2))
    supported = candidates.join(brackets.select(history_keys), on=history_keys, how="semi")
    pool = supported if supported.height else candidates
    case = pool.sort("BD_START_DT", "BD_PRGM_ID").head(1)
    same_product = train.join(case.select("GOODS_CODE", "CHANNEL"), on=["GOODS_CODE", "CHANNEL"], how="semi")
    exact = train.join(case.select(SLOT), on=SLOT, how="semi")
    inputs = case.select("BD_PRGM_ID", "BD_START_DT", "GOODS_CODE", "CHANNEL", "CATEGORY_NM", "SPCOT_YN",
                         "EXPT_RUN_MTIME", "BASE_PRICE", "MAX_DC_SAVU_AMT", "COUPON_DIV_CODE").row(0, named=True)
    inputs["BD_START_DT"] = inputs["BD_START_DT"].isoformat()
    result = score_rates(model, case, selected["coupon"], 7, 8)
    result["inputs"] = inputs
    result["n_future_7_with_prior_product_channel_endpoints"] = supported.height
    result["local_training_counts"] = {
        name: {str(r): group["DC_SAVU_RATE"].eq(r).sum() for r in (7, 8, 10)}
        for name, group in (("product_channel", same_product), ("exact_slot", exact))}
    return result


def matched_final_check(evaluation, selected, model):
    """Compare a fixed-X predicted contrast with factual differences in the final period."""
    sample = evaluation.filter((C("registered_benefit") == "coupon") & C("DC_SAVU_RATE").is_in([7, 10]))
    sample = sample.with_columns(quarter=C("BD_START_DT").dt.truncate("1q"))
    keys = [*SLOT, "quarter", "coupon_class"]
    common = sample.group_by(keys).agg(C("DC_SAVU_RATE").n_unique().alias("n")).filter(C("n") == 2)
    matched = sample.join(common.select(keys), on=keys, how="semi")
    rows = []
    for group in matched.sort("BD_START_DT", "BD_PRGM_ID").partition_by(keys, maintain_order=True):
        before = group.filter(C("DC_SAVU_RATE") == 7)
        after = group.filter(C("DC_SAVU_RATE") == 10)
        actual = after.select(TARGETS).to_numpy().mean(axis=0) - before.select(TARGETS).to_numpy().mean(axis=0)
        # Standardize predictions at both rates to the very same 7% covariate rows.
        base, offer = model.predict(before, 7), model.predict(before, 10)
        metrics = {}
        for i, target in enumerate(("net", "profit")):
            method = selected["coupon"][target]
            predicted = float((offer[method][:, i] - base[method][:, i]).mean())
            diff = float(actual[i])
            direction = None if abs(predicted) < 1e-7 or abs(diff) < 1e-7 else bool(np.sign(predicted) == np.sign(diff))
            metrics[target] = {"predicted_delta": predicted, "observed_delta": diff,
                               "absolute_gap": abs(predicted - diff), "same_direction": direction}
        rows.append({"sku": before["GOODS_CODE"][0], "coupon_class": before["coupon_class"][0],
                     "baseline_broadcasts": before["BD_PRGM_ID"].to_list(),
                     "candidate_broadcasts": after["BD_PRGM_ID"].to_list(), **metrics})
    return {"n_cells": common.height, "n_skus": matched["GOODS_CODE"].n_unique(), "rates": [7, 10],
            "cells": rows}


def fit_study(panel=None, *, all_rows=False):
    """Return the report, final training/evaluation frames, and one reusable positive-dose model per type."""
    if panel is None:
        from build_homeshop_stage1_eda import DATA, SOURCE, load_panel
        panel, _ = load_panel(DATA, SOURCE)
    validate_labels(panel)
    with threadpool_limits(limits=1):
        dev_train, dev_test = split(add_history(panel, DEVELOPMENT), DEVELOPMENT, FINAL - MATURITY)
        development = evaluate_period(dev_train, dev_test, "development")
        selected = select_methods(development)
        full_train, full_test = split(add_history(panel, FINAL, all_rows=True), FINAL, END)
        strict = strict_validation(full_train, full_test, selected)
        positives = C("registered_benefit").is_in(list(DOSES))
        final_train = full_train if all_rows else full_train.filter(positives)
        final_test = full_test if all_rows else full_test.filter(positives)
        validation = evaluate_period(final_train, final_test, "final")
        models = {arm: DoseModels(final_train.filter(C("registered_benefit") == arm)) for arm in DOSES}
        example = example_x(final_train, final_test, selected, models["coupon"])
        paired_check = matched_final_check(final_test, selected, models["coupon"])
    report = {"validation": development + validation, "selected": selected, "example": example,
              "paired_final": paired_check, "strict_validation": strict,
              "metadata": {"days_until_label": MATURITY.days, "forecast_cutoffs": ["2026-05-01", "2026-08-01"],
                           "development_evaluation_last_end": dev_test["BD_END_DT"].max().isoformat(),
                           "final_evaluation_last_end": final_test["BD_END_DT"].max().isoformat(),
                           "features": list(CATEGORIES + NUMERIC), "nominal_unit": "percentage points",
                           "targets": list(TARGETS), "ridge_alpha": 20.0, "net_prediction_min": 0.0,
                           "selection_pool": list(METHODS), "retrospective_diagnostic": BLIND_BOOST}}
    return report, final_train, final_test, models


def run(panel=None):
    """Return JSON-serializable development/final metrics, locked choices, and a worked example."""
    return fit_study(panel)[0]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
