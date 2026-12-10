"""Recheck capped per-unit offer depth on the existing factual held-rate validation."""

import json
import sys

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

import homeshop_dose_regression as dose


C = pl.col
VARIANTS = {"effective_pct": ("pct",), "offer_krw": ("krw",), "both": ("pct", "krw")}


def offer_depth(frame):
    nominal = frame["DC_SAVU_RATE"].to_numpy()
    pct = dose.effective_rate(frame, nominal)
    return {"pct": pct, "krw": np.minimum(frame["MAX_DC_SAVU_AMT"].to_numpy(),
                                           frame["BASE_PRICE"].to_numpy() * nominal / 100.0)}


class DepthBoost(dose.DoseModels):
    def __init__(self, train, columns):
        self.columns = columns
        super().__init__(train, methods=["boost_interp"])

    def features(self, frame):
        linear, tree = super().features(frame)
        depth = offer_depth(frame)
        return linear, np.column_stack((tree, *[depth[k] for k in self.columns]))

    def at_hidden_rate(self, cases, hidden):
        low, high = self.rates[self.rates < hidden].max(), self.rates[self.rates > hidden].min()
        predictions = []
        for endpoint in (low, high):
            endpoint_case = cases.with_columns(pl.lit(float(endpoint)).alias("DC_SAVU_RATE"))
            predictions.append(self.predict(endpoint_case, float(endpoint))["boost_interp"])
        return predictions[0] + (predictions[1] - predictions[0]) * (hidden - low) / (high - low)


def metrics(prediction, actual):
    error = prediction - actual
    mae, bias = np.abs(error).mean(axis=0), error.mean(axis=0)
    return dict(net_mae=float(mae[0]), net_bias=float(bias[0]), profit_mae=float(mae[1]), profit_bias=float(bias[1]))


def run(panel=None):
    """Return JSON-safe coverage, per-rate metrics and broadcast-weighted means for each type."""
    if panel is None:
        from build_homeshop_stage1_eda import DATA, SOURCE, load_panel
        panel, _ = load_panel(DATA, SOURCE)
    dose.validate_labels(panel)
    coverage = []
    for arm in dose.DOSES:
        sample = panel.filter((C("registered_benefit") == arm) & C("return_observed"))
        depth = offer_depth(sample)
        coverage.append(dict(arm=arm, n=sample.height, cap_krw=sample["MAX_DC_SAVU_AMT"].unique().sort().to_list(),
                             effective_pct_range=[float(depth["pct"].min()), float(depth["pct"].max())],
                             per_unit_krw_range=[float(depth["krw"].min()), float(depth["krw"].max())],
                             cap_binds=int(np.sum(depth["pct"] < sample["DC_SAVU_RATE"].to_numpy())),
                             at_least_50_pct=int(np.sum(depth["pct"] >= 50))))

    folds, reference = [], []
    for period, cutoff, end in (("development", dose.DEVELOPMENT, dose.FINAL - dose.MATURITY),
                                ("final", dose.FINAL, dose.END)):
        training, evaluation = dose.split(dose.add_history(panel, cutoff), cutoff, end)
        with threadpool_limits(limits=1):
            for arm, rates in dose.DOSES.items():
                for held in rates[1:-1]:
                    train = training.filter((C("registered_benefit") == arm) & (C("DC_SAVU_RATE") != held))
                    test = evaluation.filter((C("registered_benefit") == arm) & (C("DC_SAVU_RATE") == held))
                    actual = test.select(dose.TARGETS).to_numpy()
                    info = dict(period=period, arm=arm, held_rate=held, n_train=train.height, n_test=test.height)
                    base = dose.DoseModels(train, methods=dose.METHODS).predict(test, held)
                    for name, prediction in base.items():
                        reference.append(dict(**info, method=name, **metrics(prediction, actual)))
                    folds.append(dict(**info, method="nominal", **metrics(base["boost_interp"], actual)))
                    for name, columns in VARIANTS.items():
                        prediction = DepthBoost(train, columns).at_hidden_rate(test, held)
                        folds.append(dict(**info, method=name, **metrics(prediction, actual)))

    selected = dose.select_methods([r for r in reference if r["period"] == "development"])
    ref = {(r["period"], r["arm"], r["held_rate"], r["method"]): r for r in reference}
    for row in list(folds):
        if row["method"] != "nominal":
            continue
        locked = dict(row, method="locked")
        for target in ("net", "profit"):
            parent = ref[row["period"], row["arm"], row["held_rate"], selected[row["arm"]][target]]
            for metric in ("mae", "bias"):
                key = f"{target}_{metric}"
                locked[key] = parent[key]
        folds.append(locked)
    metric_cols = [f"{target}_{metric}" for target in ("net", "profit") for metric in ("mae", "bias")]
    pooled = pl.DataFrame(folds).group_by("period", "arm", "method").agg(
        C("n_test").sum(), *[(C(k) * C("n_test")).sum().truediv(C("n_test").sum()).alias(k) for k in metric_cols],
    ).sort("period", "arm", "method").to_dicts()
    return {"coverage": coverage, "selected": selected, "folds": folds, "pooled": pooled,
            "unit": "One registered coupon or points offer per base-price unit. Points are face value in KRW.",
            "threshold_50": "No threshold contrast is estimable when there are no eligible offers at or above 50%.",
            "validation": "Retrospective recheck of the previously inspected August-October period."}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(), ensure_ascii=False, allow_nan=False, indent=2))
