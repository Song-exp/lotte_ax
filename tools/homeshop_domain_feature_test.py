"""Ablate three domain covariate groups on the existing future-broadcast dose validation."""

from datetime import timedelta
import json
import sys

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import homeshop_dose_regression as dose


C = pl.col
SCHEDULE = ["CHANNEL", "CATEGORY_NM", "start_hour", "EXPT_RUN_MTIME"]
PRODUCT = ["GOODS_CODE", "CHANNEL"]
GROUPS = {
    "base": (),
    "slot_supply": ("airings_28", "airings_90", "promo_share_28", "promo_share_90"),
    "sku_history": ("log_gap", "prior_none", "prior_coupon", "prior_points", "prior_gift", "net_trend"),
    "terms": ("special_fee_type", "dedicated_program", "prior_fee_rate"),
}
GROUPS["combined"] = GROUPS["slot_supply"] + GROUPS["sku_history"] + GROUPS["terms"]


class DomainModels(dose.DoseModels):
    """Extend only X. The optimization, dose encoding and interpolation stay in the existing estimator."""

    def __init__(self, train, methods, columns):
        self.domain_columns = columns
        self.domain_scaler = StandardScaler().fit(train.select(columns).to_numpy())
        super().__init__(train, methods=methods)

    def features(self, frame):
        linear, tree = super().features(frame)
        raw = frame.select(self.domain_columns).to_numpy().astype(float)
        scaled = self.domain_scaler.transform(raw)
        extra = sparse.csr_matrix(np.column_stack((np.nan_to_num(scaled), ~np.isfinite(raw))))
        return sparse.hstack((linear, extra), format="csr"), np.column_stack((tree, raw))


def domain_history(history, cases, freeze):
    """Schedules use earlier endings. Every historical outcome has at least 21 days' follow-up."""
    first_observation = history["BD_START_DT"].min()
    duration = cases.with_columns(
        cutoff=pl.min_horizontal("month_start", pl.lit(freeze)),
        special_fee_type=(C("LIMIT_SALE_YN") == "Y").cast(pl.Float64),
        dedicated_program=(C("FRAME_YN") == "Y").cast(pl.Float64),
    )
    if duration.select(pl.any_horizontal(C("LIMIT_SALE_YN", "FRAME_YN").is_null()).any()).item():
        raise ValueError("Missing product contract flag")
    batches = []
    for cutoff in duration["cutoff"].unique().sort():
        past = history.filter(C("BD_END_DT") <= cutoff).sort("BD_END_DT", "BD_PRGM_ID")
        recent = past.filter(C("BD_END_DT") > cutoff - timedelta(days=90))
        in_28 = C("BD_END_DT") > cutoff - timedelta(days=28)
        registered = C("registered_benefit") != "none"
        supply = recent.group_by(SCHEDULE).agg(
            in_28.sum().alias("airings_28"), pl.len().alias("airings_90"),
            registered.filter(in_28).mean().alias("promo_share_28"), registered.mean().alias("promo_share_90"))
        previous = past.group_by(PRODUCT).agg(C("BD_END_DT").last().alias("last_end"),
                                               C("registered_benefit").last().alias("last_type"))
        mature = past.filter((C("BD_END_DT") <= cutoff - dose.MATURITY) &
                             C("return_observed") & (C("registered_benefit") == "none"))
        trend = mature.group_by(PRODUCT).agg(C("orders_net").diff().last().alias("net_trend"))
        fees = mature.group_by("CATEGORY_NM", "CHANNEL").agg(
            pl.when(C("NET_SALE_AMT").sum() > 0).then(C("FEE_PSAL_AMT").sum() / C("NET_SALE_AMT").sum())
            .alias("prior_fee_rate"))
        current = (duration.filter(C("cutoff") == cutoff).join(supply, on=SCHEDULE, how="left", validate="m:1")
                   .join(previous, on=PRODUCT, how="left", validate="m:1")
                   .join(trend, on=PRODUCT, how="left", validate="m:1")
                   .join(fees, on=["CATEGORY_NM", "CHANNEL"], how="left", validate="m:1"))
        for days in [28, 90]:
            count, share = f"airings_{days}", f"promo_share_{days}"
            covered = first_observation + timedelta(days=days) <= cutoff
            current = current.with_columns(
                pl.when(pl.lit(covered)).then(C(count).fill_null(0).log1p()).alias(count),
                pl.when(pl.lit(covered)).then(C(share)).alias(share))
        batches.append(current)
    frame = pl.concat(batches).with_columns(
        ((C("BD_START_DT") - C("last_end")).dt.total_seconds() / 86400).log1p().alias("log_gap"),
        *[(C("last_type") == arm).cast(pl.Float64).alias(f"prior_{arm}")
          for arm in ("none", "coupon", "points", "gift")],
    ).sort("BD_START_DT", "BD_PRGM_ID")
    if frame.height != cases.height or frame["BD_PRGM_ID"].n_unique() != cases.height:
        raise ValueError("Historical joins changed the broadcast sample")
    return frame


def cohorts(panel, freeze, end, arm, rate):
    expr = C("registered_benefit") == arm
    hidden = expr & (C("DC_SAVU_RATE") == rate)
    if arm == "none":
        # This group matches the deployed zero-rate comparator, including installment-only airings.
        eligible = panel.filter(expr & (C("CARD_RQT_DC_AMT") == 0)).with_columns(
            pl.lit(0).alias("DC_SAVU_RATE"), pl.lit(0).alias("MAX_DC_SAVU_AMT"))
        historical_schedule = panel
    else:
        eligible = panel.filter(expr)
        # Even previous scheduling counts and categorical registration histories omit the hidden dose.
        historical_schedule = panel.filter(~hidden.fill_null(False))
    train, test = dose.split(eligible, freeze, end)
    if arm != "none":
        train = train.filter(C("DC_SAVU_RATE") != rate)
        test = test.filter(C("DC_SAVU_RATE") == rate)
    with_x = domain_history(historical_schedule, pl.concat([train, test]), freeze)
    train_ids, test_ids = train.select("BD_PRGM_ID"), test.select("BD_PRGM_ID")
    return (with_x.join(train_ids, on="BD_PRGM_ID", how="semi"),
            with_x.join(test_ids, on="BD_PRGM_ID", how="semi"))


def records_for_case(train, test, chosen, rate, arm, period):
    labels = test.select(dose.TARGETS).to_numpy()
    group_rows, errors = [], {}
    for name, columns in GROUPS.items():
        methods = set(chosen.values())
        model = DomainModels(train, methods, columns) if columns else dose.DoseModels(train, methods)
        preds = model.predict(test, rate)
        predicted = np.column_stack((preds[chosen["net"]][:, 0], preds[chosen["profit"]][:, 1]))
        error = predicted - labels
        errors[name] = error
        mae, bias = np.abs(error).mean(axis=0), error.mean(axis=0)
        group_rows.append(dict(period=period, arm=arm, held_rate=rate, group=name, n_test=test.height,
                               n_train=train.height, n_skus=test["GOODS_CODE"].n_unique(),
                               net_method=chosen["net"], profit_method=chosen["profit"],
                               net_mae=float(mae[0]), net_bias=float(bias[0]),
                               profit_mae=float(mae[1]), profit_bias=float(bias[1])))
    return group_rows, (test["GOODS_CODE"].to_numpy(), errors)


def pooled_scores(blocks, period, arm):
    """Resample products as a whole and keep the predictions fixed across feature comparisons."""
    ids = np.concatenate([ids for ids, _ in blocks])
    goods, index = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(20261124)
    draws = rng.multinomial(len(goods), np.full(len(goods), 1 / len(goods)), size=1000)
    denom = draws @ np.bincount(index)
    base = np.abs(np.concatenate([errors["base"] for _, errors in blocks]))
    records = []
    for name in GROUPS:
        errors = np.concatenate([errors[name] for _, errors in blocks])
        mae, bias = np.abs(errors).mean(axis=0), errors.mean(axis=0)
        gains = base - np.abs(errors)
        product_gains = np.zeros((len(goods), 2))
        np.add.at(product_gains, index, gains)
        interval = np.quantile((draws @ product_gains) / denom[:, None], [.025, .975], axis=0)
        records.append(dict(period=period, arm=arm, group=name, n_test=len(ids), n_skus=len(goods),
                            net_mae=float(mae[0]), net_bias=float(bias[0]), profit_mae=float(mae[1]),
                            profit_bias=float(bias[1]), net_gain=float(gains[:, 0].mean()),
                            profit_gain=float(gains[:, 1].mean()), net_gain_ci=interval[:, 0].tolist(),
                            profit_gain_ci=interval[:, 1].tolist()))
    return records


def run(panel=None, selected=None):
    """Return per-rate and per-type paired comparisons against the original pre-broadcast features."""
    if panel is None:
        from build_homeshop_stage1_eda import DATA, SOURCE, load_panel
        panel, _ = load_panel(DATA, SOURCE)
    dose.validate_labels(panel)
    validation, summary = [], []
    with threadpool_limits(limits=1):
        for period, freeze, end in (("development", dose.DEVELOPMENT, dose.FINAL - dose.MATURITY),
                                    ("final", dose.FINAL, dose.END)):
            inputs = dose.add_history(panel, freeze, all_rows=True)
            if selected is None:
                dev_train, dev_test = dose.split(inputs, freeze, end)
                selected = dose.select_methods(dose.evaluate_period(dev_train, dev_test, period))
            for arm, rates in (("none", (0,)), ("coupon", dose.DOSES["coupon"][1:-1]),
                               ("points", dose.DOSES["points"][1:-1])):
                cohorts_seen = []
                chosen = {"net": dose.ZERO_METHOD, "profit": dose.ZERO_METHOD} if arm == "none" else selected[arm]
                for rate in rates:
                    train, test = cohorts(inputs, freeze, end, arm, rate)
                    if train.is_empty() or test.is_empty():
                        raise ValueError(f"Empty {period} {arm} {rate} sample")
                    rows, errors = records_for_case(train, test, chosen, rate, arm, period)
                    validation.extend(rows)
                    cohorts_seen.append(errors)
                summary.extend(pooled_scores(cohorts_seen, period, arm))
    return {"validation": validation, "summary": summary, "selected_methods": selected,
            "metadata": {"groups": {k: list(v) for k, v in GROUPS.items()},
                         "previously_examined_final_period": True,
                         "gain_definition": "base MAE minus candidate MAE", "bootstrap_unit": "GOODS_CODE",
                         "bootstrap_draws": 1000, "maturity_days": dose.MATURITY.days}}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
