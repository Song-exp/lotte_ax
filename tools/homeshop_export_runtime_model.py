"""Fit the adopted TV model, freeze ten pre-broadcast contexts, and verify portable tree inference."""

from argparse import ArgumentParser
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from homeshop_publish_artifact import publish

import numpy as np
import polars as pl
import sklearn
from threadpoolctl import threadpool_limits

import homeshop_content_tv_forecast as tv
from homeshop_dashboard_demo_cases import OFFER_FIELDS
from homeshop_dose_regression import FINAL, END, MATURITY
from homeshop_tree_tv import prepare_fold
import homeshop_tv_demand_candidates as demand

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homeshop_runtime.predictor import DEFAULT_BUNDLE, FORMAT_VERSION, Predictor, _Forest


def portable_row(row):
    return [float(x) if isfinite(x) else None for x in row]


def serialize_tree(tree):
    result = []
    for node in tree.nodes:
        if node["is_leaf"]:
            result.append(float(node["value"]))
            continue
        if node["is_categorical"]:
            words = tree.raw_left_cat_bitsets[node["bitset_idx"]]
            split = [i for i in range(32 * len(words)) if int(words[i // 32]) & (1 << (i % 32))]
        else:
            threshold = float(node["num_threshold"])
            split = threshold if isfinite(threshold) else ("+inf" if threshold > 0 else "-inf")
        result.append([int(node["feature_idx"]), split, bool(node["missing_go_to_left"]),
                       int(node["left"]), int(node["right"])])
    return result


def serialize_forest(model, test):
    if model is None:
        return None
    if model.loss not in ("poisson", "squared_error") or model.n_trees_per_iteration_ != 1:
        raise ValueError("Unsupported ensemble objective or shape")
    mask = model.is_categorical_
    if np.flatnonzero(mask).tolist() != list(range(len(demand.CATEGORIES))):
        raise ValueError("Nominal columns must precede numeric model features")
    encoder = model._preprocessor.named_transformers_["encoder"]
    spec = dict(link="log" if model.loss == "poisson" else "identity", intercept=model._baseline_prediction.item(),
                categories=[portable_row(row) for row in encoder.categories_],
                trees=[serialize_tree(iteration[0]) for iteration in model._predictors])
    portable = _Forest(spec)
    np.testing.assert_allclose([portable.predict(portable_row(row)) for row in test], model.predict(test),
                               rtol=1e-12, atol=1e-10)
    return spec


def prepare_contexts(panel, base, grid):
    history = panel.filter(pl.col("BD_END_DT") <= FINAL)
    contexts = []
    for setting in grid:
        kind = setting["benefit"]
        if any(k == kind for k, _ in contexts):
            continue
        terms = [setting[name] for name in ("benefit", "rate_pct", "cap_krw", "coupon_class")]
        plans = base.with_columns(pl.lit(val, dtype=base.schema[key]).alias(key)
                                  for key, val in zip(OFFER_FIELDS, terms, strict=True))
        rows = demand.prepare(plans, history, as_of=FINAL)
        if rows["BD_PRGM_ID"].to_list() != base["BD_PRGM_ID"].to_list():
            raise ValueError("Context rows changed order")
        contexts.append((kind, rows))
    return contexts


def build(directory, output):
    manifest = directory / "stage1_adopted_model.json"
    cases = directory / "stage2_dashboard_demo_cases.json"
    raw_path = directory / "stage2_broadcast_panel.parquet"
    ledger = json.loads(cases.read_text(encoding="utf-8"))
    chosen = set(ledger["stability_top10"])
    if len(chosen) != 10 or ledger["model"] != manifest.name:
        raise ValueError("Ten distinct reviewed broadcasts and the adopted model are required")
    accepted = [r for r in json.loads(manifest.read_text(encoding="utf-8"))["decisions"] if r["channel"] == "TV"]
    if {r["target"] for r in accepted} != {"profit", "units"} or any(
            not r["adopt"] or r["method"] != "decomposition" or r["extra_numeric"] != ["SALE_EXPT_CQTY"]
            for r in accepted):
        raise ValueError("Adopted model or its planning feature set changed")
    panel = pl.read_parquet(raw_path)
    train, _ = prepare_fold(panel, FINAL, END, include_planned_units=True)
    if train.height != ledger["counts"]["training_tv_airings"] or train["BD_END_DT"].max() > FINAL - MATURITY:
        raise ValueError("Training period or maturity does not match the reviewed model")
    base = panel.filter(pl.col("BD_PRGM_ID").is_in(sorted(chosen))).select(demand.PLAN_FIELDS).sort("BD_PRGM_ID")
    expected = {p["broadcast_id"]: p for p in ledger["plans"] if p["broadcast_id"] in chosen}
    contexts = prepare_contexts(panel, base, ledger["grid"])
    prepared = pl.concat([rows for _, rows in contexts])
    numeric = demand.BASE_NUMERIC + ["goal_history_net_sales"] + demand.NEW_NUMERIC + ["SALE_EXPT_CQTY"]
    x_train, x_cases = tv.design(train, prepared, demand.CATEGORIES, numeric)
    units = train["ORD_CQTY"].to_numpy()
    default_prior = max(np.mean(units), 1)
    prior = np.maximum(train["historical_unit_estimate"].fill_null(default_prior).to_numpy(), 1)
    class_col = demand.CATEGORIES.index("coupon_class")
    classes = dict(zip(train["coupon_class"], x_train[:,class_col], strict=True))
    fields = ("benefit", "rate_pct", "cap_krw", "coupon_class")
    packed = {bid: {"contexts": {}, "factual": {k: expected[bid]["factual"][k] for k in fields}} for bid in chosen}
    for (kind, rows), matrix in zip(contexts, np.split(x_cases, len(contexts)), strict=True):
        for bid, row in zip(rows["BD_PRGM_ID"], matrix, strict=True):
            packed[bid]["contexts"][kind] = portable_row(row)
    with threadpool_limits(limits=1):
        components = demand.fit_decomposition(x_train, units, train["CONTB_PRFT_AMT"].to_numpy(),
                                              train["BASE_PRICE"].to_numpy(), prior)
        # Check ordinary inputs, sparse history, missing features and unseen nominal levels
        # against sklearn itself before committing the host-independent representation.
        random = np.random.default_rng(42)
        probe = x_train[random.choice(len(x_train), 256, replace=False)].copy()
        probe[random.random(probe.shape) < .15] = np.nan
        probe[:12, :len(demand.CATEGORIES)] = -1
        checks = np.vstack((x_cases, probe))
        forest_specs = {k: serialize_forest(v, checks) for k, v in components.items()}
    source_hashes = {}
    for path in (manifest, cases, raw_path):
        with path.open("rb") as src:
            source_hashes[path.name] = hashlib.file_digest(src, "sha256").hexdigest()
    bundle = dict(format_version=FORMAT_VERSION, as_of=FINAL.isoformat(), training_n=len(units),
                  source_sha256=source_hashes, versions={"sklearn": sklearn.__version__, "polars": pl.__version__,
                                                        "numpy": np.__version__},
                  features=demand.CATEGORIES + numeric, coupon_classes=classes, fallback_prior_units=default_prior,
                  settings={o["code"]: {k: o[k] for k in fields} for o in ledger["grid"]}, plans=packed,
                  components=forest_specs)
    encoded = json.dumps(bundle, allow_nan=False, sort_keys=True, separators=(",", ":"))
    bundle["model_version"] = "tv-" + hashlib.sha256(encoded.encode()).hexdigest()[:16]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / output.name
        payload = json.dumps(bundle, allow_nan=False, separators=(",", ":")).encode("utf-8")
        path.write_bytes(gzip.compress(payload, mtime=0))
        predictor = Predictor(path)
        for bid, plan in expected.items():
            for offer, target in [("factual", plan["factual"]), *[(s["code"], s) for s in plan["scenarios"]]]:
                result = predictor.predict(bid, offer)
                for key in ("predicted_units", "predicted_profit_krw", "delta_units", "delta_profit_krw"):
                    np.testing.assert_allclose(result[key], target[key], rtol=1e-10, atol=1e-5,
                                               err_msg=f"{bid}/{offer}/{key}")
        publish(path, output)
    return output, bundle["model_version"], len(units)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/homeshop")
    parser.add_argument("--out", type=Path, default=DEFAULT_BUNDLE)
    args = parser.parse_args()
    print(*build(args.data, args.out))
