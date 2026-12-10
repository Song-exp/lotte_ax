"""Re-score final planning models and archive their signed forecasts on the common holdout."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

import homeshop_tree_online as online
import homeshop_tree_tv as tv
from homeshop_candidate_study import save_json
from homeshop_content_online import build_panel
from homeshop_dose_regression import END, FINAL
from homeshop_forecast_improvement import ADOPTED_DECISIONS, predict_selected
from homeshop_scaled_error import make_scale
from homeshop_tree_study import DATA, SOURCE, prior_rows, score


C = pl.col
LEDGER = "stage1_adopted_forecasts.parquet"
MANIFEST = "stage1_adopted_model.json"
KEYS = ["scope", "target", "MGROUP", "CHANNEL", "DATE", "GOODS_CODE", "BD_PRGM_ID", "ELIGIBLE_PROMO_CODE"]


def score_channel(archive, train, cases, channel):
    targets = tv.TARGETS if channel == "TV" else online.TARGETS
    forbidden = list(targets.values())
    if channel != "TV":
        forbidden = ["SESSION_CNT", *[col for col in cases.columns if col.startswith("sample_")]]
    estimates = predict_selected(train, cases.drop(forbidden), channel)
    if not np.isfinite(estimates).all() or np.any(estimates[:, 0] < 0):
        raise ValueError(f"Invalid model outputs for {channel}")
    rows = []
    for i, (target, field) in enumerate(targets.items()):
        truth = cases[field].to_numpy()
        scales = make_scale(train, cases, channel, target)
        prior = prior_rows(archive, cases, channel, target, truth, scales)
        if channel != "TV":
            np.testing.assert_allclose(estimates[:, i], prior["retained"].to_numpy(), rtol=1e-10, atol=1e-5,
                                       err_msg=f"Online incumbent changed for {channel}/{target}")
        rows.append(prior.select(*KEYS, "actual", "scale", "pooled", C("retained").alias("previous_retained"))
                    .with_columns(pl.Series("retained", estimates[:, i])))
    return pl.concat(rows)


def summarize(ledger):
    results = []
    for channel in ("TV", "LIVE", "ONETV", "EC", "ETV"):
        subset = ledger.filter(C("scope") == "TV" if channel == "TV" else C("CHANNEL") == channel)
        for target in tv.TARGETS:
            cases = subset.filter(C("target") == target)
            truth, denom, cats = (cases[c].to_numpy() for c in ("actual", "scale", "MGROUP"))
            retained, previous, pooled = (score(truth, cases[k].to_numpy(), denom, cats)
                                          for k in ("retained", "previous_retained", "pooled"))
            results.append(dict(channel=channel, target=target, n=cases.height, nmae=retained["macro"],
                                mae=retained["mae"], previous_nmae=previous["macro"], pooled_nmae=pooled["macro"],
                                relative_reduction_pct=100 * (1 - retained["macro"] / pooled["macro"])))
    return results


def run(directory=DATA, source=SOURCE):
    original = pl.read_parquet(directory / "stage1_tree_forecasts.parquet")
    raw = pl.read_parquet(directory / "stage2_broadcast_panel.parquet")
    train, test = tv.prepare_fold(raw, FINAL, END, include_planned_units=True)
    tv_train_n, planned_n = train.height, test["SALE_EXPT_CQTY"].count()
    ledgers = [score_channel(original, train, test, "TV")]
    train, test = online.prepare_fold(online.prepare(build_panel(source), source), FINAL, END)
    for channel in ("EC", "ETV"):
        ledgers.append(score_channel(original, train, test.filter(C("CHANNEL") == channel), channel))
    ledger = pl.concat(ledgers).sort("scope", "target", "DATE", "MGROUP", "BD_PRGM_ID")
    scores = summarize(ledger)

    ablation = json.loads((directory / "stage1_tv_plan_ablation.json").read_text(encoding="utf-8"))
    expected = {(r["channel"], r["target"]): r for r in ablation["scores"]
                if r["period"] == "final" and r["variant"] == "planned_units"}
    for r in scores:
        if r["channel"] in ("TV", "LIVE", "ONETV"):
            reference = expected[r["channel"], r["target"]]
            np.testing.assert_allclose([r["n"], r["nmae"], r["mae"]],
                                       [reference["n"], reference["nmae"], reference["mae"]],
                                       rtol=1e-10, atol=1e-7)
    manifest = dict(decisions=ADOPTED_DECISIONS, ledger=LEDGER, scores=scores,
                    reference_ledger="stage1_tree_forecasts.parquet",
                    test_start=ledger["DATE"].min().isoformat(), test_end=ledger["DATE"].max().isoformat(),
                    train_n={"TV": tv_train_n, "online": train.height}, tv_test_planned_units_available=planned_n,
                    planned_quantity_assumption=ablation["assumptions"]["planned_units"],
                    baseline="Pooled mean of the corresponding outcome from mature TV or joint online training rows.",
                    scoring="Mean row absolute error divided by the training scale, times 100, averaged equally "
                            "over seven merchandise groups. Relative reduction compares against the pooled-mean error.")
    with NamedTemporaryFile(dir=directory, delete=False) as f:
        ledger.write_parquet(f)
    Path(f.name).replace(directory / LEDGER)
    save_json(manifest, directory / MANIFEST)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    result = run(args.data, args.source)
    for row in result["scores"]:
        print(row["channel"], row["target"], row["n"], round(row["nmae"], 3))
