"""Rank tree families with base inputs, then test the locked winners with extra planning features."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

import homeshop_tree_online as online
import homeshop_tree_tv as tv
from homeshop_candidate_study import PERIODS, normalized_interval, save_json
from homeshop_content_online import build_panel
from homeshop_forecast_improvement import AUDIT, retained_method
from homeshop_scaled_error import make_scale
from homeshop_tree_models import LABELS, design, predict


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
DEVELOPMENT = [p[0] for p in PERIODS[:-1]]
C = pl.col


def score(actual, forecast, denominator, categories):
    err = forecast - actual
    scaled = 100 * np.abs(err) / denominator
    groups = np.unique(categories)
    if len(groups) != 7 or not np.isfinite(scaled).all():
        raise ValueError("All seven merchandise groups require finite training-only scales")
    return dict(macro=float(np.mean([scaled[categories == g].mean() for g in groups])),
                mae=float(np.abs(err).mean()), bias_pct=float(100 * err.sum() / np.abs(actual).sum()))


class Fold:
    def __init__(self, split, adapter, channels):
        self.train, self.test = split
        self.adapter = adapter
        self.channels = channels
        self.results = {}
        self.matrices = {}
        self.scopes = {}
        for channel in channels:
            on = np.ones(self.test.height, dtype=bool) if channel == "TV" else (self.test["CHANNEL"] == channel).to_numpy()
            cases = self.test.filter(on)
            for target, col in adapter.TARGETS.items():
                scales = make_scale(self.train, cases, channel, target)
                self.scopes[channel, target] = (on, cases, cases[col].to_numpy(), scales)

    def evaluate(self, family, extra, target, channel):
        if extra not in self.matrices:
            self.matrices[extra] = design(self.train, self.test, self.adapter.fields(extra))
        key = family, extra, target
        if key not in self.results:
            x, new = self.matrices[extra]
            y = self.train[self.adapter.TARGETS[target]].to_numpy()
            self.results[key] = predict(x, y, new, family, target)
        mask, cases, actual, scales = self.scopes[channel, target]
        p = self.results[key][mask]
        stats = score(actual, p, scales["scale"].to_numpy(), cases["MGROUP"].to_numpy())
        return p, dict(**stats, n=len(p), train_n=self.train.height)


def mean_dev(records, channel, target, family, features):
    rows = [r for r in records if r["channel"] == channel and r["target"] == target and r["method"] == family
            and r["features"] == features and r["period"] in DEVELOPMENT]
    if len(rows) != len(DEVELOPMENT):
        raise ValueError("Family selection needs three pre-final validation windows")
    return float(np.mean([r["macro"] for r in rows]))


def prior_rows(saved, cases, channel, target, actual, scales):
    keys = ["BD_PRGM_ID"] if channel == "TV" else ["CHANNEL", "MGROUP", "DATE"]
    rows = saved.filter((C("scope") == channel) & (C("target") == target))
    aligned = cases.select(keys).join(rows, on=keys, how="left", validate="1:1", maintain_order="left")
    if rows.height != cases.height or not np.array_equal(actual, aligned["actual"].to_numpy()) or not np.allclose(
            scales["scale"].to_numpy(), aligned["scale"].to_numpy(), rtol=1e-12):
        raise ValueError(f"Incumbent evaluation rows or denominators differ for {channel}/{target}")
    return aligned


def run_domain(panel, adapter, channels, archive, saved):
    previous = {(r["channel"], r["target"]): retained_method(r) for r in archive["decisions"]}
    old_scores = {(r["period"], r["channel"], r["target"], r["method"]): r for r in archive["periods"]}
    rows, decisions, predictions = [], [], []
    def observe(fold, period, channel, target, family, extra):
        pred, stats = fold.evaluate(family, extra, target, channel)
        rows.append(dict(period=period, channel=channel, target=target, method=family,
                         features="enriched" if extra else "basic", **stats))
        return pred, stats
    folds = {}
    for period, origin, end in PERIODS[:-1]:
        fold = Fold(adapter.prepare_fold(panel, origin, end), adapter, channels)
        folds[period] = fold
        print(f'{" / ".join(channels)} family comparison: {period}', flush=True)
        for family in LABELS:
            for target in adapter.TARGETS:
                for channel in channels:
                    observe(fold, period, channel, target, family, False)
    winners = {}
    for ch in channels:
        for target in adapter.TARGETS:
            winner = min(LABELS, key=lambda m: (mean_dev(rows, ch, target, m, "basic"), m))
            for period, fold in folds.items():
                observe(fold, period, ch, target, winner, True)
            basic = mean_dev(rows, ch, target, winner, "basic")
            enriched = mean_dev(rows, ch, target, winner, "enriched")
            winners[ch, target] = (winner, enriched < basic, basic, enriched)
    folds.clear()
    audit = {}
    for period, origin, end in (AUDIT, PERIODS[-1]):
        fold = Fold(adapter.prepare_fold(panel, origin, end), adapter, channels)
        print(f'{" / ".join(channels)} locked evaluation: {period}', flush=True)
        for (ch, target), (winner, extra, dev_basic, dev_enriched) in winners.items():
            p0, s0 = observe(fold, period, ch, target, winner, False)
            p1, s1 = observe(fold, period, ch, target, winner, True)
            candidate, stats = (p1, s1) if extra else (p0, s0)
            incumbent = previous[ch, target]
            old = old_scores[period, ch, target, incumbent]
            if stats["n"] != old["n"]:
                raise ValueError("Mismatch against previous evaluation count")
            if period == AUDIT[0]:
                audit[ch, target] = (stats["macro"], old["macro"])
                continue
            _, cases, actual, scales = fold.scopes[ch, target]
            aligned = prior_rows(saved, cases, ch, target, actual, scales)
            reference = aligned["retained_forecast"].to_numpy()
            den, cats = scales["scale"].to_numpy(), cases["MGROUP"].to_numpy()
            original = score(actual, reference, den, cats)
            if not np.isclose(old["macro"], original["macro"], atol=1e-8):
                raise ValueError("Published incumbent metric differs from original predictions")
            clusters = (cases["GOODS_CODE"] if ch == "TV" else cases["DATE"].dt.truncate("1w")).to_numpy()
            interval = normalized_interval(scales, np.abs(candidate-actual) - np.abs(reference-actual), clusters, ch)
            a, old_a = audit[ch, target]
            old_dev = float(np.mean([old_scores[d, ch, target, incumbent]["macro"] for d in DEVELOPMENT]))
            adopt = bool(min(dev_basic, dev_enriched) < old_dev and a < old_a and interval[1] < 0)
            retained = candidate if adopt else reference
            final = stats if adopt else original
            decisions.append(dict(channel=ch, target=target, family=winner, features="enriched" if extra else "basic",
                dev_basic=dev_basic, dev_enriched=dev_enriched, dev_incumbent=old_dev,
                audit_candidate=a, audit_incumbent=old_a, final_basic=s0["macro"], final_enriched=s1["macro"],
                final_candidate=stats["macro"], final_incumbent=original["macro"], interval=interval, adopt=adopt,
                incumbent=incumbent, final_n=len(actual), final_mae=final["mae"], final_bias=final["bias_pct"],
                final_retained=final["macro"]))
            pooled = float(fold.train[adapter.TARGETS[target]].mean())
            predictions.append(aligned.select("scope","target","MGROUP","CHANNEL","DATE","GOODS_CODE",
                   "BD_PRGM_ID","ELIGIBLE_PROMO_CODE","actual","scale",C("retained_forecast").alias("incumbent"))
                .with_columns(pl.lit(pooled).alias("pooled"), pl.Series("basic", p0), pl.Series("enriched",p1),
                              pl.Series("candidate",candidate), pl.Series("retained",retained)))
    return rows, decisions, predictions


def breakdown(predictions):
    metrics = ["incumbent", "candidate", "retained", "pooled"]
    errors = [(100*(C(k)-C("actual")).abs()/C("scale")).mean().alias(k) for k in metrics]
    mae = (C("retained")-C("actual")).abs().mean().alias("retained_mae")
    categories = (predictions.group_by("scope","target","MGROUP").agg(pl.len().alias("n"), *errors, mae)
                  .rename({"scope":"channel","MGROUP":"category"}).sort("channel","target","category").to_dicts())
    by_group = predictions.group_by("scope","target","CHANNEL","MGROUP").agg(pl.len().alias("n"), *errors, mae)
    by_channel = (by_group.group_by("scope","target","CHANNEL").agg(C("n").sum(), C(metrics).mean(),
                  ((C("retained_mae")*C("n")).sum()/C("n").sum()).alias("retained_mae"))
                  .rename({"scope":"channel","CHANNEL":"format"}).sort("format","target").to_dicts())
    return categories, by_channel


def run(directory=DATA, source=SOURCE):
    saved = pl.read_parquet(directory/"stage1_selected_forecasts.parquet")
    archive = json.loads((directory/"stage1_forecast_improvement.json").read_text(encoding="utf-8"))
    rows, decisions, preds, inputs = [], [], [], {}
    for module, chs in ((tv, ["TV"]), (online, ["EC","ETV"])):
        panel = (pl.read_parquet(directory/"stage2_broadcast_panel.parquet") if chs == ["TV"]
                 else online.prepare(build_panel(source), source))
        r, d, p = run_domain(panel, module, chs, archive, saved)
        rows.extend(r)
        decisions.extend(d)
        preds.extend(p)
        base = sum(module.fields(False), [])
        inputs["TV" if chs == ["TV"] else "online"] = {"basic":base, "added":[x for x in sum(module.fields(True), []) if x not in base]}
    forecasts = pl.concat(preds, how="vertical_relaxed").sort("scope","target","DATE","MGROUP","BD_PRGM_ID")
    cats, formats = breakdown(forecasts)
    result = dict(periods=rows, decisions=decisions, categories=cats, by_channel=formats, inputs=inputs)
    with NamedTemporaryFile(dir=directory, delete=False) as fp:
        forecasts.write_parquet(fp)
    Path(fp.name).replace(directory/"stage1_tree_forecasts.parquet")
    save_json(result, directory/"stage1_tree_comparison.json")
    return result


if __name__ == "__main__":
    options = ArgumentParser(description=__doc__)
    options.add_argument("--data", type=Path, default=DATA)
    options.add_argument("--source", type=Path, default=SOURCE)
    args = options.parse_args()
    from homeshop_tree_report import write_report

    result = run(args.data, args.source)
    print(write_report(args.data, result), flush=True)
