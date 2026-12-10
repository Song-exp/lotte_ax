"""Second-pass, pre-treatment-only E1/E2 design checks.

ATT odds weights below are balance diagnostics, not C7 stacking weights and
not evidence that conditional parallel trends or positivity holds.
"""
import numpy as np
import polars as pl

from src.causal_eda import MAIN_ARMS, START


def load_cached_context(root):
    """Fast diagnostic replay after the notebook has generated validated S2/S4/S5.

    This does not regenerate eligibility or scores; rerun Part B if inputs/rules
    change. The notebook itself passes its fresh in-memory context instead.
    """
    from pathlib import Path
    from src.causal_eda import CUTOFF, pre_features
    from src.promo_types import load_promos

    root = Path(root)
    out = root / "data/processed/causal_eda"
    master = pl.read_parquet(out / "item_master.parquet")
    activity = pl.read_parquet(out / "item_activity.parquet")
    blocks = pl.read_parquet(out / "onsets.parquet")
    codes = master["item"].to_list()
    nday = (CUTOFF - START).days + 1
    units = np.zeros((len(codes), nday)); revenue = np.zeros_like(units)
    daily = pl.read_parquet(root / "data/processed/item_day_sales.parquet").filter(pl.col("date") <= CUTOFF).with_columns(
        d=(pl.col("date") - pl.lit(START)).dt.total_days()).join(master.select("item").with_row_index("i"), on="item", how="left")
    assert daily["i"].null_count() == 0
    i, d = daily["i"].to_numpy(), daily["d"].to_numpy()
    units[i, d], revenue[i, d] = daily["units"].to_numpy(), daily["revenue"].to_numpy()
    promo = np.zeros_like(units, dtype=bool)
    lookup = {v: i for i, v in enumerate(codes)}
    for r in blocks.iter_rows(named=True):
        a, b = max(0, (r["start"] - START).days), min(nday, (r["end"] - START).days + 1)
        promo[lookup[r["item"]], a:b] = True
    a7 = pl.read_csv(root / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0).select(
        item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6), ST_YMD=pl.col("ST_YMD"),
        price=pl.col("ST_SLEM_AMT").str.replace_all(",", "").cast(pl.Float64, strict=False))
    ctx = dict(root=root, out=out, master=master, activity=activity, blocks=blocks, codes=codes, lookup=lookup,
               units=units, revenue=revenue, promo=promo, a7=a7,
               promos=load_promos(root / "data/processed/b5_raw.parquet"),
               eligible=pl.read_parquet(out / "eligible_onsets.parquet"))
    ctx["features"] = {t: pre_features(ctx, t) for t in ctx["eligible"]["start"].unique()}
    ctx["control_pools"] = {}
    for (t, layer), _ in ctx["eligible"].group_by("start", "layer"):
        a = (t - START).days
        stop = a + (28 if layer == "A" else 56)
        assert stop <= nday
        clean = ~promo[:, a - 28:stop].any(axis=1)
        ctx["control_pools"][(t, layer)] = ctx["features"][t].filter(pl.Series(clean), pl.col("stable"), pl.col("pre_all4"), pl.col("pre_mean") >= 10)
    return ctx


def pre_bins(units, promo, indices, onset_day):
    """Twelve complete seven-day bins; unavailable days stay missing, never zero."""
    n = len(indices)
    sales = np.full((n, 12), np.nan)
    treated_days = np.zeros((n, 12), dtype=int)
    observed = np.zeros((n, 12), dtype=int)
    for k, e in enumerate(range(-12, 0)):
        lo, hi = onset_day + 7 * e, onset_day + 7 * (e + 1)
        start, end = max(lo, 0), min(hi, units.shape[1])
        days = max(0, end - start)
        observed[:, k] = days
        if days:
            treated_days[:, k] = promo[indices, start:end].sum(axis=1)
        if days == 7:
            sales[:, k] = units[indices, start:end].sum(axis=1)
    logs = np.full_like(sales, np.nan)
    nonnegative = np.isfinite(sales) & (sales >= 0)
    logs[nonnegative] = np.log1p(sales[nonnegative])
    return sales, logs, treated_days, observed


def pre_metrics(logs, promo_days, observed):
    """No slope from a partial/negative week; contamination is a separate flag."""
    slope = np.full(len(logs), np.nan)
    dip = np.full(len(logs), np.nan)
    eight = logs[:, 4:]
    complete8 = (observed[:, 4:] == 7).all(axis=1)
    valid8 = np.isfinite(eight).all(axis=1)
    x = np.arange(-8, 0, dtype=float)
    centered = x - x.mean()
    slope[valid8] = (eight[valid8] @ centered) / (centered @ centered)
    dip[valid8] = eight[valid8, 6:].mean(axis=1) - eight[valid8, :4].mean(axis=1)
    return {
        "slope8": slope, "dip": dip, "observed8": complete8,
        "promo_days8": promo_days[:, 4:].sum(axis=1),
        "clean8": complete8 & (promo_days[:, 4:].sum(axis=1) == 0) & valid8,
        "observed12": (observed == 7).all(axis=1),
        "valid12": (observed == 7).all(axis=1) & np.isfinite(logs).all(axis=1),
        "clean12": (observed == 7).all(axis=1) & (promo_days.sum(axis=1) == 0) & np.isfinite(logs).all(axis=1),
    }


def extended_pretrends(ctx):
    """Long-pre panel and fixed-composition curves, with explicit history loss."""
    panels, metrics = [], []
    eligible = ctx["eligible"].filter(pl.col("layer") == "A", pl.col("arm").is_in(MAIN_ARMS))
    for (arm, t), events in eligible.group_by("arm", "start"):
        pool = ctx["control_pools"][(t, "A")]
        codes = events["item"].to_list() + pool["item"].to_list()
        status = np.r_[np.ones(events.height, dtype=bool), np.zeros(pool.height, dtype=bool)]
        indices = np.array([ctx["lookup"][v] for v in codes], dtype=int)
        sales, logs, promo, observed = pre_bins(ctx["units"], ctx["promo"], indices, (t - START).days)
        m = pre_metrics(logs, promo, observed)
        metric = pl.DataFrame({"arm": [arm] * len(codes), "t": [t] * len(codes), "item": codes,
                               "treated": status, **m}).with_columns(pl.col("slope8", "dip").fill_nan(None))
        metrics.append(metric)
        panel = pl.DataFrame({
            "arm": [arm] * (len(codes) * 12), "t": [t] * (len(codes) * 12),
            "item": np.repeat(codes, 12), "treated": np.repeat(status, 12),
            "e": np.tile(np.arange(-12, 0), len(codes)), "units": sales.ravel(), "log_units": logs.ravel(),
            "promo_days": promo.ravel(), "observed_days": observed.ravel(),
            "clean8": np.repeat(m["clean8"], 12), "clean12": np.repeat(m["clean12"], 12),
            "observed12": np.repeat(m["observed12"], 12),
            "valid12": np.repeat(m["valid12"], 12),
        }).with_columns(pl.col("units", "log_units").fill_nan(None))
        panels.append(panel)
    panel, metric = pl.concat(panels), pl.concat(metrics)
    coverage = metric.group_by("arm", "treated").agg(
        observations=pl.len(), observed8=pl.col("observed8").sum(), clean8=pl.col("clean8").sum(),
        observed12=pl.col("observed12").sum(), clean12=pl.col("clean12").sum(),
        prior_promo8=(pl.col("promo_days8") > 0).sum()).sort("arm", "treated")
    curves = []
    # Raw: varying risk sets. Fixed12: common history availability. Clean12: no prior promo.
    for name, flag in [("available", None), ("fixed12", "valid12"), ("clean12", "clean12")]:
        selected = panel if flag is None else panel.filter(pl.col(flag))
        means = selected.filter(pl.col("log_units").is_not_null()).group_by("arm", "t", "treated", "e").agg(
            mean_log=pl.col("log_units").mean(), n=pl.len())
        # Each e uses the same set of cohort dates on BOTH sides.
        paired = means.filter(pl.col("treated")).select("arm", "t", "e", t_log=pl.col("mean_log"), nt=pl.col("n")).join(
            means.filter(~pl.col("treated")).select("arm", "t", "e", c_log=pl.col("mean_log"), nc=pl.col("n")), on=["arm", "t", "e"])
        for treated, column, count in [(True, "t_log", "nt"), (False, "c_log", "nc")]:
            curves.append(paired.group_by("arm", "e").agg(
                mean_log=(pl.col(column) * pl.col("nt")).sum() / pl.col("nt").sum(),
                n=pl.col(count).sum(), treated_weight=pl.col("nt").sum(), cohorts=pl.len(),
            ).with_columns(treated=pl.lit(treated), sample=pl.lit(name)))
    summary = []
    for flag in ["observed8", "clean8"]:
        for (arm, t), frame in metric.filter(pl.col(flag), pl.col("slope8").is_not_null()).group_by("arm", "t"):
            x, y = frame.filter(pl.col("treated")), frame.filter(~pl.col("treated"))
            for c in ["slope8", "dip"]:
                if x.height and y.height:
                    sd = y[c].std() if y.height > 1 else None
                    difference = x[c].mean() - y[c].mean()
                    summary.append({"sample": flag, "arm": arm, "t": t, "feature": c,
                                    "treated": x.height, "controls": y.height,
                                    "treated_mean": x[c].mean(), "control_mean": y[c].mean(),
                                    "difference": difference,
                                    "difference_in_control_sd": difference / sd if sd and sd > 0 else None})
    tables = {"extended_pre_panel": panel, "extended_pre_metrics": metric, "extended_pre_coverage": coverage,
              "extended_pre_curves": pl.concat(curves), "extended_pre_comparison": pl.DataFrame(summary)}
    for name, table in tables.items():
        table.write_parquet(ctx["out"] / f"{name}.parquet")
    return tables


def normalized_att_weights(labels, strata, scores=None):
    """Controls sum to treated count in each supported stratum; no trimming.

    A stratum without either side gets zero on BOTH sides. Scores are clipped
    only for numerical division, with clipping counts reported by the caller.
    """
    labels = np.asarray(labels, dtype=bool)
    weights = np.zeros(len(labels))
    for s in set(strata):
        mask = np.array([v == s for v in strata])
        treated, control = mask & labels, mask & ~labels
        if not treated.any() or not control.any():
            continue
        base = np.ones(control.sum())
        if scores is not None:
            p = np.clip(np.asarray(scores)[control], 1e-8, 1 - 1e-8)
            base = p / (1 - p)
        weights[treated] = 1
        weights[control] = base * treated.sum() / base.sum()
    return weights


def _weighted_mean(values, weights):
    valid = np.isfinite(values) & (weights > 0)
    return float(np.average(values[valid], weights=weights[valid])) if valid.any() else None


def _ess(weights):
    weights = np.asarray(weights)
    return float(weights.sum() ** 2 / (weights @ weights)) if (weights > 0).any() else 0.


def _smd(treated_mean, control_mean, reference_sd):
    """Zero variance with different constants is separation, not missing balance."""
    if treated_mean is None or control_mean is None or not np.isfinite(reference_sd):
        return None
    difference = treated_mean - control_mean
    if reference_sd > 0:
        return difference / reference_sd
    return 0. if abs(difference) < 1e-12 else float(np.copysign(np.inf, difference))


def overlap_and_balance(ctx):
    """Exact category support + grouped-OOF ATT odds, without effect outcomes.

    A full-sample baseline and a SAME-treated-population baseline are separate:
    balance gains cannot be credited to weighting if difficult cases vanished.
    """
    summaries, balances, weights_out, support, category_balance, within = [], [], [], [], [], []
    eligible = ctx["eligible"].filter(pl.col("layer") == "A", pl.col("arm").is_in(MAIN_ARMS))
    for arm in MAIN_ARMS:
        frames = []
        for (t,), events in eligible.filter(pl.col("arm") == arm).group_by("start"):
            treated = ctx["features"][t].filter(pl.col("item").is_in(events["item"].implode()))
            frames.extend([treated.with_columns(treated=pl.lit(True), t=pl.lit(t)),
                           ctx["control_pools"][(t, "A")].with_columns(treated=pl.lit(False), t=pl.lit(t))])
        if not frames:
            continue
        frame = pl.concat(frames).with_columns(
            log_price=pl.when(pl.col("normal_pre") > 0).then(pl.col("normal_pre").log()),
            cost_missing=pl.col("cost_ratio_pre").is_null(), price_missing=pl.col("normal_pre").is_null())
        scores = pl.read_parquet(ctx["out"] / f"propensity_{arm}.parquet").with_columns(t=pl.col("cohort").str.to_date()).select(
            "item", "t", pl.col("treated").cast(pl.Boolean), "score")
        assert scores.unique(["item", "t", "treated"]).height == scores.height
        frame = frame.join(scores, on=["item", "t", "treated"], how="left", maintain_order="left", validate="1:1")
        assert frame["score"].null_count() == 0, "stale/missing grouped-OOF scores; rerun design_diagnostics"
        y, p = frame["treated"].to_numpy(), frame["score"].to_numpy()
        keys = list(zip(frame["t"].to_list(), frame["mddv"].to_list()))
        dates = frame["t"].to_list()
        exact = normalized_att_weights(y, keys)
        supported = exact > 0
        # Same retained treated items, but original broad date-matched control pool.
        retained_baseline_labels = y & supported
        dates_with_retained = set(frame.filter(pl.Series(retained_baseline_labels))["t"].to_list())
        retained_baseline = np.array([(not treated and t in dates_with_retained) or kept
                                      for treated, t, kept in zip(y, dates, retained_baseline_labels)])
        baseline_weights = normalized_att_weights(y[retained_baseline], [d for d, keep in zip(dates, retained_baseline) if keep])
        retained_weights = np.zeros(len(y)); retained_weights[retained_baseline] = baseline_weights
        methods = {"raw_full": normalized_att_weights(y, dates), "raw_retained": retained_weights,
                   "exact_category": exact, "exact_category_att": normalized_att_weights(y, keys, p)}
        for (t, category), group in frame.group_by("t", "mddv"):
            x, c = group.filter(pl.col("treated")), group.filter(~pl.col("treated"))
            low = c["score"].min() if c.height else None
            high = c["score"].max() if c.height else None
            support.append({"arm": arm, "t": t, "mddv": category, "treated": x.height, "controls": c.height,
                            "control_min": low, "control_max": high,
                            "treated_outside_control_range": int(((x["score"] < low) | (x["score"] > high)).sum()) if x.height and c.height >= 2 else None})
        features = ["pre_log", "pre_trend", "log_price", "no_history", "cost_ratio_pre", "cost_missing", "price_missing"]
        # Freeze the denominator on the retained-population baseline for all methods.
        denominators = {}
        for c in features:
            v = frame[c].cast(pl.Float64).to_numpy()
            xt, xc = v[y & (retained_weights > 0)], v[~y & (retained_weights > 0)]
            xt, xc = xt[np.isfinite(xt)], xc[np.isfinite(xc)]
            denominators[c] = np.sqrt((np.var(xt, ddof=1) + np.var(xc, ddof=1)) / 2) if min(len(xt), len(xc)) > 1 else np.nan
        for method, w in methods.items():
            control = ~y & (w > 0)
            by_item = pl.DataFrame({"item": frame["item"], "w": np.where(~y, w, 0.)}).group_by("item").agg(pl.col("w").sum())["w"].to_numpy()
            summaries.append({"arm": arm, "method": method, "treated": int((y & (w > 0)).sum()),
                              "treated_original": int(y.sum()), "controls": int(control.sum()),
                              "control_ess_rows": _ess(w[~y]), "control_ess_items": _ess(by_item),
                              "max_control_weight": float(w[~y].max()),
                              "control_top1pct_share": float(np.sort(w[control])[-max(1, int(np.ceil(control.sum() * .01))):].sum() / w[control].sum()),
                              "numerical_score_clips": int(((p < 1e-8) | (p > 1 - 1e-8)).sum()) if method.endswith("_att") else 0})
            for c in features:
                v = frame[c].cast(pl.Float64).to_numpy()
                mt, mc = _weighted_mean(v[y], w[y]), _weighted_mean(v[~y], w[~y])
                sd = denominators[c]
                smd = _smd(mt, mc, sd)
                balances.append({"arm": arm, "method": method, "feature": c, "smd": smd,
                                 "treated_mean": mt, "control_mean": mc, "reference_sd": float(sd) if np.isfinite(sd) else None})
            for category in frame["mddv"].unique():
                flag = (frame["mddv"] == category).to_numpy()
                category_balance.append({"arm": arm, "method": method, "mddv": category,
                                         "treated_share": float(w[y & flag].sum() / w[y].sum()),
                                         "control_share": float(w[~y & flag].sum() / w[~y].sum())})
            weights_out.append(frame.select("item", "t", "mddv", "treated", "score").with_columns(
                arm=pl.lit(arm), method=pl.lit(method), weight=pl.Series(w)))
            if method == "exact_category_att":
                weighted = frame.with_columns(weight=pl.Series(w)).filter(pl.col("weight") > 0)
                for (t, category), group in weighted.group_by("t", "mddv"):
                    x, cframe = group.filter(pl.col("treated")), group.filter(~pl.col("treated"))
                    for c in ["pre_log", "pre_trend", "log_price", "no_history"]:
                        xv, cv = x[c].cast(pl.Float64).to_numpy(), cframe[c].cast(pl.Float64).to_numpy()
                        xv, cv = xv[np.isfinite(xv)], cv[np.isfinite(cv)]
                        sd = np.sqrt((np.var(xv, ddof=1) + np.var(cv, ddof=1)) / 2) if min(len(xv), len(cv)) > 1 else np.nan
                        mt = _weighted_mean(x[c].cast(pl.Float64).to_numpy(), x["weight"].to_numpy())
                        mc = _weighted_mean(cframe[c].cast(pl.Float64).to_numpy(), cframe["weight"].to_numpy())
                        value = _smd(mt, mc, sd)
                        within.append({"arm": arm, "t": t, "mddv": category, "feature": c,
                                       "treated": x.height, "controls": cframe.height, "smd": value,
                                       "smd_status": "small_or_missing" if value is None else "constant_separation" if np.isinf(value) else "estimable"})
    tables = {"overlap_summary": pl.DataFrame(summaries), "weighted_balance": pl.DataFrame(balances),
              "design_weights": pl.concat(weights_out), "category_support": pl.DataFrame(support, infer_schema_length=None),
              "category_balance": pl.DataFrame(category_balance), "within_stratum_balance": pl.DataFrame(within, infer_schema_length=None)}
    # These assertions concern sample construction, not causal identification.
    for (arm,), group in tables["design_weights"].group_by("arm"):
        retained_sets = []
        for name in ["raw_retained", "exact_category", "exact_category_att"]:
            selected = group.filter(pl.col("method") == name, pl.col("treated"), pl.col("weight") > 0)
            retained_sets.append(set(selected.select("item", "t").iter_rows()))
        assert retained_sets[0] == retained_sets[1] == retained_sets[2]
    assert tables["design_weights"]["weight"].is_finite().all()
    exact_categories = tables["category_balance"].filter(pl.col("method").is_in(["exact_category", "exact_category_att"]))
    assert (exact_categories["treated_share"] - exact_categories["control_share"]).abs().max() < 1e-10
    for name, table in tables.items():
        table.write_parquet(ctx["out"] / f"{name}.parquet")
    return tables
