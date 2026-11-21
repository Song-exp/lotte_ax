"""Part B descriptive diagnostics. No treatment-effect model is fitted here.

All design diagnostics stop on September 30; October/November stay untouched.
Cached POS input must have the Part A balanced-store and return rules applied.
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.promo_types import load_promos


START = date(2025, 1, 1)
CUTOFF = date(2025, 9, 30)
MAIN_ARMS = ["gift_1p1", "gift_2p1", "disc_uncond", "disc_cond"]


def merge_blocks(promos):
    """Merge overlapping/adjacent intervals across ALL arms, including exclusions.

    A null previous end does not establish pre-2025 treatment-free history.
    First-28-day arm purity includes excluded records and later arm changes.
    """
    records = []
    for key, frame in promos.sort("item", "start", "end").group_by("item", maintain_order=True):
        item = key[0]
        blocks = []
        for row in frame.iter_rows(named=True):
            if not blocks or row["start"] > blocks[-1]["end"] + timedelta(days=1):
                blocks.append({"start": row["start"], "end": row["end"], "rows": [row]})
            else:
                blocks[-1]["end"] = max(blocks[-1]["end"], row["end"])
                blocks[-1]["rows"].append(row)
        for j, block in enumerate(blocks):
            first = [r for r in block["rows"] if r["start"] <= block["start"] + timedelta(days=27)]
            arms = {r["arm"] for r in first}
            pure = len(arms) == 1 and None not in arms
            previous = blocks[j - 1]["end"] if j else None
            following = blocks[j + 1]["start"] if j + 1 < len(blocks) else None
            # Observed gaps are lower bounds when history reaches the data boundary.
            records.append({
                "item": item, "start": block["start"], "end": block["end"],
                "duration": (block["end"] - block["start"]).days + 1,
                "arm": next(iter(arms)) if pure else "mixed_or_excluded",
                "pure28": pure,
                "previous_end": previous, "next_start": following,
                "gap_before": (block["start"] - (previous or (START - timedelta(days=1)))).days - 1,
                "gap_after": ((following or date(2026, 1, 1)) - block["end"]).days - 1,
                "left_censored": block["start"] == START,
                "right_censored": block["end"] == date(2025, 12, 31),
            })
    return pl.DataFrame(records, infer_schema_length=None).sort("item", "start").with_row_index("onset_id")


def _summary(rows, groups, **aggregations):
    return rows.group_by(groups).agg(**aggregations).sort(groups)


def prepare(root, item_day, items, annual_activity, b4, a7):
    """Build reusable S2/S4/S5 and a training-only dense daily grid."""
    root = Path(root)
    out = root / "data/processed/causal_eda"
    out.mkdir(parents=True, exist_ok=True)
    promos = load_promos(root / "data/processed/b5_raw.parquet").filter(
        pl.col("item").is_in(items["item"].implode()))
    blocks = merge_blocks(promos)
    blocks.write_parquet(out / "onsets.parquet")
    master = items.select("item", "name").join(
        b4.select("item", lrdv=pl.col("ITEM_LRDV_NM").str.strip_chars(),
                  mddv=pl.col("ITEM_MDDV_NM").str.strip_chars(),
                  sddv=pl.col("ITEM_SMDV_NM").str.strip_chars()).unique("item"), on="item", how="left")
    assert master["item"].n_unique() == master.height
    assert master["mddv"].null_count() == 0
    master.write_parquet(out / "item_master.parquet")
    codes = master["item"].to_list()
    lookup = {v: i for i, v in enumerate(codes)}
    nday = (CUTOFF - START).days + 1
    units = np.zeros((len(codes), nday))
    revenue = np.zeros_like(units)
    promo = np.zeros_like(units, dtype=bool)
    for r in item_day.filter(pl.col("date") <= CUTOFF).iter_rows(named=True):
        i, j = lookup[r["item"]], (r["date"] - START).days
        units[i, j], revenue[i, j] = r["units"], r["revenue"]
    for r in blocks.iter_rows(named=True):
        a, b = max(0, (r["start"] - START).days), min(nday, (r["end"] - START).days + 1)
        promo[lookup[r["item"]], a:b] = True
    # 38 complete Monday-Sunday weeks, Jan 6 through Sep 28. No holdout sales.
    week_starts = list(range(5, nday - 6, 7))
    weekly = np.stack([units[:, d:d + 7].sum(axis=1) for d in week_starts], axis=1)
    activity = pl.DataFrame({"item": codes, "train_wk_ratio": (weekly > 0).mean(axis=1)})
    activity = activity.join(annual_activity.rename({"wk_ratio": "annual_wk_ratio"}), on="item", how="left", maintain_order="left").with_columns(
        stable=pl.col("train_wk_ratio") >= .8,
        annual_stable=pl.col("annual_wk_ratio") >= .8)
    activity.write_parquet(out / "item_activity.parquet")
    stable = activity["stable"].to_numpy()
    assert activity["item"].to_list() == codes
    # Calendar panel: final monthly bin has 7-10 days; keep days and daily mean explicit.
    calendar_rows = []
    for m in range(1, 10):
        for d in [1, 8, 15, 22]:
            first = date(2025, m, d)
            last = date(2025, m, d + 6) if d < 22 else (date(2025, m + 1, 1) - timedelta(days=1))
            a, b = (first - START).days, (last - START).days + 1
            for i in np.flatnonzero(stable):
                calendar_rows.append({"item": codes[i], "bin": first, "days": b - a,
                                      "units": units[i, a:b].sum(), "revenue": revenue[i, a:b].sum(),
                                      "promo": bool(promo[i, a:b].any())})
    calendar = pl.DataFrame(calendar_rows).with_columns(daily_units=pl.col("units") / pl.col("days"))
    calendar.write_parquet(out / "item_calendar_panel.parquet")
    return dict(root=root, out=out, promos=promos, blocks=blocks, master=master, activity=activity,
                codes=codes, lookup=lookup, units=units, revenue=revenue, promo=promo, stable=stable,
                calendar=calendar, a7=a7)


def pre_features(ctx, t):
    """Features available strictly before t; no all-year price/cost fallbacks."""
    a = (t - START).days
    u, rev, pr = ctx["units"], ctx["revenue"], ctx["promo"]
    before = u[:, a - 28:a]
    week = before.reshape(len(u), 4, 7).sum(axis=2)
    normal = np.full(len(u), np.nan)
    source = [None] * len(u)
    costs = np.full(len(u), np.nan)
    past = ctx["promos"].filter(pl.col("start") < t)
    b5price = {r["item"]: r["price"] for r in past.filter(pl.col("price") > 0).sort("start").iter_rows(named=True)}
    b5cost = dict(past.filter((pl.col("promo_cost") > 0) & (pl.col("price") > 0))
                  .group_by("item").agg(r=(pl.col("promo_cost") / pl.col("price")).median()).iter_rows())
    a7past = ctx["a7"].with_columns(asof=pl.col("ST_YMD").str.replace_all("-", "").str.to_date("%Y%m%d", strict=False))
    a7price = {r["item"]: r["price"] for r in a7past.filter((pl.col("asof") < t) & (pl.col("price") > 0))
               .sort("asof").iter_rows(named=True)}
    for i, code in enumerate(ctx["codes"]):
        good = (~pr[i, a - 28:a]) & (before[i] > 0) & (rev[i, a - 28:a] > 0)
        if good.sum() >= 7:
            normal[i] = np.median(rev[i, a - 28:a][good] / before[i][good])
            source[i] = "pre_nonpromo"
        elif code in b5price:
            normal[i], source[i] = b5price[code], "past_B5"
        elif code in a7price:
            normal[i], source[i] = a7price[code], "past_A7"
        costs[i] = b5cost.get(code, np.nan)
    return pl.DataFrame({
        "item": ctx["codes"], "pre_mean": week.mean(axis=1),
        "pre_all4": (week > 0).all(axis=1),
        "pre_log": np.log1p(np.maximum(week.mean(axis=1), 0)),
        "pre_trend": np.log1p(np.maximum(week[:, 2:].sum(axis=1), 0)) - np.log1p(np.maximum(week[:, :2].sum(axis=1), 0)),
        "normal_pre": normal, "normal_src": source, "cost_ratio_pre": costs,
        "no_history": ~pr[:, :a].any(axis=1),
    }).with_columns(pl.col("normal_pre", "cost_ratio_pre").fill_nan(None)).join(
        ctx["master"].select("item", "mddv", "lrdv"), on="item", maintain_order="left").join(
        ctx["activity"].select("item", "stable"), on="item", maintain_order="left")


def eligibility(ctx):
    """S6 preliminary flows and exact-date control pools for each event window."""
    candidates = ctx["blocks"].filter(pl.col("start").is_between(date(2025, 2, 1), CUTOFF))
    features = {t: pre_features(ctx, t) for t in candidates["start"].unique().sort().to_list()}
    assert all(f["item"].to_list() == ctx["codes"] for f in features.values()), "array/frame item order mismatch"
    ctx["features"] = features
    events, flow = [], []
    steps = ["0_candidates", "1_clean28", "2_single_arm", "3_stable_train", "4_pre_all4", "5_pre_mean10", "6_layer_window"]
    for layer in ["A", "B"]:
        for arm in MAIN_ARMS + ["pay", "mixed_or_excluded"]:
            rows = []
            for r in candidates.filter(pl.col("arm") == arm).iter_rows(named=True):
                f = features[r["start"]].filter(pl.col("item") == r["item"]).row(0, named=True)
                a = (r["start"] - START).days
                stop = a + (28 if layer == "A" else 56)
                # Layer B also protects 28 days AFTER the actual end (30/31-day blocks).
                layer_ok = r["duration"] >= 28 if layer == "A" else (28 <= r["duration"] <= 31 and r["gap_after"] >= 28 and r["end"] + timedelta(days=28) <= CUTOFF)
                checks = [True, r["gap_before"] >= 28, r["pure28"], f["stable"], f["pre_all4"], f["pre_mean"] >= 10,
                          layer_ok and stop <= ctx["units"].shape[1]]
                active = True
                passed = []
                for check in checks:
                    active = active and bool(check)
                    passed.append(active)
                rows.append((r["item"], passed))
                if not active:
                    continue
                # A control must be untreated throughout the exact subexperiment window.
                clean = ~ctx["promo"][:, a - 28:stop].any(axis=1)
                pool = features[r["start"]].filter(pl.Series(clean), pl.col("stable"), pl.col("pre_all4"), pl.col("pre_mean") >= 10)
                events.append({**r, **{k: f[k] for k in ["pre_mean", "pre_trend", "normal_pre", "normal_src", "mddv", "lrdv"]},
                               "layer": layer, "n_controls": pool.height,
                               "same_category_controls": pool.filter(pl.col("mddv") == f["mddv"]).height,
                               "normal_missing": f["normal_pre"] is None})
                ctx.setdefault("control_pools", {})[(r["start"], layer)] = pool
            for k, step in enumerate(steps):
                remaining = [item for item, checks in rows if checks[k]]
                flow.append({"layer": layer, "arm": arm, "step": step, "onsets": len(remaining), "items": len(set(remaining))})
    result = pl.DataFrame(events, infer_schema_length=None)
    result.write_parquet(ctx["out"] / "eligible_onsets.parquet")
    flows = pl.DataFrame(flow)
    flows.write_csv(ctx["out"] / "eligibility_flow.csv")
    ctx["eligible"] = result
    ctx["flow"] = flows
    return flows


def quality_and_distribution(ctx):
    """E10/E5: pre-onset bins only; negative net sales are never clipped to log."""
    rows, quality = [], []
    seen_control_pools = set()
    for r in ctx["eligible"].filter(pl.col("layer") == "A").iter_rows(named=True):
        i, a = ctx["lookup"][r["item"]], (r["start"] - START).days
        pre = ctx["units"][i, a - 28:a]
        registered = ctx["promos"].filter(pl.col("item") == r["item"],
                                         pl.col("start") <= r["start"] + timedelta(days=27),
                                         pl.col("end") >= r["start"], pl.col("price") > 0)["price"].median()
        ref_ratio = r["normal_pre"] / registered if registered and r["normal_pre"] else None
        quality.append({"onset_id": r["onset_id"], "arm": r["arm"], "normal_missing": r["normal_missing"],
                        "negative_days": int((pre < 0).sum()), "gap_before": r["gap_before"],
                        "pre_price_to_registered": ref_ratio,
                        "price_reference_mismatch": abs(ref_ratio - 1) > .05 if ref_ratio is not None else None})
        pool = ctx["control_pools"][(r["start"], "A")]
        # Materialize a shared pool once, rather than building millions of duplicates.
        key = (r["start"], r["arm"])
        observations = [(r["item"], True)]
        if key not in seen_control_pools:
            observations.extend((c, False) for c in pool["item"].to_list())
            seen_control_pools.add(key)
        for code, treated in observations:
            j = ctx["lookup"][code]
            for e in range(-4, 0):
                d = a + e * 7
                rows.append({"t": r["start"], "arm": r["arm"], "item": code, "treated": treated, "e": e,
                             "units": float(ctx["units"][j, d:d + 7].sum()),
                             "revenue": float(ctx["revenue"][j, d:d + 7].sum())})
    panel = pl.DataFrame(rows).unique(["t", "arm", "item", "treated", "e"])
    panel.write_parquet(ctx["out"] / "pre_event_panel.parquet")
    q = pl.DataFrame(quality)
    q.write_csv(ctx["out"] / "onset_quality.csv")
    dist = _summary(panel, ["arm", "treated"], bins=pl.len(), zero_share=(pl.col("units") == 0).mean(),
                    negative_share=(pl.col("units") < 0).mean(), negative_revenue_share=(pl.col("revenue") < 0).mean(),
                    units_q50=pl.col("units").median(), units_q99=pl.col("units").quantile(.99))
    dist.write_csv(ctx["out"] / "outcome_distribution.csv")
    ctx["pre_panel"] = panel
    return q, dist


def design_diagnostics(ctx):
    """E1/E2/E4, pooled within exact-date designs; all outputs are descriptive."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    panel = ctx["pre_panel"]
    # Match the cohort composition of controls to the treated composition.
    by_date = _summary(panel.with_columns(log_units=pl.when(pl.col("units") >= 0).then(pl.col("units").log1p())),
                       ["arm", "t", "treated", "e"], mean_log=pl.col("log_units").mean(), n=pl.len())
    weights = by_date.filter(pl.col("treated"), pl.col("e") == -1).select("arm", "t", weight=pl.col("n"))
    trend = _summary(by_date.join(weights, on=["arm", "t"]), ["arm", "treated", "e"],
                     mean_log=(pl.col("mean_log") * pl.col("weight")).sum() / pl.col("weight").sum(), n=pl.col("n").sum())
    by_date.write_csv(ctx["out"] / "pretrend_by_cohort.csv")
    trend.write_csv(ctx["out"] / "pretrend.csv")
    balance, support, pools, reuse = [], [], [], []
    eligible = ctx["eligible"].filter(pl.col("arm").is_in(MAIN_ARMS))
    for (arm, layer, t), group in eligible.group_by("arm", "layer", "start"):
        pool = ctx["control_pools"][(t, layer)]
        treated = ctx["features"][t].filter(pl.col("item").is_in(group["item"].implode()))
        both = pl.concat([treated.with_columns(treated=pl.lit(1)), pool.with_columns(treated=pl.lit(0))])
        for c in ["pre_log", "pre_trend", "normal_pre", "cost_ratio_pre", "no_history"]:
            x = treated[c].cast(pl.Float64).drop_nulls().to_numpy()
            y = pool[c].cast(pl.Float64).drop_nulls().to_numpy()
            sd = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2) if min(len(x), len(y)) > 1 else np.nan
            balance.append({"arm": arm, "layer": layer, "t": t, "feature": c,
                            "smd": float((x.mean() - y.mean()) / sd) if sd > 0 else None,
                            "treated_observed": len(x), "controls_observed": len(y)})
        common = set(treated["mddv"]) & set(pool["mddv"])
        pools.append({"arm": arm, "layer": layer, "t": t, "treated": treated.height, "controls": pool.height,
                      "common_categories": len(common), "treated_no_same_category": group.filter(pl.col("same_category_controls") == 0).height,
                      "control_to_treated": pool.height / treated.height})
        reuse.extend({"item": c, "arm": arm, "layer": layer, "t": t} for c in pool["item"].to_list())
    # Out-of-fold predictions grouped by item, so repeated items cannot leak across folds.
    for arm in MAIN_ARMS:
        frames = []
        for t in eligible.filter(pl.col("arm") == arm, pl.col("layer") == "A")["start"].unique().sort():
            selected = eligible.filter(pl.col("arm") == arm, pl.col("layer") == "A", pl.col("start") == t)
            treated = ctx["features"][t].filter(pl.col("item").is_in(selected["item"].implode()))
            frames.extend([treated.with_columns(treated=pl.lit(1), cohort=pl.lit(str(t))),
                           ctx["control_pools"][(t, "A")].with_columns(treated=pl.lit(0), cohort=pl.lit(str(t)))])
        if not frames:
            continue
        frame = pl.concat(frames)
        nums = ["pre_log", "pre_trend", "normal_pre", "no_history"]
        cats = ["mddv", "cohort"]
        # sklearn accepts numpy object matrices; numeric nulls become np.nan.
        X = frame.select(nums + cats).to_numpy()
        for j in range(len(nums)):
            X[:, j] = [np.nan if v is None else float(v) for v in X[:, j]]
        y = frame["treated"].to_numpy()
        groups = frame["item"].to_numpy()
        counts = np.bincount(y, minlength=2)
        folds = min(5, int(counts.min()), frame.filter(pl.col("treated") == 1)["item"].n_unique())
        if folds < 2:
            support.append({"arm": arm, "rows": len(y), "extreme_share": None, "status": "insufficient_grouped_folds"})
            continue
        transform = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), list(range(len(nums)))),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(range(len(nums), len(nums) + len(cats))))])
        model = make_pipeline(transform, LogisticRegression(max_iter=2000, random_state=0))
        cv = list(StratifiedGroupKFold(folds, shuffle=True, random_state=0).split(X, y, groups))
        if any(len(np.unique(y[train])) < 2 for train, _ in cv):
            support.append({"arm": arm, "rows": len(y), "extreme_share": None, "status": "single_class_training_fold"})
            continue
        score = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        pl.DataFrame({"item": groups, "treated": y, "score": score, "cohort": frame["cohort"]}).write_parquet(
            ctx["out"] / f"propensity_{arm}.parquet")
        support.append({"arm": arm, "rows": len(y), "extreme_share": float(((score < .05) | (score > .95)).mean()),
                        "treated_extreme_share": float(((score[y == 1] < .05) | (score[y == 1] > .95)).mean()),
                        "status": "grouped_oof_diagnostic"})
    tables = {"balance": pl.DataFrame(balance), "support": pl.DataFrame(support, infer_schema_length=None),
              "control_pool": pl.DataFrame(pools), "control_reuse": pl.DataFrame(reuse).group_by("item").len().rename({"len": "subexperiments"})}
    for name, table in tables.items():
        table.write_csv(ctx["out"] / f"{name}.csv")
    return {"trend": trend, **tables}


def time_and_application(ctx, item_day):
    """E3 and E6-E9 diagnostics, without fitting or selecting a lift estimate.

    Recovery/spillover curves have changing risk sets and no causal confidence
    intervals. They cannot by themselves establish recovery or no spillover.
    """
    u, revenue, promo = ctx["units"], ctx["revenue"], ctx["promo"]
    ndays = u.shape[1]
    ending, spill, application, paths = [], [], [], []
    events = ctx["eligible"].filter(pl.col("layer") == "A", pl.col("arm").is_in(MAIN_ARMS))
    for r in events.iter_rows(named=True):
        i, a = ctx["lookup"][r["item"]], (r["start"] - START).days
        # E3: end-aligned bins. Re-treatment censors a bin rather than becoming zero sales.
        stop = (r["end"] - START).days + 1
        if not r["right_censored"] and stop < ndays:
            baseline = u[i, a - 28:a].sum() / 4
            for e in range(12):
                lo, hi = stop + 7 * e, stop + 7 * (e + 1)
                if hi > ndays or promo[i, stop:hi].any():
                    break
                clean = ~promo[:, a - 28:hi].any(axis=1)
                pool = ctx["features"][r["start"]].filter(pl.Series(clean), pl.col("stable"), pl.col("pre_all4"), pl.col("pre_mean") >= 10)
                indices = [ctx["lookup"][v] for v in pool["item"]]
                controls = [u[j, lo:hi].sum() / (u[j, a - 28:a].sum() / 4) for j in indices]
                ending.append({"onset_id": r["onset_id"], "item": r["item"], "arm": r["arm"], "e": e,
                               "duration_group": "28-31" if r["duration"] <= 31 else "32-93" if r["duration"] <= 93 else "94+",
                               "ratio": float(u[i, lo:hi].sum() / baseline),
                               "control_ratio": float(np.mean(controls)) if controls else None,
                               "controls": len(controls)})
        # E7: compare clean SAME-category and OTHER-category control paths.
        # This is a descriptive contamination signal, not an identified spillover effect.
        pool = ctx["control_pools"][(r["start"], "A")]
        for same in [True, False]:
            selected = pool.filter((pl.col("mddv") == r["mddv"]) == same)
            indices = [ctx["lookup"][v] for v in selected["item"]]
            if not indices:
                continue
            for e in range(-4, 4):
                lo = a + e * 7
                ratios = [u[j, lo:lo + 7].sum() / (u[j, a - 28:a].sum() / 4) for j in indices]
                spill.append({"onset_id": r["onset_id"], "arm": r["arm"], "same_category": same, "e": e,
                              "mean_ratio": float(np.mean(ratios)), "controls": len(indices)})
        # E9: the first 28 days are single-arm by construction. Freeze the PRE price.
        price = r["normal_pre"]
        if price is not None and price > 0:
            for d in range(a, a + 28):
                if u[i, d] > 0 and revenue[i, d] > 0:
                    application.append({"onset_id": r["onset_id"], "arm": r["arm"], "date": START + timedelta(days=d),
                                        "ratio": float(revenue[i, d] / u[i, d] / price)})
    # E8: pre-period price and pre-period mean DAILY selling-store count.
    # Summing daily n_stores is not a weekly unique store count.
    for (t, layer), pool in ctx["control_pools"].items():
        if layer != "A":
            continue
        selected = events.filter(pl.col("start") == t)
        for arm in selected["arm"].unique():
            treated = selected.filter(pl.col("arm") == arm)
            treated_features = ctx["features"][t].filter(pl.col("item").is_in(treated["item"].implode()))
            for group, frame in [("treated", treated_features), ("controls", pool)]:
                daily = item_day.filter(pl.col("item").is_in(frame["item"].implode()),
                                        pl.col("date") >= t - timedelta(days=28), pl.col("date") < t)
                paths.append({"t": t, "arm": arm, "group": group, "items": frame.height,
                              "median_normal_pre": frame["normal_pre"].median(),
                              "normal_coverage": frame["normal_pre"].is_not_null().mean(),
                              "mean_daily_selling_stores": daily["n_stores"].sum() / (28 * frame.height) if frame.height else None})
    # E6: seasonality among non-promo bins; item composition can vary across bins.
    seasonal = ctx["calendar"].filter(~pl.col("promo")).join(ctx["master"].select("item", "mddv"), on="item")
    seasonal = seasonal.with_columns(item_mean=pl.col("daily_units").mean().over("item")).filter(pl.col("item_mean") > 0)
    seasonal = _summary(seasonal, ["mddv", "bin"], index=(pl.col("daily_units") / pl.col("item_mean") * 100).mean(), items=pl.len())
    tables = {"post_end_paths": pl.DataFrame(ending, infer_schema_length=None),
              "spillover_paths": pl.DataFrame(spill), "application_days": pl.DataFrame(application),
              "pre_covariate_paths": pl.DataFrame(paths), "seasonality": seasonal}
    for name, table in tables.items():
        table.write_parquet(ctx["out"] / f"{name}.parquet")
    # Gap sensitivity with observability checks; keep duration/arm/volume rules constant.
    sensitivity = []
    candidates = ctx["blocks"].filter(pl.col("start").is_between(date(2025, 2, 1), CUTOFF), pl.col("pure28"),
                                       pl.col("arm").is_in(MAIN_ARMS), pl.col("duration") >= 28)
    for w in [14, 28, 56]:
        for arm in MAIN_ARMS:
            count = 0
            for r in candidates.filter(pl.col("arm") == arm).iter_rows(named=True):
                a = (r["start"] - START).days
                f = ctx["features"][r["start"]].filter(pl.col("item") == r["item"]).row(0, named=True)
                count += bool(a >= w and a + 28 <= ndays and r["gap_before"] >= w and f["stable"] and f["pre_all4"] and f["pre_mean"] >= 10)
            sensitivity.append({"W": w, "arm": arm, "onsets": count})
    tables["gap_sensitivity"] = pl.DataFrame(sensitivity)
    tables["gap_sensitivity"].write_csv(ctx["out"] / "gap_sensitivity.csv")
    return tables
