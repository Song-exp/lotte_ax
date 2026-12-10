"""Estimates for notebook 07: effect variants on the 06 design and forecast experiments."""

from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from src.causal_experiment import HOLDOUT_STOP, OUTCOMES, START, TRAIN_STOP
from src.causal_experiment_checks import _forecast_features
from src.profit import benefit_value, incremental_profit, share_label, supplier_shares

FIRST = slice(4, 8)  # four promo weeks in layer A bins


# ---------------------------------------------------------------- effect experiments

def axis_groups(effects, attrs, column, label, *, arms=None):
    """{(arm, axis, value): event indices} from onset attributes; `arms` limits within-arm comparisons."""
    value = dict(zip(attrs["id"], attrs[column].cast(pl.String)))
    groups = {}
    for j, r in enumerate(effects.events):
        if arms is None or r["arm"] in arms:
            groups.setdefault((r["arm"], label, value[r["id"]]), []).append(j)
    return groups


def category_groups(effects, label):
    groups = {}
    for j, r in enumerate(effects.events):
        groups.setdefault((r["arm"], label, r["category"]), []).append(j)
    return groups


def _style(effects, idx):
    return "중분류" if len({effects.events[k]["category"] for k in idx}) >= 10 else "SKU"


def profit_summary(effects, attrs, groups, regular, share=None):
    """E4: Δ매출총이익 = Δ순매출 − Δ순판매수량 × 평소 원가 + 협력사 분담률 × 혜택액 (src/profit.py).

    Per event, same bootstrap as summarize. `regular` is {item: regular unit cost}; events whose item has no cost
    on record are left out, as before. The benefit value is the event's own (it is zero without the promotion).
    `share` None takes the benefit's own supplier share; a number applies to every benefit.
    """
    promo_cost = dict(zip(attrs["id"], attrs["promo_cost"]))
    basis, given = share_label(share), share
    rows = []
    for (arm, axis, context), idx in sorted(groups.items()):
        share = float(supplier_shares([arm], given)[0])
        idx = np.asarray([k for k in idx if promo_cost.get(effects.events[k]["id"]) is not None
                          and regular.get(effects.events[k]["item"])])
        if not len(idx):
            continue
        c = np.array([regular[effects.events[k]["item"]] for k in idx])
        treated = np.array([effects.events[k]["i"] for k in idx])
        n_t = len(np.unique(treated))
        n_c = len(np.unique(np.concatenate([effects.controls[k] for k in idx])))
        style = _style(effects, idx)
        point = effects.point[idx, FIRST].sum(axis=1)
        base = effects.counterfactual[idx, FIRST].sum(axis=1)
        actual = effects.actual[idx, FIRST].sum(axis=1)
        price = np.nan_to_num(np.array([effects.events[k]["price"] for k in idx], float))
        benefit = benefit_value(actual[:, 0], actual[:, 1], price)
        gain = incremental_profit(point[:, 1], point[:, 0], c, benefit, share)
        supported = n_t >= 5 and n_c >= 5
        low = high = None
        if supported:
            boot = (effects.boot_category if style == "중분류" else effects.boot_sku)[idx][:, :, FIRST].sum(axis=2)
            weights = (effects.draws_category if style == "중분류" else effects.draws_sku)[treated]
            draws = (boot[:, :, 1] - c[:, None] * boot[:, :, 0] + share * benefit[:, None] * weights).sum(axis=0) \
                / weights.sum(axis=0)
            low, high = np.quantile(draws, [.025, .975]).tolist()
        rows.append({"arm": arm, "axis": axis, "context": context, "share_basis": basis, "supplier_share": share,
                     "events": len(idx),
                     "treated_skus": n_t, "control_skus": n_c, "supported": supported,
                     "units_effect": float(point[:, 0].mean()), "revenue_effect": float(point[:, 1].mean()),
                     "median_cost": float(np.median(c)),
                     "median_promo_cost": float(np.median([promo_cost[effects.events[k]["id"]] for k in idx])),
                     "benefit_value": float(benefit.mean()),
                     "gross_profit_effect": float(gain.mean()) if supported else None, "low": low, "high": high,
                     "baseline_gross_profit": float((base[:, 1] - c * base[:, 0]).mean())})
    return pl.DataFrame(rows)


def paid_units_summary(effects, free, groups):
    """Units effect in paid units (src/unit_basis.py): the free units a pre-settled gift event records are taken
    out of its quantity. The counterfactual does not change; free units exist only while the benefit runs.
    Same bootstrap as summarize."""
    rows = []
    for (arm, axis, context), idx in sorted(groups.items()):
        idx = np.asarray(idx)
        f = np.array([free.get(effects.events[k]["id"], 0.0) for k in idx])
        treated = np.array([effects.events[k]["i"] for k in idx])
        n_t = len(np.unique(treated))
        n_c = len(np.unique(np.concatenate([effects.controls[k] for k in idx])))
        style = _style(effects, idx)
        recorded = effects.point[idx, FIRST].sum(axis=1)[:, 0]
        base = effects.counterfactual[idx, FIRST].sum(axis=1)[:, 0]
        point = recorded - f
        supported = n_t >= 5 and n_c >= 5 and base.sum() > 0
        low = high = None
        if supported:
            boot = (effects.boot_category if style == "중분류" else effects.boot_sku)[idx][:, :, FIRST].sum(axis=2)[:, :, 0]
            weights = (effects.draws_category if style == "중분류" else effects.draws_sku)[treated]
            draws = (boot - f[:, None] * weights).sum(axis=0) / weights.sum(axis=0)
            low, high = np.quantile(draws, [.025, .975]).tolist()
        scale = 100 / base.mean() if supported else None
        rows.append({"arm": arm, "axis": axis, "context": context, "events": len(idx), "treated_skus": n_t,
                     "control_skus": n_c, "supported": supported, "free_units": float(f.mean()),
                     "baseline": float(base.mean()),
                     "recorded_lift_pct": float(100 * recorded.sum() / base.sum()) if base.sum() > 0 else None,
                     "effect": float(point.mean()) if supported else None, "low": low, "high": high,
                     "lift_pct": float(point.mean() * scale) if supported else None,
                     "lift_low_pct": float(low * scale) if supported else None,
                     "lift_high_pct": float(high * scale) if supported else None})
    return pl.DataFrame(rows)


def influence_summary(effects, threshold=.2):
    """How much one item moves a benefit's first-28-day units lift (recorded quantity, Σ actual ÷ Σ counterfactual − 1).

    sensitive: leaving one item out changes the lift by more than `threshold` of its size. top5_share_pct: the five
    items with the largest increment as a share of the benefit's increment (docs/실험결과_기록.md 14.1)."""
    by_arm = {}
    for k, r in enumerate(effects.events):
        by_arm.setdefault(r["arm"], []).append(k)
    rows = []
    for arm, idx in sorted(by_arm.items()):
        idx = np.asarray(idx)
        _, g = np.unique([effects.events[k]["i"] for k in idx], return_inverse=True)
        actual = np.bincount(g, effects.actual[idx, FIRST].sum(axis=1)[:, 0])
        cf = np.bincount(g, effects.counterfactual[idx, FIRST].sum(axis=1)[:, 0])
        if len(actual) < 2 or cf.sum() <= 0:
            continue
        lift = actual.sum() / cf.sum() - 1
        loo = (actual.sum() - actual) / (cf.sum() - cf) - 1
        change = float(np.abs(loo - lift).max() / abs(lift)) if lift else float("inf")
        increment = actual - cf
        rows.append({"arm": arm, "events": len(idx), "items": len(actual), "lift_pct": float(100 * lift),
                     "loo_min_pct": float(100 * loo.min()), "loo_max_pct": float(100 * loo.max()),
                     "max_relative_change_pct": 100 * change,
                     "top5_share_pct": float(100 * np.sort(increment)[::-1][:5].sum() / increment.sum()),
                     "sensitive": change > threshold})
    return pl.DataFrame(rows)


def ratio_summary(num, den, groups):
    """E10b: other-item revenue per receipt, actual vs counterfactual (point estimate only)."""
    rows = []
    for (arm, axis, context), idx in sorted(groups.items()):
        idx = np.asarray(idx)
        a_n, b_n = num.actual[idx, FIRST, 0].sum(), num.counterfactual[idx, FIRST, 0].sum()
        a_d, b_d = den.actual[idx, FIRST, 0].sum(), den.counterfactual[idx, FIRST, 0].sum()
        if min(a_d, b_d, b_n) <= 0:
            continue
        rows.append({"arm": arm, "axis": axis, "context": context, "events": len(idx),
                     "actual_per_receipt": a_n / a_d, "baseline_per_receipt": b_n / b_d,
                     "change_pct": 100 * ((a_n / a_d) / (b_n / b_d) - 1)})
    return pl.DataFrame(rows)


def online_share(matches, online, total):
    """E6 (descriptive): pooled online share of units, treated vs weighted controls, pre vs first 28 days."""
    rows = []
    for arm in sorted({r["arm"] for r in matches}):
        events = [r for r in matches if r["arm"] == arm]
        s = np.zeros((2, 2, 2))  # treated/control × pre/during × online/total
        for r in events:
            d, i, c, w = r["day"], r["i"], r["controls"], r["weights"]
            for t, (a, b) in enumerate([(d - 28, d), (d, d + 28)]):
                s[0, t] += [np.nansum(online.values[i, a:b, 0]), np.nansum(total.values[i, a:b, 0])]
                s[1, t] += [w @ np.nansum(online.values[c, a:b, 0], axis=1),
                            w @ np.nansum(total.values[c, a:b, 0], axis=1)]
        share = 100 * s[..., 0] / np.maximum(s[..., 1], 1)
        rows.append({"arm": arm, "events": len(events), "treated_online_units": float(s[0, :, 0].sum()),
                     "treated_pre_pct": share[0, 0], "treated_during_pct": share[0, 1],
                     "control_pre_pct": share[1, 0], "control_during_pct": share[1, 1],
                     "did_pp": (share[0, 1] - share[0, 0]) - (share[1, 1] - share[1, 0])})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- forecast experiments

def _gbm():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=140, max_leaf_nodes=23,
                                         l2_regularization=4, random_state=17)


def wape(pred, actual):
    return float(100 * np.abs(pred - actual).sum() / np.abs(actual).sum())


def horizon_frames(design, day, h, category_id):
    """P2: features frozen h days before `day`; target = 28 days from `day`; no promo across the span."""
    x, naive = _forecast_features(design, day - h, category_id)
    v = design.panel.values
    known = np.isfinite(v[:, day - h - 28:day + 28]).all(axis=(1, 2))
    clean = ~design.programs.any_promo[:, day - h - 28:day + 28].any(axis=1)
    return known & clean & (naive[:, 0] > 0), x, naive, v[:, day:day + 28].sum(axis=1)


def horizon_experiment(design, horizons=(0, 7, 14, 21)):
    _, category_id = np.unique(design.category, return_inverse=True)
    rows, models = [], {}
    for h in horizons:
        tx, ty = [], []
        for day in range(28 + h, TRAIN_STOP - 27, 7):
            ok, x, _, y = horizon_frames(design, day, h, category_id)
            tx.append(x[ok])
            ty.append(y[ok])
        tx, ty = np.vstack(tx), np.vstack(ty)
        with threadpool_limits(limits=4):
            models[h] = [_gbm().fit(tx, ty[:, k]) for k in range(len(OUTCOMES))]
        ex, en, ey = [], [], []
        for day in range(TRAIN_STOP, HOLDOUT_STOP, 7):
            ok, x, naive, y = horizon_frames(design, day, h, category_id)
            ex.append(x[ok])
            en.append(naive[ok])
            ey.append(y[ok])
        ex, en, ey = np.vstack(ex), np.vstack(en), np.vstack(ey)
        with threadpool_limits(limits=4):
            pred = np.column_stack([m.predict(ex) for m in models[h]])
        for k, outcome in enumerate(OUTCOMES):
            for model, p in [("직전 28일", en[:, k]), ("무행사 예측모형", pred[:, k])]:
                rows.append({"experiment": "P2", "model": model, "horizon": h, "outcome": outcome,
                             "windows": len(ey), "train_windows": len(ty), "wape_pct": wape(p, ey[:, k]),
                             "mean_error": float((p - ey[:, k]).mean())})
    return pl.DataFrame(rows), models


def event_forecasts(design, models, train_table, events):
    """Pre-onset forecast for promo events: no-promo model × (1 + training type-average lift)."""
    _, category_id = np.unique(design.category, return_inverse=True)
    lift = {(r["arm"], r["outcome"]): r["lift_pct"] / 100 for r in train_table.filter(
        pl.col("axis") == "전체", pl.col("period") == "first_28", pl.col("lift_pct").is_not_null()
    ).iter_rows(named=True)}
    feats = {d: _forecast_features(design, d, category_id)[0] for d in {r["day"] for r in events}}
    x = np.vstack([feats[r["day"]][r["i"]] for r in events])
    with threadpool_limits(limits=4):
        base = np.column_stack([m.predict(x) for m in models])
    uplift = np.array([[lift.get((r["arm"], o), 0.0) for o in OUTCOMES] for r in events])
    actual = np.array([design.panel.values[r["i"], r["day"]:r["day"] + 28].sum(axis=0) for r in events])
    return base, base * (1 + uplift), actual


def interval_experiment(train_pred, train_actual, test_pred, test_actual):
    """P3: empirical log-ratio residual quantiles of training events, applied to holdout events (units)."""
    ok = (train_pred > 0) & (train_actual > 0)
    resid = np.log(train_actual[ok] / train_pred[ok])
    q = {p: float(np.quantile(resid, p / 100)) for p in (10, 50, 80, 90)}
    inside = (test_actual >= test_pred * np.exp(q[10])) & (test_actual <= test_pred * np.exp(q[90]))
    rows = [{"experiment": "P3", "metric": "P10–P90 포함률(%)", "value": float(100 * inside.mean())}]
    for p in (50, 80, 90):
        stock = test_pred * np.exp(q[p])
        rows += [{"experiment": "P3", "metric": f"P{p} 준비 시 과잉(실제 대비 %)",
                  "value": float(100 * np.maximum(stock - test_actual, 0).sum() / test_actual.sum())},
                 {"experiment": "P3", "metric": f"P{p} 준비 시 부족(실제 대비 %)",
                  "value": float(100 * np.maximum(test_actual - stock, 0).sum() / test_actual.sum())},
                 {"experiment": "P3", "metric": f"P{p} 준비 시 부족 발생 행사(%)",
                  "value": float(100 * np.mean(test_actual > stock))}]
    return pl.DataFrame(rows), q


def pace_experiment(design, train_events, test_events, test_pre_forecast, days=(1, 3, 7)):
    """P4: 28-day units from the first k days, using the training median share cum_k/cum_28 by arm."""
    def cum(r, k):
        return float(np.nansum(design.panel.values[r["i"], r["day"]:r["day"] + k, 0]))
    actual = np.array([cum(r, 28) for r in test_events])
    rows = [{"experiment": "P4", "model": "개시 전 예측", "day": 0, "events": len(test_events),
             "wape_pct": wape(test_pre_forecast, actual)}]
    for k in days:
        share = {}
        for r in train_events:
            total = cum(r, 28)
            if total > 0:
                share.setdefault(r["arm"], []).append(cum(r, k) / total)
        pooled = float(np.median(np.concatenate(list(share.values()))))
        ratio = {a: float(np.median(v)) if len(v) >= 20 else pooled for a, v in share.items()}
        pred = np.array([cum(r, k) / ratio.get(r["arm"], pooled) for r in test_events])
        rows.append({"experiment": "P4", "model": f"개시 후 {k}일 속도", "day": k, "events": len(test_events),
                     "wape_pct": wape(pred, actual)})
    return pl.DataFrame(rows)


def error_decomposition(base_pred, full_pred, actual, counterfactual):
    """R1: error = (baseline forecast − DiD counterfactual) + (forecast lift − realized DiD effect)."""
    rows = []
    for k, outcome in enumerate(OUTCOMES):
        base_err = base_pred[:, k] - counterfactual[:, k]
        effect_err = (full_pred[:, k] - base_pred[:, k]) - (actual[:, k] - counterfactual[:, k])
        total = np.abs(actual[:, k]).sum()
        rows.append({"experiment": "R1", "outcome": outcome, "events": len(actual),
                     "total_wape_pct": float(100 * np.abs(base_err + effect_err).sum() / total),
                     "baseline_part_pct": float(100 * np.abs(base_err).sum() / total),
                     "effect_part_pct": float(100 * np.abs(effect_err).sum() / total),
                     "baseline_bias": float(base_err.mean()), "effect_bias": float(effect_err.mean()),
                     "baseline_larger_share_pct": float(100 * np.mean(np.abs(base_err) > np.abs(effect_err)))})
    return pl.DataFrame(rows)


def item_first_last(root):
    """First and last POS date of every valid SKU (any row), cached; built from the 06 daily panel cache."""
    root = Path(root)
    path = root / "data/processed/pos_item_firstlast.parquet"
    if not path.exists():
        (pl.scan_parquet(sorted((root / "data/processed/causal_experiment").glob("pos_q*.parquet"))).filter("valid_item")
         .with_columns(d=pl.col("day").cast(pl.String).str.to_date("%Y%m%d"))
         .group_by("item").agg(f=pl.col("d").min(), l=pl.col("d").max()).sort("item")
         .collect().write_parquet(path))
    return pl.read_parquet(path)


def new_item_experiment(design, root, codes):
    """P1: first-28-day units of A7-registered new items launched Feb–Oct; train Feb–Aug, test Sep–Oct."""
    num = lambda c: pl.col(c).str.replace_all(",", "").cast(pl.Float64, strict=False)  # noqa: E731
    a7 = (pl.read_csv(root / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0)
          .with_columns(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6)).sort("ST_YMD").unique("item", keep="first")
          .select("item", price=num("ST_SLEM_AMT"), margin=num("PRF_RT"), goal=num("GOAL_INTRO_RT"),
                  expiry=num("ITEM_EXPD_TTM_VAL"),
                  launch_promo=pl.col("MNM_EVN_STA_YMD").str.replace_all("-", "").str.to_date("%Y%m%d", strict=False)))
    index = {c: i for i, c in enumerate(codes)}
    v, cov = design.panel.values[:, :, 0], design.panel.coverage
    frame = (item_first_last(root)
             .filter(pl.col("f").is_between(pl.date(2025, 2, 1), pl.date(2025, 10, 31)), pl.col("item").is_in(list(index)))
             .join(a7, on="item", how="inner")
             .with_columns(d=(pl.col("f") - pl.lit(START)).dt.total_days()))
    i = [index[c] for c in frame["item"]]
    d = frame["d"].to_list()
    frame = frame.with_columns(
        category=pl.Series([design.category[k] for k in i]), large=pl.Series([design.large_category[k] for k in i]),
        first28=pl.Series([float(np.nansum(v[k, a:a + 28])) for k, a in zip(i, d)]),
        max_stores=pl.Series([float(cov[k, a:a + 28].max()) for k, a in zip(i, d)]),
        promo_at_launch=((pl.col("launch_promo") - pl.col("f")).dt.total_days().abs() <= 7).fill_null(False),
        test=pl.col("f") >= pl.date(2025, 9, 1))
    train, test = frame.filter(~pl.col("test")), frame.filter(pl.col("test"))
    overall = float(train["first28"].median())
    by_cat = dict(train.group_by("category").agg(pl.col("first28").median()).iter_rows())
    cuts = np.nanquantile(train["price"].to_numpy(), [1 / 3, 2 / 3])

    def band(f):
        p = f["price"].to_numpy()
        return np.where(np.isfinite(p), np.searchsorted(cuts, np.nan_to_num(p)), -1)
    train, test = train.with_columns(pb=band(train)), test.with_columns(pb=band(test))
    by_cp = {(c, b): m for c, b, m in train.group_by("category", "pb").agg(pl.col("first28").median()).iter_rows()}
    labels = {c: n for n, c in enumerate(sorted(set(frame["category"]) | set(frame["large"])))}

    def x(f):
        return np.column_stack([np.log1p(f["price"].to_numpy()), f["margin"].to_numpy(), f["goal"].to_numpy(),
                                np.log1p(f["expiry"].to_numpy()), [labels[c] for c in f["category"]],
                                [labels[c] for c in f["large"]], f["f"].dt.month().to_numpy(),
                                f["promo_at_launch"].to_numpy()])
    with threadpool_limits(limits=4):
        model = _gbm().fit(x(train), np.log1p(np.maximum(train["first28"].to_numpy(), 0)))
        gbm = np.expm1(model.predict(x(test)))
    y = test["first28"].to_numpy()
    preds = {"전체 중앙값": np.full(len(y), overall),
             "중분류 중앙값": np.array([by_cat.get(c, overall) for c in test["category"]]),
             "중분류×가격대 중앙값": np.array([by_cp.get((c, b), by_cat.get(c, overall))
                                        for c, b in zip(test["category"], test["pb"])]),
             "A7 피처 모형": gbm}
    result = pl.DataFrame([{"experiment": "P1", "model": m, "train_items": train.height, "test_items": test.height,
                            "wape_pct": wape(p, y), "median_abs_error": float(np.median(np.abs(p - y)))}
                           for m, p in preds.items()])
    launch = frame.group_by("promo_at_launch").agg(items=pl.len(), median_first28=pl.col("first28").median(),
                                                   median_stores=pl.col("max_stores").median()).sort("promo_at_launch")
    goal = frame.select(goal_vs_stores_spearman=pl.corr("goal", "max_stores", method="spearman"), items=pl.len())
    return result, launch, goal, frame
