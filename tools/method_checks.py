"""Method checks from docs/실험결과_기록.md §11 on the full-data 06 design (same events as 07/08).

B6 cross estimators vs the 06 weighted stacked DiD (first 28 days, units):
   (a) dCDH clean switch-on (4 no-promo weeks before, ≥10/week), all 06 benefit types, SKU × week
   (b) regression-adjusted DiD with ALL clean controls (Callaway–Sant'Anna outcome-regression form)
   (c) item × month partially linear DML (plan D20), log monthly units, cross-fitted by item
B7 parallel-trend sensitivity (Rambachan–Roth relative magnitudes, linear-trend extrapolation)
B8 interval width under event, SKU (06), onset-week and middle-category × week clustering

Run: .venv/Scripts/python.exe tools/method_checks.py   (writes data/processed/method_checks/*.parquet)
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import MAIN_ARMS, START, estimate  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import ARM_NAMES, PROXY_ARMS, build_design  # noqa: E402

OUT = ROOT / "data/processed/method_checks"
RNG = np.random.default_rng(5)
ARMS = [a for a in MAIN_ARMS]


def arm_index(full):
    return np.array([r["arm"] for r in full.events])


def sku_boot_means(full, k, o):
    """SKU-cluster bootstrap draws of the mean 28-day effect, normalised by the drawn weights as in `summarize`.
    (A plain mean of the weighted draws adds the variance of the weights times the effect level.)"""
    items = np.array([r["i"] for r in full.events])[k]
    return full.boot_sku[k][:, :, 4:8, o].sum(axis=2).sum(axis=0) / full.draws_sku[items].sum(axis=0)


# ---------------------------------------------------------------- B7

def b7(full):
    arm = arm_index(full)
    rows = []
    for a in ARMS + ["gift_combo", "gift_nm"]:
        k = arm == a
        if k.sum() < 20:
            continue
        for o, name in enumerate(("units", "revenue")):
            pre = full.point[k, 0:4, o].mean(axis=0)                 # weeks −4..−1, week −1 = 0 by construction
            theta = full.point[k, 4:8, o].sum(axis=1).mean()
            se = sku_boot_means(full, k, o).std()
            step = np.abs(np.diff(pre)).max()
            slope = np.polyfit(np.arange(-4, 0), pre, 1)[0]
            cf = full.counterfactual[k, 4:8, o].sum(axis=1).mean()
            breakdown = max(abs(theta) - 1.96 * se, 0) / (10 * step) if step > 0 else np.inf
            rows.append({"arm": ARM_NAMES[a], "outcome": name, "events": int(k.sum()),
                         "effect": theta, "se": se, "lift_pct": 100 * theta / cf,
                         "pre_weeks": [round(float(v), 1) for v in pre], "max_pre_step": step,
                         "breakdown_Mbar": breakdown,
                         "robust_low_M1": theta - 10 * step - 1.96 * se, "robust_high_M1": theta + 10 * step + 1.96 * se,
                         "linear_trend_adjusted": theta - 10 * slope,
                         "linear_adjusted_lift_pct": 100 * (theta - 10 * slope) / cf})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- B8

def b8(full, design):
    arm = arm_index(full)
    week = np.array([r["day"] // 7 for r in full.events])
    cat = np.array([design.category[r["i"]] for r in full.events])
    cat_week = np.unique(np.char.add(cat.astype("U"), week.astype("U")), return_inverse=True)[1]
    rows = []
    for a in ARMS + ["gift_combo", "gift_nm"]:
        k = np.flatnonzero(arm == a)
        if len(k) < 20:
            continue
        x = full.point[k, 4:8, 0].sum(axis=1)
        theta = x.mean()
        out = {"arm": ARM_NAMES[a], "events": len(k), "effect_units": theta,
               "onset_weeks": int(len(set(week[k]))), "category_weeks": int(len(set(cat_week[k])))}
        ev = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        sku = sku_boot_means(full, k, 0)
        widths = {"행사": np.percentile(ev, 97.5) - np.percentile(ev, 2.5),
                  "SKU(06)": np.percentile(sku, 97.5) - np.percentile(sku, 2.5)}
        for label, g in (("개시 주", week[k]), ("중분류×주", cat_week[k])):
            _, gi = np.unique(g, return_inverse=True)
            w = RNG.exponential(size=(2000, gi.max() + 1))[:, gi]
            d = (w @ x) / w.sum(axis=1)
            widths[label] = np.percentile(d, 97.5) - np.percentile(d, 2.5)
        for label, wdt in widths.items():
            out[f"width_{label}"] = wdt
            out[f"ratio_{label}"] = wdt / widths["행사"]
        rows.append(out)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- B6

def b6_dcdh(design, full):
    t, arm_of = design.programs.terms, design.programs.terms_arm
    weeks = 52
    wk = lambda v: v[:, :weeks * 7].reshape(len(v), weeks, 7).sum(axis=2)  # noqa: E731
    y = wk(design.panel.values[:, :, 0])
    lv, large = np.unique(design.large_category, return_inverse=True)
    any_days = wk(design.programs.any_promo.astype(int))
    rows = []
    for a in ARMS:
        this = (t > 0) & (arm_of[np.maximum(t, 0)] == a)
        on = wk(this.astype(int))
        d = np.where((on >= 4) & (any_days == on), 1.0, np.where(any_days == 0, 0.0, np.nan))
        for name, tf in (("units", lambda v: v), ("log_units", lambda v: np.log1p(np.maximum(v, 0)))):
            yy = tf(y)

            def joiners(wt):
                num = den = 0.0
                for s in range(4, weeks):
                    prev_off = np.all(d[:, s - 4:s] == 0, axis=1)
                    base = np.mean(y[:, s - 4:s], axis=1)
                    elig = (prev_off & np.isfinite(yy[:, s]) & np.isfinite(yy[:, s - 1]) & np.isfinite(base) & (base >= 10)
                            & (design.large_category != ""))
                    dy = yy[:, s] - yy[:, s - 1]
                    for code in range(len(lv)):
                        cell = elig & (large == code)
                        sw, st = cell & (d[:, s] == 1), cell & (d[:, s] == 0)
                        ws, wt_ = wt[sw].sum(), wt[st].sum()
                        if ws and wt_:
                            num += ws * ((wt[sw] @ dy[sw]) / ws - (wt[st] @ dy[st]) / wt_)
                            den += ws
                return (num / den, den) if den else (np.nan, 0)

            point, n = joiners(np.ones(len(y)))
            draws = [joiners(RNG.multinomial(len(y), np.full(len(y), 1 / len(y))).astype(float))[0] for _ in range(100)]
            rows.append({"arm": ARM_NAMES[a], "estimator": "dCDH 켜짐(첫 주)", "outcome": name, "n": n, "effect": point,
                         "low": np.nanpercentile(draws, 2.5), "high": np.nanpercentile(draws, 97.5)})
        k = arm_index(full) == a
        lift = full.actual[k, 4, 0].sum() / full.counterfactual[k, 4, 0].sum() - 1
        rows += [{"arm": ARM_NAMES[a], "estimator": "06 첫 주", "outcome": "units", "n": float(k.sum()),
                  "effect": float(full.point[k, 4, 0].mean())},
                 {"arm": ARM_NAMES[a], "estimator": "06 첫 주", "outcome": "log_units", "n": float(k.sum()),
                  "effect": float(np.log1p(lift))}]
    return pl.DataFrame(rows, infer_schema_length=None)


def b6_regression_did(design, full):
    """Per event: ΔY = post28 − pre28 for every clean control of the same large category; OLS on pre covariates."""
    units = design.panel.values[:, :, 0]
    cum = np.pad(np.nan_to_num(units).cumsum(axis=1), ((0, 0), (1, 0)))
    miss = np.pad((~np.isfinite(units)).cumsum(axis=1), ((0, 0), (1, 0)))
    promo = np.pad(design.programs.any_promo.cumsum(axis=1), ((0, 0), (1, 0)))
    rows = []
    for r, pt in zip(full.events, full.point):
        if r["arm"] not in ARMS:
            continue
        d, i = r["day"], r["i"]
        if d < 28 or d + 28 > units.shape[1]:
            continue
        pre = cum[:, d] - cum[:, d - 28]
        post = cum[:, d + 28] - cum[:, d]
        early, late = cum[:, d - 14] - cum[:, d - 28], cum[:, d] - cum[:, d - 14]
        clean = ((promo[:, d + 28] - promo[:, d - 28]) == 0) & ((miss[:, d + 28] - miss[:, d - 28]) == 0) & (pre >= 40) \
            & (design.large_category == design.large_category[i]) & (design.category != design.category[i])
        clean[i] = False
        if clean.sum() < 30:
            continue
        x = np.column_stack([np.ones(len(pre)), np.log1p(pre), (late - early) / np.maximum(pre, 1), pre])
        b, *_ = np.linalg.lstsq(x[clean], (post - pre)[clean], rcond=None)
        att = (post[i] - pre[i]) - x[i] @ b
        rows.append({"arm": r["arm"], "att": float(att), "did06": float(pt[4:8, 0].sum()), "controls": int(clean.sum())})
    f = pl.DataFrame(rows)
    out = []
    for (a,), g in f.group_by("arm"):
        v, w = g["att"].to_numpy(), g["did06"].to_numpy()
        dv = [v[RNG.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        out.append({"arm": ARM_NAMES[a], "events": g.height, "median_controls": int(g["controls"].median()),
                    "regression_did": v.mean(), "low": np.percentile(dv, 2.5), "high": np.percentile(dv, 97.5),
                    "did06_same_events": w.mean(), "corr_event_level": float(np.corrcoef(v, w)[0, 1])})
    return pl.DataFrame(out).sort("arm")


def b6_dml(design, full):
    """Item × month: Y = log1p(month units); D = onset of a 06 event of arm k in that month; controls = no-promo months."""
    units, promo = design.panel.values[:, :, 0], design.programs.any_promo
    bounds = [(START.replace(month=m) - START).days for m in range(1, 13)] + [365]
    month_units = np.maximum(np.column_stack([np.nansum(units[:, a:b], axis=1) for a, b in zip(bounds[:-1], bounds[1:])]), 0)
    month_promo = np.column_stack([promo[:, a:b].any(axis=1) for a, b in zip(bounds[:-1], bounds[1:])])
    month_obs = np.column_stack([np.isfinite(units[:, a:b]).all(axis=1) for a, b in zip(bounds[:-1], bounds[1:])])
    treat = {}
    for r in full.events:
        if r["arm"] in ARMS:
            m = int(np.searchsorted(bounds, r["day"], side="right") - 1)
            treat[(r["i"], m)] = r["arm"]
    rows = []
    lv = {c: k for k, c in enumerate(sorted(set(design.large_category)))}
    for i in range(units.shape[0]):
        for m in range(2, 12):
            arm = treat.get((i, m))
            if not month_obs[i, m - 2:m + 1].all() or month_units[i, m - 1] < 40:
                continue
            if arm is None and month_promo[i, m]:
                continue                                 # promoted month that is not a clean 06 onset
            rows.append({"i": i, "m": m, "arm": arm or "none", "y": np.log1p(month_units[i, m]),
                         "lag1": np.log1p(month_units[i, m - 1]), "lag2": np.log1p(month_units[i, m - 2]),
                         "prev_promo": float(month_promo[i, m - 1]), "large": lv[design.large_category[i]]})
    f = pl.DataFrame(rows)
    x = np.column_stack([f["lag1"], f["lag2"], f["prev_promo"], f["m"], f["large"]]).astype(float)
    y = f["y"].to_numpy()
    dmat = np.column_stack([(f["arm"] == a).to_numpy().astype(float) for a in ARMS])
    yres, dres = np.zeros_like(y), np.zeros_like(dmat)
    for tr, te in GroupKFold(5).split(x, y, f["i"].to_numpy()):
        def gbm():
            return HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=31,
                                                 categorical_features=[4], random_state=1)
        yres[te] = y[te] - gbm().fit(x[tr], y[tr]).predict(x[te])
        for k in range(len(ARMS)):
            dres[te, k] = dmat[te, k] - gbm().fit(x[tr], dmat[tr, k]).predict(x[te])
    theta, *_ = np.linalg.lstsq(dres, yres, rcond=None)
    e = yres - dres @ theta
    _, g = np.unique(f["i"].to_numpy(), return_inverse=True)
    scores = np.zeros((g.max() + 1, len(ARMS)))
    np.add.at(scores, g, dres * e[:, None])
    bread = np.linalg.inv(dres.T @ dres)
    se = np.sqrt(np.diag(bread @ scores.T @ scores @ bread))
    lifts = {a: np.log1p(full.actual[arm_index(full) == a, 4:8, 0].sum() / full.counterfactual[arm_index(full) == a, 4:8, 0].sum() - 1)
             for a in ARMS}

    def event_log_mean(a):
        # Same scale as the DML coefficient: the mean over events of a log ratio, not the log of a ratio of sums.
        k = arm_index(full) == a
        actual = np.maximum(full.actual[k, 4:8, 0].sum(axis=1), 0)
        base = np.maximum(full.counterfactual[k, 4:8, 0].sum(axis=1), 0)
        return float(np.mean(np.log((actual + 1) / (base + 1))))

    return pl.DataFrame([{"arm": ARM_NAMES[a], "treated_item_months": int(dmat[:, k].sum()), "rows": len(y),
                          "dml_log": float(theta[k]), "low": float(theta[k] - 1.96 * se[k]), "high": float(theta[k] + 1.96 * se[k]),
                          "dml_pct": float(100 * np.expm1(theta[k])), "did06_log_first28": float(lifts[a]),
                          "did06_pct": float(100 * np.expm1(lifts[a])),
                          "did06_event_log_mean": event_log_mean(a),
                          "did06_event_log_mean_pct": float(100 * np.expm1(event_log_mean(a)))} for k, a in enumerate(ARMS)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    full = estimate(design.panel, matches, design.category, n_boot=199)
    results = {"b7_pretrend_sensitivity": b7(full), "b8_cluster_width": b8(full, design),
               "b6_regression_did": b6_regression_did(design, full), "b6_dml": b6_dml(design, full),
               "b6_dcdh": b6_dcdh(design, full)}
    with pl.Config(tbl_rows=60, tbl_cols=18, tbl_width_chars=240, float_precision=3, fmt_str_lengths=40):
        for name, frame in results.items():
            frame.write_parquet(OUT / f"{name}.parquet")
            print(f"\n== {name}\n{frame}", flush=True)


if __name__ == "__main__":
    main()
