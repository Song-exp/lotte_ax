"""Method upgrades in the agreed order (docs/실험결과_기록.md §13).

1  heterogeneity: BLP / GATES calibration of the stage-2 predictions; empirical-Bayes hierarchy
   (benefit → large → middle category) as a replacement, on the 08 rolling folds and for P(best)
3  inference: two-way (SKU × onset week) multiplier bootstrap for 06 effects and the A4 policy gaps;
   Benjamini–Hochberg FDR over the 07 exploratory axes
2  overlap: overlap-weighted (ATO) benefit contrasts; a 9-cell policy table learnt on 6–8월, evaluated 9–11월
4  synthetic DiD weights for each event vs the 06 profile weights (placebo week −1 fit, effect)
5  design inputs for the main round: noise level, minimum detectable effects
+  Cinelli–Hazlett robustness value for the B6 DML estimates

Run: .venv/Scripts/python.exe tools/advanced_checks.py   (writes data/processed/advanced_checks/*.parquet)
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src.causal_experiment import estimate  # noqa: E402
from src.causal_model import DASHBOARD_ARMS, Effect, month_start  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import ARM_NAMES, PROXY_ARMS, build_design  # noqa: E402
from decision_checks import MODEL, SUPPORT_MIN, a3, goods_ratio, policy_arrays, policy_frame, scenario_price  # noqa: E402
from src.profit import benefit_value, incremental_profit, supplier_shares  # noqa: E402

DATA = ROOT / "data/processed/causal_model"
OUT = ROOT / "data/processed/advanced_checks"
RNG = np.random.default_rng(23)
ARMS = sorted(DASHBOARD_ARMS)


def label(f, o="units"):
    return np.log((f[f"actual_{o}"].clip(0).to_numpy() + 1) / (f[f"cf_{o}"].clip(0).to_numpy() + 1))


def cluster_boot(values, groups, b=2000):
    _, g = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    return np.array([values[np.concatenate([members[k] for k in RNG.integers(0, len(members), len(members))])].mean()
                     for _ in range(b)])


# ---------------------------------------------------------------- 1a BLP / GATES

def e1_gates(events):
    ev = events.with_columns(y=pl.Series(label(events)))
    s = np.zeros(ev.height)
    for tr, te in GroupKFold(5).split(np.zeros(ev.height), groups=ev["item"].to_numpy()):
        model = Effect(ev[tr])
        s[te] = np.log1p(model.predict(ev[te])[MODEL][:, 0])
    ev = ev.with_columns(s=s)
    ev = ev.with_columns(sc=pl.col("s") - pl.col("s").mean().over("arm"), yc=pl.col("y") - pl.col("y").mean().over("arm"))
    rows, gates = [], []
    for scope, f in [("전체(유형 내 편차)", ev), ("2+1만", ev.filter(pl.col("arm") == "gift_2p1"))]:
        x, y = f["sc"].to_numpy(), f["yc"].to_numpy()
        beta = float(x @ y / (x @ x))
        draws = []
        _, g = np.unique(f["item"].to_numpy(), return_inverse=True)
        members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
        for _ in range(1000):
            idx = np.concatenate([members[k] for k in RNG.integers(0, len(members), len(members))])
            draws.append(x[idx] @ y[idx] / (x[idx] @ x[idx]))
        rows.append({"scope": scope, "events": f.height, "blp_beta": beta,
                     "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5)),
                     "pred_sd": float(x.std()), "label_sd": float(y.std())})
        q = np.quantile(x, [.2, .4, .6, .8])
        grp = np.searchsorted(q, x)
        for k in range(5):
            m = grp == k
            d = cluster_boot(y[m], f["item"].to_numpy()[m], 1000)
            gates.append({"scope": scope, "quintile": k + 1, "events": int(m.sum()), "mean_pred": float(x[m].mean()),
                          "mean_label": float(y[m].mean()), "low": float(np.percentile(d, 2.5)),
                          "high": float(np.percentile(d, 97.5))})
    return pl.DataFrame(rows), pl.DataFrame(gates)


# ---------------------------------------------------------------- 1b empirical-Bayes hierarchy

class EB:
    """Normal–normal shrinkage of log effects: benefit → (benefit, large) → (benefit, large, middle)."""

    LEVELS = [["arm"], ["arm", "large"], ["arm", "large", "category"]]

    def __init__(self, train, o="units"):
        y = label(train, o)
        lo, hi = np.quantile(y, [.01, .99])
        f = train.with_columns(y=np.clip(y, lo, hi))
        self.est = []                                     # per level: {key: (mean, var)}
        top = f.group_by("arm").agg(m=pl.col("y").mean(), v=pl.col("y").var(), n=pl.len())
        self.est.append({(r["arm"],): (r["m"], (r["v"] or 0) / r["n"]) for r in top.iter_rows(named=True)})
        self.tau = []
        for depth in (1, 2):
            keys, parent = self.LEVELS[depth], self.LEVELS[depth - 1]
            g = f.group_by(keys).agg(m=pl.col("y").mean(), n=pl.len(), ss=((pl.col("y") - pl.col("y").mean()) ** 2).sum())
            within = float(g["ss"].sum() / max((g["n"] - 1).clip(0).sum(), 1))
            self.noise = within                               # event-level label variance (deepest level kept)
            dev, noise = [], []
            for r in g.iter_rows(named=True):
                pm, _ = self.est[depth - 1].get(tuple(r[k] for k in parent), (np.nan, np.nan))
                if r["n"] >= 2 and np.isfinite(pm):
                    dev.append(r["m"] - pm)
                    noise.append(within / r["n"])
            tau2 = max(float(np.var(dev) - np.mean(noise)), 1e-6) if dev else 1e-6
            self.tau.append(tau2)
            level = {}
            for r in g.iter_rows(named=True):
                pm, pv = self.est[depth - 1].get(tuple(r[k] for k in parent), (np.nan, np.nan))
                if not np.isfinite(pm):
                    continue
                b = tau2 / (tau2 + within / r["n"])
                level[tuple(r[k] for k in keys)] = (pm + b * (r["m"] - pm), b * within / r["n"] + (1 - b) ** 2 * pv)
            self.est.append(level)

    def predict(self, frame):
        mean, var = [], []
        for r in frame.select("arm", "large", "category").iter_rows(named=True):
            for depth in (2, 1, 0):
                key = tuple(r[k] for k in self.LEVELS[depth])
                if key in self.est[depth]:
                    m, v = self.est[depth][key]
                    break
            else:
                m, v = 0.0, 1.0
            mean.append(m)
            var.append(v)
        return np.array(mean), np.array(var)


def e1_eb_rolling(events):
    rp = pl.read_parquet(DATA / "rolling_preds.parquet").filter(pl.col("baseline_model") == "직전 28일")
    base = rp.filter(pl.col("effect_model") == MODEL).with_columns(baseline=pl.col("pred_units") - pl.col("pred_effect_units"))
    rows = []
    for m in range(3, 12):
        test = base.filter(pl.col("month") == m).join(events.select("id", "large", "category"), on="id")
        if not test.height:
            continue
        eb = EB(events.filter(pl.col("day") + 28 <= month_start(m)))
        mean, _ = eb.predict(test)
        rows.append(test.select("id", "arm", "month", "actual_units", "pred_units", "baseline").with_columns(
            eb_units=pl.col("baseline") * np.exp(mean), eb_units_corr=pl.col("baseline") * np.exp(mean + eb.noise / 2)))
    p = pl.concat(rows)
    out = []
    for name, col in [(MODEL, "pred_units"), ("계층적 축소(EB)", "eb_units"), ("계층적 축소(EB) + 분산 보정", "eb_units_corr")]:
        err = (p[col] - p["actual_units"]).abs()
        out.append({"model": name, "events": p.height,
                    "wape_units": float(100 * err.sum() / p["actual_units"].abs().sum())})
    by_month = p.group_by("month").agg(
        gbm=100 * (pl.col("pred_units") - pl.col("actual_units")).abs().sum() / pl.col("actual_units").sum(),
        eb=100 * (pl.col("eb_units_corr") - pl.col("actual_units")).abs().sum() / pl.col("actual_units").sum()).sort("month")
    type_ref = rp.filter(pl.col("effect_model") == "유형 평균")
    out.append({"model": "유형 평균(08)", "events": type_ref.height,
                "wape_units": float(100 * (type_ref["pred_units"] - type_ref["actual_units"]).abs().sum()
                                    / type_ref["actual_units"].sum())})
    return pl.DataFrame(out), by_month


def e1_eb_pbest(events, scen, flags):
    train = events.filter(pl.col("day") + 28 <= month_start(12))
    eb_u, eb_r = EB(train, "units"), EB(train, "revenue")
    scen = scen.filter(pl.col("unit_cost").is_not_null()).sort("i", "arm")
    n_items = scen["i"].n_unique()
    mu, vu = eb_u.predict(scen)
    mr, vr = eb_r.predict(scen)
    bu, br, c = (scen[k].to_numpy() for k in ("base_units", "base_revenue", "unit_cost"))
    price = scenario_price(scen)
    ok = scen.select("i", "arm").join(flags.select("i", "arm", "in_support"), on=["i", "arm"], how="left")["in_support"] \
        .fill_null(False).to_numpy() & (scen["support"] == "모델 예측").to_numpy()
    ok = ok.reshape(n_items, len(ARMS))
    # The units lift and the revenue lift of a benefit move together; drawing them independently overstates
    # the spread of profit (docs/실험_검토기록.md R13-1). Use the correlation of the event labels within benefit.
    centred = train.select("arm").with_columns(u=pl.Series(label(train, "units")), r=pl.Series(label(train, "revenue"))) \
        .with_columns(u=pl.col("u") - pl.col("u").mean().over("arm"), r=pl.col("r") - pl.col("r").mean().over("arm"))
    rho = float(np.corrcoef(centred["u"].to_numpy(), centred["r"].to_numpy())[0, 1])

    share = supplier_shares(scen["arm"].to_list())
    ratio = goods_ratio(scen["arm"].to_list())        # recorded quantity per paid unit (the lifts are in paid units)

    def profit(lu, lr):
        goods = bu * (1 + lu) * ratio
        return incremental_profit(br * lr, goods - bu, c, benefit_value(goods, br * (1 + lr), price), share) \
            .reshape(n_items, len(ARMS))

    draws = []
    for _ in range(1000):
        z = RNG.standard_normal(len(mu))
        zr = rho * z + np.sqrt(1 - rho ** 2) * RNG.standard_normal(len(mr))
        draws.append(profit(np.expm1(mu + np.sqrt(vu) * z), np.expm1(mr + np.sqrt(vr) * zr)))
    draws = np.where(ok[None], np.stack(draws), -np.inf)
    point = np.where(ok, profit(np.expm1(mu), np.expm1(mr)), -np.inf)
    keep = ok.sum(axis=1) >= 2
    best, second = point.argmax(axis=1), np.argsort(point, axis=1)[:, -2]
    rows = np.arange(n_items)
    p_best = (draws.argmax(axis=2) == best).mean(axis=0)
    gap = draws[:, rows, best] - draws[:, rows, second]
    low = np.percentile(np.where(np.isfinite(gap), gap, np.nan), 2.5, axis=0)
    a1 = pl.read_parquet(ROOT / "data/processed/decision_checks/a1_items.parquet").filter(pl.col("scope") == "지원 범위 안")
    items = scen.select("i").unique(maintain_order=True).with_columns(
        eb_best=pl.Series([ARMS[k] for k in best]), eb_p_best=p_best, eb_gap_low=low).filter(pl.Series(keep))
    both = items.join(a1.select("i", "best", "p_best", "gap_low"), on="i")
    return pl.DataFrame([{
        "items": items.height, "eb_stable_pct": float(100 * (items["eb_p_best"] >= .8).mean()),
        "eb_gap_excludes_zero_pct": float(100 * (items["eb_gap_low"] > 0).mean()),
        "a1_stable_pct": float(100 * (both["p_best"] >= .8).mean()),
        "a1_gap_excludes_zero_pct": float(100 * (both["gap_low"] > 0).mean()),
        "same_best_pct": float(100 * (both["eb_best"] == both["best"]).mean()),
        "tau_large": eb_u.tau[0], "tau_middle": eb_u.tau[1], "label_correlation": rho}]), items


# ---------------------------------------------------------------- 3 inference

def two_way(values, a, b, draws=2000):
    _, ga = np.unique(a, return_inverse=True)
    _, gb = np.unique(b, return_inverse=True)
    out = np.empty(draws)
    for k in range(draws):
        w = RNG.exponential(size=ga.max() + 1)[ga] * RNG.exponential(size=gb.max() + 1)[gb]
        out[k] = (w @ values) / w.sum()
    return out


def e3_inference(full, design, events, prop, frame):
    arm = np.array([r["arm"] for r in full.events])
    sku = np.array([r["i"] for r in full.events])
    week = np.array([r["day"] // 7 for r in full.events])
    rows = []
    for a in ["gift_1p1", "gift_2p1", "disc_uncond", "disc_cond", "gift_combo", "gift_nm"]:
        k = arm == a
        x = full.point[k, 4:8, 0].sum(axis=1)
        ev = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        tw = two_way(x, sku[k], week[k])
        rows.append({"target": f"06 {ARM_NAMES[a]} 첫 28일 수량", "estimate": float(x.mean()),
                     "event_low": float(np.percentile(ev, 2.5)), "event_high": float(np.percentile(ev, 97.5)),
                     "twoway_low": float(np.percentile(tw, 2.5)), "twoway_high": float(np.percentile(tw, 97.5))})
    # A4 policy gaps: per-event doubly robust contributions minus the observed outcome
    test, lift, _ = frame
    mhat, y, _, _ = policy_arrays(test, lift)
    logged = np.array([ARMS.index(v) for v in test["arm"]])
    n = len(logged)
    p_all = test.select([f"p_{x}" for x in ARMS]).to_numpy()
    p = np.clip(p_all[np.arange(n), logged], SUPPORT_MIN, 1)
    in_sup = p_all >= SUPPORT_MIN
    for name, choice in [("전부 2+1 − MD", np.full(n, ARMS.index("gift_2p1"))),
                         ("모델(범위 안) − MD", np.where(in_sup, mhat, -np.inf).argmax(axis=1))]:
        psi = mhat[np.arange(n), choice] + (choice == logged) / p * (y - mhat[np.arange(n), logged]) - y
        items = test["item"].to_numpy()
        weeks = (test["day"] // 7).to_numpy()
        ev = [psi[RNG.integers(0, n, n)].mean() for _ in range(2000)]
        tw = two_way(psi, items, weeks)
        rows.append({"target": f"A4 {name} (원)", "estimate": float(psi.mean()),
                     "event_low": float(np.percentile(ev, 2.5)), "event_high": float(np.percentile(ev, 97.5)),
                     "twoway_low": float(np.percentile(tw, 2.5)), "twoway_high": float(np.percentile(tw, 97.5))})
    return pl.DataFrame(rows).with_columns(width_ratio=(pl.col("twoway_high") - pl.col("twoway_low"))
                                           / (pl.col("event_high") - pl.col("event_low")))


def e3_fdr():
    """Does a sub-axis lift differ from the same benefit's overall lift? BH at q = 0.10 within each family."""
    e = pl.read_parquet(ROOT / "data/processed/proxy_experiments/effects.parquet").filter(pl.col("outcome") == "units")
    overall = dict(e.filter(pl.col("experiment") == "E1–E3").select("arm", "lift_pct").iter_rows())
    # E9 (receipts), E10 (basket revenue), R3 (category sales) are other outcomes, E5 is descriptive: not heterogeneity tests
    e = e.filter(pl.col("supported"), pl.col("axis") != "전체", pl.col("baseline") > 0,
                 ~pl.col("experiment").is_in(["E9", "E10", "R3", "E5"]))
    se = 100 * (e["high"] - e["low"]).to_numpy() / 3.92 / e["baseline"].to_numpy()
    z = (e["lift_pct"].to_numpy() - np.array([overall.get(a, np.nan) for a in e["arm"]])) / np.where(se > 0, se, np.nan)
    e = e.with_columns(p=2 * (1 - norm.cdf(np.abs(z)))).filter(pl.col("p").is_not_nan())
    rows = []
    for family, f in [("E8 중분류 × 시간대", e.filter(pl.col("experiment") == "E8")),
                      ("나머지 탐색 축(E3·E7·E11·E12·R2)", e.filter(pl.col("experiment") != "E8"))]:
        p = np.sort(f["p"].to_numpy())
        m = len(p)
        passed = p <= .10 * np.arange(1, m + 1) / m
        k = int(np.max(np.flatnonzero(passed)) + 1) if passed.any() else 0
        thr = p[k - 1] if k else 0.0
        hits = f.filter(pl.col("p") <= thr).sort("p") if k else f.head(0)
        rows.append({"family": family, "cells": m, "p_below_05": int((f["p"] < .05).sum()),
                     "expected_false_at_p05": round(.05 * m, 1), "bh_q10_discoveries": k,
                     "examples": "; ".join(f"{r['experiment']} {ARM_NAMES.get(r['arm'], r['arm'])} {r['context']}"
                                           for r in hits.head(6).iter_rows(named=True))})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- 2 overlap

def e2_overlap(events, prop):
    ev = events.filter(pl.col("arm").is_in(DASHBOARD_ARMS)).join(prop, on="id").with_columns(y=pl.Series(
        label(events.filter(pl.col("arm").is_in(DASHBOARD_ARMS)).join(prop, on="id"))))
    rows = []
    for a in ["gift_1p1", "disc_uncond", "disc_cond", "gift_combo", "gift_nm"]:
        f = ev.filter(pl.col("arm").is_in([a, "gift_2p1"]))
        e = (f[f"p_{a}"] / (f[f"p_{a}"] + f["p_gift_2p1"])).to_numpy()
        t = (f["arm"] == a).to_numpy()
        y = f["y"].to_numpy()

        def ato(idx):
            wt, wc = (1 - e[idx]) * t[idx], e[idx] * (~t[idx])
            return (wt @ y[idx]) / wt.sum() - (wc @ y[idx]) / wc.sum()

        _, g = np.unique(f["item"].to_numpy(), return_inverse=True)
        members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
        d = [ato(np.concatenate([members[k] for k in RNG.integers(0, len(members), len(members))])) for _ in range(1000)]
        w_t, w_c = (1 - e) * t, e * (~t)
        rows.append({"contrast": f"{ARM_NAMES[a]} − 2+1", "events_a": int(t.sum()),
                     "naive_pct": float(100 * np.expm1(y[t].mean() - y[~t].mean())),
                     "ato_pct": float(100 * np.expm1(ato(np.arange(len(y))))),
                     "low_pct": float(100 * np.expm1(np.nanpercentile(d, 2.5))), "high_pct": float(100 * np.expm1(np.nanpercentile(d, 97.5))),
                     "ess_a": float(w_t.sum() ** 2 / (w_t ** 2).sum()), "ess_2p1": float(w_c.sum() ** 2 / (w_c ** 2).sum())})
    return pl.DataFrame(rows)


def e2_policy_table(frame):
    test, lift, _ = frame
    mhat, y, _, _ = policy_arrays(test, lift)
    logged = np.array([ARMS.index(v) for v in test["arm"]])
    n = len(logged)
    p_all = test.select([f"p_{x}" for x in ARMS]).to_numpy()
    p = np.clip(p_all[np.arange(n), logged], SUPPORT_MIN, 1)
    in_sup = p_all >= SUPPORT_MIN
    gamma = mhat + (np.arange(len(ARMS))[None] == logged[:, None]) / p[:, None] * (y - mhat[np.arange(n), logged])[:, None]
    price_cut = np.quantile(test["log_price"].to_numpy(), [1 / 3, 2 / 3])
    base_cut = np.quantile(test["log_base"].to_numpy(), [1 / 3, 2 / 3])
    cell = np.searchsorted(price_cut, test["log_price"].to_numpy()) * 3 + np.searchsorted(base_cut, test["log_base"].to_numpy())
    train, hold = (test["month"] <= 8).to_numpy(), (test["month"] >= 9).to_numpy()
    rule = {}
    for c in range(9):
        m = train & (cell == c)
        if m.sum() < 20:
            continue
        # value of assigning arm k to the whole cell; events where k is out of range keep the MD choice
        vals = [np.mean(np.where(in_sup[m, k], gamma[m, k], y[m])) for k in range(len(ARMS))]
        rule[c] = int(np.argmax(vals))
    choice = np.array([rule.get(c, -1) for c in cell])
    use = (choice >= 0) & in_sup[np.arange(n), np.maximum(choice, 0)]
    table_val = np.where(use, gamma[np.arange(n), np.maximum(choice, 0)], y)
    model_choice = np.where(in_sup, mhat, -np.inf).argmax(axis=1)
    model_val = gamma[np.arange(n), model_choice]
    out = []
    for name, v in [("실제 MD 선택", y), ("모델(범위 안)", model_val), ("정책표(9칸, 6~8월 학습)", table_val)]:
        h = v[hold] - y[hold]
        d = [h[RNG.integers(0, len(h), len(h))].mean() for _ in range(2000)]
        out.append({"policy": name, "eval_events": int(hold.sum()), "value_won": float(v[hold].mean()),
                    "vs_md_won": float(h.mean()), "low": float(np.percentile(d, 2.5)), "high": float(np.percentile(d, 97.5))})
    names = ["저가", "중가", "고가"]
    bases = ["소량", "중량", "대량"]
    rules = pl.DataFrame([{"price": names[c // 3], "base_sales": bases[c % 3], "rule": ARM_NAMES[ARMS[k]],
                           "train_events": int((train & (cell == c)).sum())} for c, k in sorted(rule.items())])
    return pl.DataFrame(out), rules


# ---------------------------------------------------------------- 4 synthetic DiD weights

def sdid_weights(pre_t, pre_c, zeta):
    """Unit weights ω ≥ 0, Σω = 1 with an intercept, fitting the treated pre path; ridge ζ²·T·||ω||²."""
    k, t = pre_c.shape

    def loss(w):
        resid = pre_t - pre_c.T @ w
        resid = resid - resid.mean()                          # intercept absorbed
        return resid @ resid + zeta ** 2 * t * (w @ w)
    res = minimize(loss, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 200})
    return res.x


def e4_sdid(full, design):
    values = design.panel.values[:, :, 0]
    rows = []
    for r, pt in zip(full.events, full.point):
        d, i = r["day"], r["i"]
        c = np.asarray(r["controls"])
        w06 = np.asarray(r["weights"], float)
        weeks = lambda idx: np.nansum(values[idx, d - 28:d + 28].reshape(-1, 8, 7), axis=2)  # noqa: E731
        yt, yc = weeks(np.array([i]))[0], weeks(c)
        ok = np.isfinite(values[c, d - 28:d + 28]).all(axis=1)
        if ok.sum() < 3 or not np.isfinite(values[i, d - 28:d + 28]).all():
            continue
        yc, w06 = yc[ok], w06[ok] / w06[ok].sum()
        zeta = (np.diff(yc[:, :4], axis=1).std() + 1e-9) * (4 ** .25)
        # placebo: fit on weeks −4..−2 only, predict the change into week −1
        fit = sdid_weights(yt[:3], yc[:, :3], zeta)
        placebo = lambda w: (yt[3] - yt[:3].mean()) - w @ (yc[:, 3] - yc[:, :3].mean(axis=1))  # noqa: E731
        w_sd = sdid_weights(yt[:4], yc[:, :4], zeta)
        effect = lambda w: 4 * ((yt[4:].mean() - yt[:4].mean()) - w @ (yc[:, 4:].mean(axis=1) - yc[:, :4].mean(axis=1)))  # noqa: E731
        pre_rmse = lambda w: float(np.sqrt(np.mean(((yt[:4] - yt[:4].mean()) - (w @ yc[:, :4] - (w @ yc[:, :4]).mean())) ** 2)))  # noqa: E731
        rows.append({"arm": r["arm"], "base": float(yt[:4].mean()),
                     "placebo_06": float(placebo(w06)), "placebo_sdid": float(placebo(fit)),
                     "pre_rmse_06": pre_rmse(w06), "pre_rmse_sdid": pre_rmse(w_sd),
                     "effect_06_mean_based": float(effect(w06)), "effect_sdid": float(effect(w_sd)),
                     "effect_06": float(pt[4:8, 0].sum()), "eff_controls_sdid": float(1 / (w_sd ** 2).sum())})
    f = pl.DataFrame(rows)
    summary = f.group_by("arm").agg(
        events=pl.len(), placebo_mae_06=pl.col("placebo_06").abs().mean(), placebo_mae_sdid=pl.col("placebo_sdid").abs().mean(),
        placebo_bias_06=pl.col("placebo_06").mean(), placebo_bias_sdid=pl.col("placebo_sdid").mean(),
        pre_rmse_06=pl.col("pre_rmse_06").median(), pre_rmse_sdid=pl.col("pre_rmse_sdid").median(),
        effect_06=pl.col("effect_06").mean(), effect_06_mean_based=pl.col("effect_06_mean_based").mean(),
        effect_sdid=pl.col("effect_sdid").mean(), eff_controls_sdid=pl.col("eff_controls_sdid").median()).sort("arm")
    return summary.with_columns(arm=pl.col("arm").replace_strict(ARM_NAMES, default=pl.col("arm")))


# ---------------------------------------------------------------- 5 design inputs, + DML sensitivity

def e5_power(events):
    y = label(events)
    ev = events.with_columns(y=y).sort("item", "day")
    sd = {a: float(ev.filter(pl.col("arm") == a)["y"].std()) for a in ("gift_2p1", "gift_1p1", "disc_uncond")}
    pairs = ev.with_columns(prev=pl.col("y").shift().over("item"), prev_arm=pl.col("arm").shift().over("item")).filter(
        pl.col("prev").is_not_null(), pl.col("arm") == pl.col("prev_arm"))
    within = float((pairs["y"] - pairs["prev"]).std() / np.sqrt(2))
    rows = []
    for design, s in [("서로 다른 상품 비교(편의점 행사 간 SD)", sd["gift_2p1"]), ("같은 상품 회차 비교(같은 혜택 반복 쌍 SD)", within)]:
        for n in (10, 20, 50, 100, 200):
            mde = 2.8 * s * np.sqrt(2 / n)
            rows.append({"design": design, "sd_log": s, "broadcasts_per_arm": n, "mde_log": mde,
                         "mde_pct": float(100 * np.expm1(mde))})
    return pl.DataFrame(rows)


def dml_sensitivity():
    f = pl.read_parquet(ROOT / "data/processed/method_checks/b6_dml.parquet")
    se = (f["high"] - f["low"]).to_numpy() / 3.92
    t = f["dml_log"].to_numpy() / se
    df = f["rows"].to_numpy() - len(f)
    fq = np.abs(t) / np.sqrt(df)
    fa = np.maximum(fq - 1.96 / np.sqrt(df - 1), 0)
    rv = lambda x: 0.5 * (np.sqrt(x ** 4 + 4 * x ** 2) - x ** 2)  # noqa: E731
    return f.select("arm", "dml_pct", "did06_pct").with_columns(t=t, rv_pct=100 * rv(fq), rv_alpha05_pct=100 * rv(fa))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = pl.read_parquet(DATA / "events.parquet")
    scen = pl.read_parquet(DATA / "scenario.parquet")
    _, flags, prop = a3(events, scen)
    frame = policy_frame(events, prop)
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    full = estimate(design.panel, matches, design.category, n_boot=0)
    blp, gates = e1_gates(events)
    eb_wape, eb_month = e1_eb_rolling(events)
    eb_pbest, _ = e1_eb_pbest(events, scen, flags)
    pol, rules = e2_policy_table(frame)
    results = {"e1_blp": blp, "e1_gates": gates, "e1_eb_wape": eb_wape, "e1_eb_by_month": eb_month, "e1_eb_pbest": eb_pbest,
               "e3_twoway": e3_inference(full, design, events, prop, frame), "e3_fdr": e3_fdr(),
               "e2_overlap": e2_overlap(events, prop), "e2_policy_table": pol, "e2_policy_rules": rules,
               "e4_sdid": e4_sdid(full, design), "e5_power": e5_power(events), "e6_dml_sensitivity": dml_sensitivity()}
    with pl.Config(tbl_rows=60, tbl_cols=16, tbl_width_chars=240, float_precision=3, fmt_str_lengths=40):
        for name, frame_ in results.items():
            frame_.write_parquet(OUT / f"{name}.parquet")
            print(f"\n== {name}\n{frame_}", flush=True)


if __name__ == "__main__":
    main()
