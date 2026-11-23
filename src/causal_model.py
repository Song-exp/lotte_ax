"""Two-stage promotion model for notebook 08.

prediction (first 28 days) = no-promo baseline (stage 1) × (1 + situational benefit effect (stage 2)).
Stage-2 labels are event-level DiD results from the 06 design; every feature is known before onset.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.causal_experiment import OUTCOMES, START
from src.causal_experiment_checks import _forecast_features
from src.proxy_estimates import horizon_frames

DASHBOARD_ARMS = ["disc_uncond", "disc_cond", "gift_1p1", "gift_2p1", "gift_combo", "gift_nm"]
MIN_ARM_EVENTS = 30
SHRINK_K = 100          # ponytail: fixed pseudo-count for shrinking GBM to the arm mean; tune if rolling WAPE says so
CLIP = (.01, .99)
NUMERIC = ["depth", "log_price", "log_base", "trend", "log_stores", "month", "festival", "rivals", "order", "cost_ratio"]
CARRY = ["gap_days", "prev_1p1"]   # carryover: days since the SKU's last promotion, previous promotion was 1+1
SLOTS = ["06–10시", "11–15시", "16–21시", "22–05시"]
SLOT_FEATURES = [f"slot_{k}{s}" for k in ("u", "r") for s in range(len(SLOTS))]


def month_start(m):
    return (date(2025, m, 1) - START).days


# ---------------------------------------------------------------- event table

def carry(design, i, day):
    """Onset-time carryover features from B5 blocks that ended before `day`."""
    if not hasattr(design, "_blocks"):
        design._blocks = {}
        for e in design.programs.events:
            design._blocks.setdefault(e["i"], []).append((e["end_day"], e["arm"]))
    before = np.flatnonzero(design.programs.any_promo[i, :day])
    ended = [arm for end, arm in sorted(design._blocks.get(int(i), [])) if end < day]
    # No earlier promotion in 2025 → gap 400 days (past the panel), previous 1+1 = 0. Explicit values, not NaN:
    # early rolling folds would otherwise see an all-missing column.
    return {"gap_days": float(day - before.max() - 1) if len(before) else 400.0,
            "prev_1p1": float(ended[-1] == "gift_1p1") if ended else 0.0}


def event_table(design, effects, attrs, regular=None, free=None, missing=None):
    """One row per estimated event: onset-time features and 28-day actual / DiD counterfactual.

    `regular` ({item: regular unit cost}, src/profit.py) is the cost used for profit; `promo_cost` stays as the
    model feature and for reference. `free` ({event id: free units inside the recorded quantity},
    src/unit_basis.py) turns `actual_units` into paid units; `goods_units` keeps the recorded quantity for profit.
    Without it both are the recorded quantity. `missing` ({event id: free units the POS does not record}) fills
    `missing_units`: recorded + missing is what left the shelf."""
    a = {r["id"]: r for r in attrs.iter_rows(named=True)}
    rows = []
    for k, r in enumerate(effects.events):
        stable, all4, base, price, _, feat = design.pre(r["day"])
        i, x = r["i"], a[r["id"]]
        actual = effects.actual[k, 4:8].sum(axis=0)
        cf = effects.counterfactual[k, 4:8].sum(axis=0)
        free_units = float((free or {}).get(r["id"], 0.0))
        rows.append({
            "id": r["id"], "i": i, "item": r["item"], "arm": r["arm"], "day": r["day"],
            "category": design.category[i], "large": design.large_category[i],
            "depth": x["depth"], "log_price": feat[i, 2], "log_base": feat[i, 0], "trend": feat[i, 1],
            "log_stores": feat[i, 3], "month": (START + timedelta(days=r["day"])).month,
            "festival": float(x["festival"]), "rivals": float(x["rivals"]), "order": float(x["order"]),
            "cost_ratio": (x["promo_cost"] / x["promo_price"]) if x["promo_cost"] and x["promo_price"] else None,
            "promo_cost": x["promo_cost"], "regular_cost": (regular or {}).get(r["item"]), "base_units": base[i],
            "pre28_units": float(np.nansum(design.panel.values[i, r["day"] - 28:r["day"], 0])),
            "pre28_revenue": float(np.nansum(design.panel.values[i, r["day"] - 28:r["day"], 1])),
            "actual_units": actual[0] - free_units, "actual_revenue": actual[1], "cf_units": cf[0], "cf_revenue": cf[1],
            "goods_units": actual[0], "free_units": free_units,
            "missing_units": float((missing or {}).get(r["id"], 0.0)),
            **carry(design, i, r["day"]),
        })
    return pl.DataFrame(rows, infer_schema_length=None)


# ---------------------------------------------------------------- pre-period purchase-time features

def slot_panel(paths, items):
    """(items, DAYS, slot, [net units, purchase receipts]) from the 07 extended panel, every store."""
    data = (pl.scan_parquet(paths).filter("valid_item", pl.col("slot") < len(SLOTS))
            .group_by("item", "day", "slot").agg(pl.col("units").sum(), pl.col("receipts").sum())
            .collect(engine="streaming").join(items.select("item", "i"), on="item", validate="m:1")
            .with_columns(d=(pl.col("day").cast(pl.String).str.to_date("%Y%m%d") - pl.lit(START)).dt.total_days()))
    out = np.zeros((items.height, 365, len(SLOTS), 2))
    out[data["i"].to_numpy(), data["d"].to_numpy(), data["slot"].to_numpy()] = data.select("units", "receipts").to_numpy()
    return out


def slot_shares(slots, rows):
    """Share of the 28 days before onset that fell in each slot, for units and receipts. rows: (i, day)."""
    result = []
    for i, day in rows:
        w = np.maximum(slots[i, day - 28:day].sum(axis=0), 0)       # (slot, 2); returns can make a slot negative
        total = w.sum(axis=0)
        share = np.divide(w, total, out=np.full_like(w, np.nan), where=total > 0)
        result.append(dict(zip(SLOT_FEATURES, share.T.ravel())))
    return pl.DataFrame(result, schema={c: pl.Float64 for c in SLOT_FEATURES})


# ---------------------------------------------------------------- stage 1: baseline

def _gbm(**kw):
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=140, max_leaf_nodes=23,
                                         l2_regularization=4, random_state=17, **kw)


class Baseline:
    """Naive (pre-28 sales), 06 no-promo GBM, and their mean. Trained on windows ending before `stop`."""

    def __init__(self, design, stop):
        self.design = design
        _, self.category_id = np.unique(design.category, return_inverse=True)
        x, y = [], []
        for day in range(28, stop - 27, 7):
            ok, f, _, target = horizon_frames(design, day, 0, self.category_id)
            x.append(f[ok])
            y.append(target[ok])
        x, y = np.vstack(x), np.vstack(y)
        with threadpool_limits(limits=4):
            self.models = [_gbm().fit(x, y[:, k]) for k in range(len(OUTCOMES))]
        self.windows = len(y)

    def predict(self, rows):
        """rows: iterable of (i, day). Returns {method: array (n, 2)}."""
        rows = list(rows)
        days = {d for _, d in rows}
        feats = {d: _forecast_features(self.design, d, self.category_id) for d in days}
        x = np.vstack([feats[d][0][i] for i, d in rows])
        naive = np.vstack([feats[d][1][i] for i, d in rows])
        with threadpool_limits(limits=4):
            gbm = np.column_stack([m.predict(x) for m in self.models])
        gbm = np.maximum(gbm, 0)
        return {"직전 28일": naive, "무행사 예측모형": gbm, "평균": (naive + gbm) / 2}


# ---------------------------------------------------------------- stage 2: effect

def _ratio(frame, outcome):
    s = frame.select(pl.col(f"actual_{outcome}").sum(), pl.col(f"cf_{outcome}").sum()).row(0)
    return s[0] / s[1] - 1 if s[1] > 0 else None


class Effect:
    """Stage-2 candidates fitted on training events. `predict(frame)` returns {method: lift (n, 2)}."""

    def __init__(self, train, numeric=NUMERIC):
        self.train, self.numeric = train, numeric
        self.arm_lift = {(a, o): _ratio(g, o) for (a,), g in train.group_by("arm") for o in OUTCOMES}
        self.arm_n = dict(train.group_by("arm").len().iter_rows())
        self.cuts = np.quantile(train["log_base"].to_numpy(), [1 / 3, 2 / 3])
        t = train.with_columns(band=self._band(train))
        self.local = {}
        for keys in (["arm", "category", "band"], ["arm", "category"], ["arm", "band"]):
            for key, g in t.group_by(keys):
                if g["item"].n_unique() >= 5:
                    for o in OUTCOMES:
                        self.local[(tuple(keys), key, o)] = _ratio(g, o)
        self.codes = {name: {v: n for n, v in enumerate(sorted(set(train[name])))} for name in ("arm", "category", "large")}
        x = self._x(train)
        self.models, self.residual_models, self.bounds = [], [], []

        def gbm():
            return HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                                                 min_samples_leaf=30, l2_regularization=2,
                                                 categorical_features=[0, 1, 2], random_state=17)
        with threadpool_limits(limits=4):
            for k, o in enumerate(OUTCOMES):
                y = np.log((train[f"actual_{o}"].to_numpy().clip(0) + 1) / (train[f"cf_{o}"].to_numpy().clip(0) + 1))
                lo, hi = np.quantile(y, CLIP)
                self.bounds.append((lo, hi))
                y = np.clip(y, lo, hi)
                self.models.append(gbm().fit(x, y))
                # Arm mean fixed as the offset; the GBM only learns product/context corrections, so
                # swapping the arm keeps the observed gap between arms (S-learner shrinks it).
                self.residual_models.append(gbm().fit(x, y - self._offset(train["arm"].to_list(), k)))

    def _offset(self, arms, k):
        return np.log1p(np.maximum([self.arm_lift.get((a, OUTCOMES[k])) or 0.0 for a in arms], -.99))

    def _band(self, frame):
        return pl.Series(np.searchsorted(self.cuts, frame["log_base"].to_numpy()))

    def _x(self, frame):
        cat = [np.array([self.codes[n].get(v, np.nan) for v in frame[n]], dtype=float) for n in ("arm", "category", "large")]
        num = [frame[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in self.numeric]
        return np.column_stack([*cat, *num])

    def predict(self, frame):
        arm = frame["arm"].to_list()
        mean = np.array([[self.arm_lift.get((a, o)) or 0.0 for o in OUTCOMES] for a in arm])
        band = self._band(frame).to_list()
        local = mean.copy()
        for j, (a, c) in enumerate(zip(arm, frame["category"])):
            for keys, key in ((("arm", "category", "band"), (a, c, band[j])), (("arm", "category"), (a, c)),
                              (("arm", "band"), (a, band[j]))):
                values = [self.local.get((keys, key, o)) for o in OUTCOMES]
                if all(v is not None for v in values):
                    local[j] = values
                    break
        with threadpool_limits(limits=4):
            x = self._x(frame)
            gbm = np.column_stack([np.clip(m.predict(x), *b) for m, b in zip(self.models, self.bounds)])
            residual = np.column_stack([np.clip(self._offset(arm, k) + m.predict(x), *b)
                                        for k, (m, b) in enumerate(zip(self.residual_models, self.bounds))])
        w = np.array([self.arm_n.get(a, 0) / (self.arm_n.get(a, 0) + SHRINK_K) for a in arm])[:, None]
        shrunk = w * gbm + (1 - w) * np.log1p(np.maximum(mean, -.99))
        return {"유형 평균": mean, "상황별 계층": local, "GBM": np.expm1(gbm), "GBM 축소": np.expm1(shrunk),
                "유형 평균 + GBM 보정": np.expm1(residual)}


# ---------------------------------------------------------------- rolling validation

def rolling_validation(design, events, months=range(3, 12), feature_sets=None):
    """For each month m: train on events/windows fully observed before m-01, predict events starting in m.
    feature_sets {suffix: numeric columns} fits one stage-2 per set on the same folds (suffix joins the model name)."""
    feature_sets = feature_sets or {"": NUMERIC}
    rows, preds = [], []
    for m in months:
        start, stop = month_start(m), month_start(m + 1) if m < 12 else 365
        train = events.filter(pl.col("day") + 28 <= start)
        test = events.filter(pl.col("day") >= start, pl.col("day") < stop)
        if not test.height or train.height < 50:
            continue
        assert (train["day"] + 28 <= start).all()
        base = Baseline(design, start)
        b = base.predict(zip(test["i"], test["day"]))
        lifts = {name + suffix: v for suffix, cols in feature_sets.items()
                 for name, v in Effect(train, cols).predict(test).items()}
        actual = test.select("actual_units", "actual_revenue").to_numpy()
        effect = actual - test.select("cf_units", "cf_revenue").to_numpy()
        for bm, bv in b.items():
            for em, ev in lifts.items():
                p = bv * (1 + ev)
                preds.append(test.select("id", "arm").with_columns(
                    month=pl.lit(m), baseline_model=pl.lit(bm), effect_model=pl.lit(em),
                    pred_units=p[:, 0], pred_revenue=p[:, 1], actual_units=actual[:, 0],
                    actual_revenue=actual[:, 1], pred_effect_units=bv[:, 0] * ev[:, 0],
                    did_effect_units=effect[:, 0]))
        rows.append({"month": m, "train_events": train.height, "test_events": test.height,
                     "baseline_windows": base.windows})
    return pl.DataFrame(rows), pl.concat(preds)


def wape_table(preds, by=()):
    return (preds.group_by("baseline_model", "effect_model", *by)
            .agg(events=pl.len(),
                 wape_units=100 * (pl.col("pred_units") - pl.col("actual_units")).abs().sum() / pl.col("actual_units").abs().sum(),
                 wape_revenue=100 * (pl.col("pred_revenue") - pl.col("actual_revenue")).abs().sum()
                 / pl.col("actual_revenue").abs().sum(),
                 effect_mae=(pl.col("pred_effect_units") - pl.col("did_effect_units")).abs().mean())
            .sort("wape_units"))


def residual_quantiles(preds):
    ok = preds.filter(pl.col("pred_units") > 0, pl.col("actual_units") > 0)
    r = np.log(ok["actual_units"].to_numpy() / ok["pred_units"].to_numpy())
    return {p: float(np.quantile(r, p / 100)) for p in (10, 50, 80, 90)}


# ---------------------------------------------------------------- stock from early sales

PACE_DAYS = (1, 3, 7)


def pace_rule(design, events, preds, stock_per_paid=None, holdout=(10, 11), days=PACE_DAYS):
    """Re-set the 28-day stock of a running event from its first k days (docs/실험결과_기록.md 14.8).

    Everything is in stock units: what leaves the shelf, free units included (recorded + missing).
      pre   = rolling forecast (paid units) × stock per paid unit of the benefit
      pace  = stock out in the first k days ÷ the benefit's median share of the 28-day stock gone by day k
      blend = √(pre × pace)        (pace alone runs low: the first week of an event is weaker than the later ones)
      stock = blend × the P80 multiple of the blend's residuals
    preds: rolling predictions of the chosen model (id, arm, month, pred_units).
    Returns (rule for the dashboard, fitted on every rolling event with `stock_per_paid` when given;
             validation: fitted on the months before `holdout`, applied to `holdout`)."""
    e = (preds.select("id", "arm", "month", "pred_units")
         .join(events.select("id", "i", "day", "actual_units", "goods_units", "missing_units"), on="id")
         .filter(pl.col("goods_units") > 0, pl.col("actual_units") > 0, pl.col("pred_units") > 0))
    arm, month = e["arm"].to_numpy(), e["month"].to_numpy()
    paid, pred = e["actual_units"].to_numpy(), e["pred_units"].to_numpy()
    recorded = e["goods_units"].to_numpy()
    stock = recorded + e["missing_units"].to_numpy()
    values = design.panel.values
    # stock out by day k: the recorded quantity so far × the event's own stock ÷ recorded ratio
    early = {k: np.array([np.nansum(values[i, d:d + k, 0]) for i, d in zip(e["i"], e["day"])]) * stock / recorded for k in days}

    def multiples(forecast, rows):
        ok = rows & (forecast > 0)
        r = np.log(stock[ok] / forecast[ok])
        return {str(p): float(np.exp(np.quantile(r, p / 100))) for p in (10, 50, 80, 90)}

    def fit(rows, ratio=None):
        ratio = ratio or {a: float(stock[rows & (arm == a)].sum() / paid[rows & (arm == a)].sum()) for a in np.unique(arm[rows])}
        pre = pred * np.array([ratio.get(a, 1.0) for a in arm])
        rule = {"days": list(days), "share": {}, "multiple": {}, "pre_multiple": multiples(pre, rows)}
        forecasts = {0: pre}
        for k in days:
            share_k = early[k] / stock
            pooled = float(np.median(share_k[rows]))
            share = {a: float(np.median(share_k[rows & (arm == a)])) if (rows & (arm == a)).sum() >= 20 else pooled
                     for a in np.unique(arm)}
            pace = early[k] / np.array([share[a] for a in arm])
            forecasts[k] = np.sqrt(np.maximum(pace, 0) * pre)
            rule["share"][str(k)] = {**share, "pooled": pooled}
            rule["multiple"][str(k)] = multiples(forecasts[k], rows)
        return rule, forecasts

    test = np.isin(month, holdout)
    fitted, forecasts = fit(~test)
    rows = []
    for k, forecast in forecasts.items():
        m = fitted["pre_multiple"] if k == 0 else fitted["multiple"][str(k)]
        plan, actual = forecast[test] * m["80"], stock[test]
        rows.append({"day": k, "plan": "개시 전 P80" if k == 0 else f"{k}일 뒤 사전·속도 평균 P80", "events": int(test.sum()),
                     "wape_pct": float(100 * np.abs(forecast[test] * m["50"] - actual).sum() / actual.sum()),
                     "over_pct": float(100 * np.maximum(plan - actual, 0).sum() / actual.sum()),
                     "short_pct": float(100 * np.maximum(actual - plan, 0).sum() / actual.sum()),
                     "short_events_pct": float(100 * np.mean(actual > plan))})
    validation = pl.DataFrame(rows)
    rule, _ = fit(np.ones(len(arm), bool), stock_per_paid)
    rule["validation"] = {str(r["day"]): {k: r[k] for k in ("events", "wape_pct", "over_pct", "short_pct", "short_events_pct")}
                          for r in rows}
    rule["holdout_months"] = list(holdout)
    return rule, validation


# ---------------------------------------------------------------- dashboard predictions

def eligible_items(design, day):
    stable, all4, base, *_ = design.pre(day)
    return np.flatnonzero(stable & all4 & (base >= 10) & (design.category != ""))


def scenario_frame(design, events, items, day, costs, unit_costs=None):
    """Every eligible SKU × dashboard arm at `day`, with arm-typical depth and current context.

    `costs` feeds the model feature `cost_ratio` (unchanged). `unit_costs` is the regular cost used for profit;
    without it the feature cost is used, as before."""
    _, _, base, price, _, feat = design.pre(day)
    onset_counts = {}
    for e in design.programs.events:
        if e["day"] < day:
            onset_counts[e["i"]] = onset_counts.get(e["i"], 0) + 1
    rivals = {}
    depth = dict(events.group_by("arm").agg(pl.col("depth").median()).iter_rows())
    cost_ratio = dict(events.group_by("arm").agg(pl.col("cost_ratio").median()).iter_rows())
    rows = []
    for i in items:
        c = design.category[i]
        if c not in rivals:
            rivals[c] = int(design.programs.any_promo[design.category == c, day].sum())
        own = costs.get(design.items["item"][int(i)])
        for arm in DASHBOARD_ARMS:
            rows.append({"i": int(i), "item": design.items["item"][int(i)], "arm": arm, "category": c,
                         "large": design.large_category[i], "depth": depth.get(arm), "log_price": feat[i, 2],
                         "log_base": feat[i, 0], "trend": feat[i, 1], "log_stores": feat[i, 3],
                         "month": (START + timedelta(days=day)).month, "festival": 0.0,
                         "rivals": float(rivals[c] - design.programs.any_promo[i, day]),
                         "order": float(1 + onset_counts.get(int(i), 0)),
                         "cost_ratio": (own / np.exp(feat[i, 2])) if own and np.isfinite(feat[i, 2]) else cost_ratio.get(arm),
                         "unit_cost": (unit_costs or costs).get(design.items["item"][int(i)]), "price": float(np.exp(feat[i, 2])) if np.isfinite(feat[i, 2]) else None,
                         **carry(design, i, day)})
    return pl.DataFrame(rows, infer_schema_length=None)


def breakeven_lift(base_units, base_revenue, unit_cost, revenue_per_unit_promo, regular_price=None, share=0.0):
    """Units lift at which promo gross profit equals no-promo gross profit (None if never).

    With a supplier share, each promoted unit also earns share × (regular price − promo revenue per unit)."""
    margin_base = base_revenue - base_units * unit_cost
    margin_unit = revenue_per_unit_promo - unit_cost
    if regular_price is not None:
        margin_unit += share * max(regular_price - revenue_per_unit_promo, 0)
    if margin_unit <= 0 or base_units <= 0:
        return None
    return margin_base / (margin_unit * base_units) - 1
