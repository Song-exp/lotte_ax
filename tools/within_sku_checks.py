"""Same-SKU comparisons: the homeshopping "same product, different broadcast" design rehearsed on 2025 POS.

W1 benefit type with vs without SKU fixed effects (label = 06/08 event DiD log ratio).
W2 carryover: effect by gap since the SKU's previous promotion and by previous benefit.
W3 assignment selection: do pre-onset sales predict choosing 1+1 over 2+1, across and within SKUs?
W4 dCDH DID_M rehearsal: 2+1 switching on/off on a SKU × week panel, stayers in the same large category and week.

Run: .venv/Scripts/python.exe tools/within_sku_checks.py   (writes data/processed/within_sku/*.parquet)
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import estimate  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import ARM_NAMES, PROXY_ARMS, build_design  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402

OUT = ROOT / "data/processed/within_sku"
REF = "gift_2p1"
GAPS = [(0, 60, "60일 이하"), (61, 120, "61–120일"), (121, 400, "121일 이상")]
RNG = np.random.default_rng(20251122)


def ols(x, y, groups):
    """OLS with SKU-clustered standard errors (CR1)."""
    xtx_inv = np.linalg.pinv(x.T @ x)
    b = xtx_inv @ x.T @ y
    e = y - x @ b
    _, g = np.unique(groups, return_inverse=True)
    scores = np.zeros((g.max() + 1, x.shape[1]))
    np.add.at(scores, g, x * e[:, None])
    n, k, m = len(y), x.shape[1], g.max() + 1
    v = xtx_inv @ scores.T @ scores @ xtx_inv * (m / (m - 1)) * ((n - 1) / (n - k))
    return b, np.sqrt(np.diag(v))


def demean(a, groups):
    _, g = np.unique(groups, return_inverse=True)
    sums = np.zeros((g.max() + 1, *a.shape[1:]))
    np.add.at(sums, g, a)
    return a - (sums / np.bincount(g).reshape(-1, *([1] * (a.ndim - 1))))[g]


def dummies(values, ref):
    levels = [v for v in sorted(set(values)) if v != ref]
    return np.column_stack([np.asarray(values) == v for v in levels]).astype(float), levels


def fit(frame, y, terms, fe):
    """Returns {term: (coef, se)}; terms = list of (name, matrix, labels)."""
    x = np.column_stack([m for _, m, _ in terms])
    names = [f"{n}:{lab}" for n, _, labels in terms for lab in labels]
    yy = frame[y].to_numpy()
    if fe:
        x, yy = demean(x, frame["item"].to_numpy()), demean(yy, frame["item"].to_numpy())
    else:
        x, names = np.column_stack([np.ones(len(yy)), x]), ["const", *names]
    keep = x.std(axis=0) > 1e-12 if fe else np.ones(x.shape[1], bool)
    keep[0] = keep[0] or not fe
    b, se = ols(x[:, keep], yy, frame["item"].to_numpy())
    return dict(zip(np.array(names)[keep], zip(b, se)))


def rows_for(result, prefix, **meta):
    return [{**meta, "term": t.split(":", 1)[1], "coef": c, "se": s, "pct": 100 * np.expm1(c),
             "low_pct": 100 * np.expm1(c - 1.96 * s), "high_pct": 100 * np.expm1(c + 1.96 * s)}
            for t, (c, s) in result.items() if t.startswith(prefix)]


# ---------------------------------------------------------------- W1–W3 on the event table

def prepare(events, design):
    promo, terms, arm_of = design.programs.any_promo, design.programs.terms, design.programs.terms_arm
    gaps, previous = [], []
    for i, day in zip(events["i"].to_list(), events["day"].to_list()):
        before = np.flatnonzero(promo[i, :day])
        gaps.append(int(day - before.max() - 1) if len(before) else None)
        # Benefit in force on the last promotion day before the gap. The previous ANALYSED event is not it:
        # promotions that failed the eligibility rules sit in between (docs/실험_검토기록.md RW-1).
        code = terms[i, before.max()] if len(before) else 0
        previous.append(str(arm_of[code]) if code > 0 else None)
    y = {o: np.log((events[f"actual_{o}"].clip(0) + 1) / (events[f"cf_{o}"].clip(0) + 1)) for o in ("units", "revenue")}
    out = events.with_columns(gap=pl.Series(gaps, dtype=pl.Int64), prev_arm=pl.Series(previous, dtype=pl.String),
                              y_units=y["units"], y_revenue=y["revenue"]).sort("item", "day")
    band = pl.lit(None, pl.String)
    for lo, hi, lab in reversed(GAPS):
        band = pl.when(pl.col("gap").is_between(lo, hi)).then(pl.lit(lab)).otherwise(band)
    lo, hi = out["y_units"].quantile(.01), out["y_units"].quantile(.99)
    return out.with_columns(gap_band=pl.when(pl.col("gap").is_null()).then(pl.lit("이전 행사 없음")).otherwise(band),
                            y_units=pl.col("y_units").clip(lo, hi),
                            y_revenue=pl.col("y_revenue").clip(out["y_revenue"].quantile(.01), out["y_revenue"].quantile(.99)))


def w1(ev):
    arm_x, arms = dummies(ev["arm"].to_list(), REF)
    month_x, months = dummies(ev["month"].to_list(), 7)
    gap_x, gaps = dummies(ev["gap_band"].to_list(), "이전 행사 없음")
    order = ev.select(pl.col("order").cast(pl.Float64).log1p()).to_numpy()
    terms = [("arm", arm_x, arms), ("month", month_x, months), ("gap", gap_x, gaps), ("order", order, ["log1p"])]
    multi = ev.group_by("item").agg(arms=pl.col("arm").n_unique()).filter(pl.col("arms") >= 2)["item"]
    switchers = {a: ev.filter(pl.col("item").is_in(multi.implode()), pl.col("arm") == a)["item"].n_unique() for a in arms}
    rows = []
    for o in ("units", "revenue"):
        for label, fe, frame in [("SKU 간 비교(전체)", False, ev), ("SKU 간 비교(유형 2개+ SKU)", False, None),
                                 ("같은 SKU 비교(고정효과)", True, ev)]:
            sub = ev.filter(pl.col("item").is_in(multi.implode())) if frame is None else frame
            idx = ev["id"].is_in(sub["id"].implode()).to_numpy()
            t = [(n, m[idx], lab) for n, m, lab in terms]
            res = fit(sub, f"y_{o}", t, fe)
            rows += rows_for(res, "arm:", model=label, outcome=o, events=sub.height, skus=sub["item"].n_unique())
    out = pl.DataFrame(rows).with_columns(arm=pl.col("term").replace_strict(ARM_NAMES, default=pl.col("term")),
                                          within_skus=pl.col("term").replace_strict(switchers, default=None))
    return out.select("outcome", "arm", "model", "events", "skus", "within_skus", "pct", "low_pct", "high_pct", "coef", "se")


def w2(ev):
    rep = ev.filter(pl.col("gap").is_not_null())
    rows = []
    for fe in (False, True):
        arm_x, arms = dummies(rep["arm"].to_list(), REF)
        month_x, months = dummies(rep["month"].to_list(), 7)
        gap_x, gaps = dummies(rep["gap_band"].to_list(), "121일 이상")
        strong = (rep["prev_arm"] == "gift_1p1").fill_null(False).to_numpy().astype(float)[:, None]
        terms = [("arm", arm_x, arms), ("month", month_x, months), ("gap", gap_x, gaps), ("prev", strong, ["직전 1+1"])]
        for o in ("units", "revenue"):
            res = fit(rep, f"y_{o}", terms, fe)
            for prefix in ("gap:", "prev:"):
                rows += rows_for(res, prefix, model="같은 SKU(고정효과)" if fe else "SKU 간", outcome=o, events=rep.height)
    counts = dict(rep.group_by("gap_band").len().iter_rows())
    return pl.DataFrame(rows).with_columns(events_in_term=pl.col("term").replace_strict(counts, default=None))


def w3(ev):
    pair = ev.filter(pl.col("arm").is_in(["gift_1p1", "gift_2p1"]))
    y = (pair["arm"] == "gift_1p1").to_numpy().astype(float)
    x_raw = pair.select("trend", "log_base", "log_price").to_numpy()
    ok = np.isfinite(x_raw).all(axis=1)
    pair, y, x_raw = pair.filter(pl.Series(ok)), y[ok], x_raw[ok]
    z = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    month_x, months = dummies(pair["month"].to_list(), 7)
    rows = []
    for fe in (False, True):
        frame = pair.with_columns(choose=y)
        res = fit(frame, "choose", [("pre", z, ["사전 추세", "사전 판매 규모", "정상가"]), ("month", month_x, months)], fe)
        for t, (c, s) in res.items():
            if t.startswith("pre:"):
                rows.append({"model": "같은 SKU(고정효과)" if fe else "SKU 간", "feature": t[4:], "pp_per_sd": 100 * c,
                             "low_pp": 100 * (c - 1.96 * s), "high_pp": 100 * (c + 1.96 * s), "events": pair.height,
                             "share_1p1_pct": 100 * y.mean()})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- W4: dCDH DID_M on SKU × week

def w4(design, full):
    t = design.programs.terms
    arm_of = design.programs.terms_arm
    is2 = (t > 0) & (arm_of[np.maximum(t, 0)] == "gift_2p1")
    other = design.programs.any_promo & ~is2
    weeks = 52
    days = lambda a: a[:, :weeks * 7].reshape(len(a), weeks, 7).sum(axis=2)  # noqa: E731
    d2, dother = days(is2.astype(int)), days(other.astype(int))
    units = design.panel.values[:, :weeks * 7, 0]
    y = units.reshape(len(units), weeks, 7).sum(axis=2)
    d = np.where((d2 >= 4) & (dother == 0), 1.0, np.where((d2 == 0) & (dother == 0), 0.0, np.nan))
    d[~np.isfinite(y)] = np.nan
    large = design.large_category
    lv, large_id = np.unique(large, return_inverse=True)
    active = np.isfinite(y).all(axis=1) & (np.nanmean(y, axis=1) >= 10) & (large != "")

    def did_m(w, transform):
        yy = transform(y)
        num_j = num_l = n_j = n_l = 0.0
        for s in range(1, weeks):
            prev, cur, dy = d[:, s - 1], d[:, s], yy[:, s] - yy[:, s - 1]
            ok = active & np.isfinite(prev) & np.isfinite(cur) & np.isfinite(dy)
            for code in range(len(lv)):
                cell = ok & (large_id == code)
                for a, b, sign in ((0, 1, 1), (1, 0, -1)):
                    sw, st = cell & (prev == a) & (cur == b), cell & (prev == a) & (cur == a)
                    ws, wt = w[sw].sum(), w[st].sum()
                    if ws == 0 or wt == 0:
                        continue
                    gap = (w[sw] @ dy[sw]) / ws - (w[st] @ dy[st]) / wt
                    if sign > 0:
                        num_j, n_j = num_j + ws * gap, n_j + ws
                    else:
                        num_l, n_l = num_l - ws * gap, n_l + ws
        return {"joiners": num_j / n_j, "leavers": num_l / n_l, "did_m": (num_j + num_l) / (n_j + n_l),
                "n_joiners": n_j, "n_leavers": n_l}

    rows = []
    for name, transform in [("units", lambda v: v), ("log_units", np.log1p)]:
        point = did_m(np.ones(len(y)), transform)
        draws = [did_m(RNG.multinomial(len(y), np.full(len(y), 1 / len(y))).astype(float), transform)
                 for _ in range(200)]
        for key in ("joiners", "leavers", "did_m"):
            v = np.array([x[key] for x in draws])
            rows.append({"outcome": name, "estimand": {"joiners": "켜질 때(0→1)", "leavers": "꺼질 때(1→0, 부호 반전)",
                                                       "did_m": "DID_M(합산)"}[key],
                         "effect": point[key], "low": np.percentile(v, 2.5), "high": np.percentile(v, 97.5),
                         "switch_cells": point["n_joiners"] if key == "joiners" else point["n_leavers"] if key == "leavers"
                         else point["n_joiners"] + point["n_leavers"]})
    # 06-style reference: first-week effect of the estimated 2+1 events
    k = np.array([r["arm"] == "gift_2p1" for r in full.events])
    week1 = full.point[k, 4, 0]
    ref = {"outcome": "units", "estimand": "참고: 06 설계 2+1 첫 주 효과", "effect": float(week1.mean()),
           "low": None, "high": None, "switch_cells": float(k.sum())}
    lift = full.actual[k, 4, 0].sum() / full.counterfactual[k, 4, 0].sum() - 1
    ref_log = {"outcome": "log_units", "estimand": "참고: 06 설계 2+1 첫 주 log(1+증가율)",
               "effect": float(np.log1p(lift)), "low": None, "high": None, "switch_cells": float(k.sum())}
    return pl.DataFrame([*rows, ref, ref_log], infer_schema_length=None)


def self_check():
    """FE regression must recover a within-SKU arm gap that the cross-SKU regression gets wrong."""
    rng = np.random.default_rng(0)
    item = np.repeat(np.arange(300), 3).astype(str)
    quality = np.repeat(rng.normal(size=300), 3)
    arm = np.where(rng.random(900) < .3 + .4 * (quality > 0), "gift_1p1", REF)   # good SKUs get 1+1 more often
    y = .5 * (arm == "gift_1p1") + quality + rng.normal(scale=.1, size=900)
    frame = pl.DataFrame({"item": item, "y": y})
    x, labels = dummies(arm.tolist(), REF)
    fe = fit(frame, "y", [("arm", x, labels)], True)["arm:gift_1p1"][0]
    pooled = fit(frame, "y", [("arm", x, labels)], False)["arm:gift_1p1"][0]
    assert abs(fe - .5) < .03 and pooled > .7, (fe, pooled)


def main():
    self_check()
    OUT.mkdir(parents=True, exist_ok=True)
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)
    events = prepare(recorded_basis(pl.read_parquet(ROOT / "data/processed/causal_model/events.parquet")), design)
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    full = estimate(design.panel, matches, design.category, n_boot=0)
    assert len(full.events) == events.height, "06/08 event set changed"
    results = {"w1_arm_within_sku": w1(events), "w2_carryover": w2(events), "w3_assignment": w3(events),
               "w4_dcdh_2p1": w4(design, full)}
    with pl.Config(tbl_rows=80, tbl_cols=14, tbl_width_chars=220, float_precision=2):
        print(events.group_by("gap_band").len().sort("gap_band"))
        for name, frame in results.items():
            frame.write_parquet(OUT / f"{name}.parquet")
            print(f"\n== {name}\n{frame}")


if __name__ == "__main__":
    main()
