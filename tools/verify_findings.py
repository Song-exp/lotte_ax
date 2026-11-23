"""Second-round checks for findings whose evidence was weak (docs/실험결과_기록.md §7–8).

V1 W1 "discount types beat 2+1 within a SKU": within-SKU permutation test, selection mechanism, adjacent switch pairs.
V2 W2 "effect drops after a 1+1": lead placebo (the NEXT event being 1+1 must not matter).
V3 W3 "1+1 lands in sales dips → mean reversion": dip size, reversion slope in no-promo windows, effect with dip control.
V4 X2 "2+1 response falls with price": price slope within large / mid category.
V5 W4 "dCDH switch-on effect ≫ 06": dCDH joiners restricted to 06-like clean onsets.

Run: .venv/Scripts/python.exe tools/verify_findings.py   (writes data/processed/verify_findings/*.parquet)
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src.causal_experiment import estimate  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import ARM_NAMES, PROXY_ARMS, build_design  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402
from within_sku_checks import REF, demean, dummies, fit, ols, prepare  # noqa: E402

OUT = ROOT / "data/processed/verify_findings"
RNG = np.random.default_rng(7)
ARMS = ["gift_1p1", "disc_uncond", "disc_cond", "gift_nm", "gift_combo"]


def base_terms(ev):
    month_x, months = dummies(ev["month"].to_list(), 7)
    gap_x, gaps = dummies(ev["gap_band"].to_list(), "이전 행사 없음")
    order = ev.select(pl.col("order").cast(pl.Float64).log1p()).to_numpy()
    return [("month", month_x, months), ("gap", gap_x, gaps), ("order", order, ["log1p"])]


def arm_fit(ev, y="y_units", extra=()):
    arm_x, arms = dummies(ev["arm"].to_list(), REF)
    return fit(ev, y, [("arm", arm_x, arms), *base_terms(ev), *extra], True)


def boot_mean(values, groups=None, b=2000):
    values = np.asarray(values, float)
    if groups is None:
        draws = [values[RNG.integers(0, len(values), len(values))].mean() for _ in range(b)]
    else:
        _, g = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
        draws = [values[np.concatenate([members[k] for k in RNG.integers(0, len(members), len(members))])].mean()
                 for _ in range(b)]
    return values.mean(), *np.percentile(draws, [2.5, 97.5])


# ---------------------------------------------------------------- V1

def v1(ev):
    observed = arm_fit(ev)
    # (a) shuffle benefit labels among each SKU's own events; SKUs with one event are unaffected.
    items, arms = ev["item"].to_numpy(), ev["arm"].to_numpy()
    _, g = np.unique(items, return_inverse=True)
    groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    groups = [m for m in groups if len(set(arms[m])) > 1]
    perm = {a: [] for a in ARMS}
    for _ in range(1000):
        shuffled = arms.copy()
        for m in groups:
            shuffled[m] = RNG.permutation(arms[m])
        res = arm_fit(ev.with_columns(arm=pl.Series(shuffled)))
        for a in ARMS:
            perm[a].append(res.get(f"arm:{a}", (np.nan, 0))[0])
    rows_a = []
    for a in ARMS:
        c = observed[f"arm:{a}"][0]
        p = np.mean(np.abs(np.array(perm[a])) >= abs(c))
        rows_a.append({"arm": ARM_NAMES[a], "within_pct": 100 * np.expm1(c), "perm_p": p,
                       "perm_null_p95_pct": 100 * np.expm1(np.nanpercentile(np.abs(perm[a]), 95))})

    # (b) are SKUs that ever got benefit X weaker responders to 2+1?
    sku = ev.group_by("item").agg(arms=pl.col("arm").unique())
    two = ev.filter(pl.col("arm") == REF).join(sku, on="item")
    rows_b = []
    for a in ["disc_uncond", "disc_cond", "gift_nm", "gift_1p1", "gift_combo"]:
        flag = two["arms"].list.contains(a).to_numpy()
        y = two["y_units"].to_numpy()
        if flag.sum() < 5:
            continue
        diff = []
        idx_t, idx_f = np.flatnonzero(flag), np.flatnonzero(~flag)
        for _ in range(2000):
            t = idx_t[RNG.integers(0, len(idx_t), len(idx_t))]
            f = idx_f[RNG.integers(0, len(idx_f), len(idx_f))]
            diff.append(y[t].mean() - y[f].mean())
        rows_b.append({"group": f"{ARM_NAMES[a]}도 받은 SKU", "events_2p1": int(flag.sum()),
                       "skus": int(two.filter(pl.Series(flag))["item"].n_unique()),
                       "their_2p1_pct": 100 * np.expm1(y[flag].mean()), "others_2p1_pct": 100 * np.expm1(y[~flag].mean()),
                       "gap_pp": 100 * (np.expm1(y[flag].mean()) - np.expm1(y[~flag].mean())),
                       "low_log": np.percentile(diff, 2.5), "high_log": np.percentile(diff, 97.5)})

    # (c) adjacent switches of the same SKU within 120 days: X minus 2+1, both orders pooled.
    s = ev.sort("item", "day").with_columns(
        next_arm=pl.col("arm").shift(-1).over("item"), next_y=pl.col("y_units").shift(-1).over("item"),
        next_gap=(pl.col("day").shift(-1) - pl.col("day")).over("item"))
    pairs = s.filter(pl.col("next_gap") <= 120)
    rows_c = []
    for a in ARMS:
        ab = pairs.filter(pl.col("arm") == REF, pl.col("next_arm") == a).select(d=pl.col("next_y") - pl.col("y_units"), o=pl.lit("2+1→X"))
        ba = pairs.filter(pl.col("arm") == a, pl.col("next_arm") == REF).select(d=pl.col("y_units") - pl.col("next_y"), o=pl.lit("X→2+1"))
        both = pl.concat([ab, ba])
        if both.height < 5:
            rows_c.append({"arm": ARM_NAMES[a], "pairs": both.height})
            continue
        m, lo, hi = boot_mean(both["d"].to_numpy())
        rows_c.append({"arm": ARM_NAMES[a], "pairs": both.height, "pairs_2p1_first": ab.height,
                       "pct": 100 * np.expm1(m), "low_pct": 100 * np.expm1(lo), "high_pct": 100 * np.expm1(hi),
                       "pct_if_2p1_first": 100 * np.expm1(ab["d"].mean()) if ab.height else None,
                       "pct_if_x_first": 100 * np.expm1(ba["d"].mean()) if ba.height else None})
    return pl.DataFrame(rows_a), pl.DataFrame(rows_b), pl.DataFrame(rows_c, infer_schema_length=None)


# ---------------------------------------------------------------- V2

def v2(ev):
    s = ev.sort("item", "day").with_columns(next_arm=pl.col("arm").shift(-1).over("item"))
    rep = s.filter(pl.col("gap").is_not_null())
    lag = (rep["prev_arm"] == "gift_1p1").fill_null(False).to_numpy().astype(float)[:, None]
    lead = (rep["next_arm"] == "gift_1p1").fill_null(False).to_numpy().astype(float)[:, None]
    rows = []
    for o in ("units", "revenue"):
        res = arm_fit(rep, f"y_{o}", [("carry", np.column_stack([lag, lead]), ["직전 행사가 1+1", "다음 행사가 1+1(위약)"])])
        for t in ("직전 행사가 1+1", "다음 행사가 1+1(위약)"):
            c, se = res[f"carry:{t}"]
            rows.append({"outcome": o, "term": t, "pct": 100 * np.expm1(c), "low_pct": 100 * np.expm1(c - 1.96 * se),
                         "high_pct": 100 * np.expm1(c + 1.96 * se), "events": rep.height,
                         "flagged": int((lag if "직전" in t else lead).sum())})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- V3

def log_dip(units, promo, i, day):
    """log(daily sales in the 4 weeks before onset / the SKU's no-promo daily sales in weeks −26..−5).
    Promo days are left out of the reference so earlier promotions do not remove the event; None if < 28 such days."""
    if day < 56:
        return None
    lo = max(0, day - 182)
    ref_days = ~promo[i, lo:day - 28] & np.isfinite(units[i, lo:day - 28])
    if ref_days.sum() < 28:
        return None
    recent = max(np.nansum(units[i, day - 28:day]), 0) / 28
    older = max(units[i, lo:day - 28][ref_days].mean(), 0)
    return float(np.log((recent + 1 / 28) / (older + 1 / 28)))


def v3(ev, design):
    units, promo = design.panel.values[:, :, 0], design.programs.any_promo
    ev = ev.with_columns(dip=pl.Series([log_dip(units, promo, i, d) for i, d in zip(ev["i"], ev["day"])], dtype=pl.Float64))
    # no-promo windows: how much does a dip revert over the next 28 days, relative to the same week's other items?
    rows, xs, ys, days = [], [], [], []
    finite = np.isfinite(units)
    for d in range(56, 337, 7):
        lo = max(0, d - 182)
        ok = ~promo[:, d - 28:d + 28].any(axis=1) & finite[:, d - 28:d + 28].all(axis=1)
        ref = ~promo[:, lo:d - 28] & finite[:, lo:d - 28]
        ok &= ref.sum(axis=1) >= 28
        recent = units[:, d - 28:d].sum(axis=1)
        ok &= recent >= 40
        older = np.maximum(np.where(ref, np.nan_to_num(units[:, lo:d - 28]), 0).sum(axis=1) / np.maximum(ref.sum(axis=1), 1), 0)
        nxt = np.maximum(units[:, d:d + 28].sum(axis=1), 0)
        xs.append(np.log((recent[ok] / 28 + 1 / 28) / (older[ok] + 1 / 28)))
        ys.append(np.log((nxt[ok] + 1) / (recent[ok] + 1)))
        days.append(np.full(ok.sum(), d))
    x, y, dd = np.concatenate(xs), np.concatenate(ys), np.concatenate(days)
    xd, yd = demean(x, dd), demean(y, dd)
    slope = float(xd @ yd / (xd @ xd))
    day_mean = {d: float(x[dd == d].mean()) for d in np.unique(dd)}
    grid = np.array(sorted(day_mean))
    near = lambda d: day_mean[int(grid[np.abs(grid - d).argmin()])]  # noqa: E731
    with_dip = ev.filter(pl.col("dip").is_finite()).with_columns(
        rel_dip=pl.col("dip") - pl.col("day").map_elements(near, pl.Float64))
    with_dip = with_dip.with_columns(expected_reversion=slope * pl.col("rel_dip"))
    # (a) dip by arm, raw and within SKU
    pair = with_dip.filter(pl.col("arm").is_in(["gift_1p1", REF]))
    is1 = (pair["arm"] == "gift_1p1").to_numpy().astype(float)[:, None]
    month_x, months = dummies(pair["month"].to_list(), 7)
    dip_within = fit(pair, "rel_dip", [("arm", is1, ["1+1"]), ("month", month_x, months)], True).get("arm:1+1", (np.nan, np.nan))
    dip_cross = fit(pair, "rel_dip", [("arm", is1, ["1+1"]), ("month", month_x, months)], False)["arm:1+1"]
    both = pair.group_by("item").agg(pl.col("arm").n_unique().alias("n")).filter(pl.col("n") == 2).height
    print(f"dip events {with_dip.height}, 1+1/2+1 {pair.height}, SKUs with both {both}", flush=True)
    for arm, g in with_dip.group_by("arm"):
        if arm[0] not in ARMS + [REF]:
            continue
        rows.append({"arm": ARM_NAMES[arm[0]], "events": g.height, "median_rel_dip_pct": 100 * np.expm1(g["rel_dip"].median()),
                     "mean_measured_effect_pct": 100 * np.expm1(g["y_units"].mean()),
                     "mean_expected_reversion_pct": 100 * np.expm1(g["expected_reversion"].mean())})
    summary = pl.DataFrame(rows).sort("arm")
    # (c) does controlling the dip change the 1+1 vs 2+1 gap?
    before = arm_fit(with_dip)["arm:gift_1p1"]
    after = arm_fit(with_dip, extra=[("dip", with_dip["rel_dip"].to_numpy()[:, None], ["rel_dip"])])
    adjusted = with_dip.with_columns(y_units=pl.col("y_units") - pl.col("expected_reversion"))
    net = arm_fit(adjusted)["arm:gift_1p1"]
    gap = pl.DataFrame([
        {"model": "같은 SKU, dip 산출 가능 행사", "pct": 100 * np.expm1(before[0]), "se": before[1]},
        {"model": "+ dip 통제", "pct": 100 * np.expm1(after["arm:gift_1p1"][0]), "se": after["arm:gift_1p1"][1]},
        {"model": "무행사 창 평균 회귀분 차감", "pct": 100 * np.expm1(net[0]), "se": net[1]},
    ]).with_columns(events=pl.lit(with_dip.height), dip_coef=pl.lit(after["dip:rel_dip"][0]),
                    reversion_slope=pl.lit(slope), windows=pl.lit(len(x)),
                    within_dip_gap_1p1_pct=pl.lit(100 * np.expm1(dip_within[0])),
                    cross_dip_gap_1p1_pct=pl.lit(100 * np.expm1(dip_cross[0])), cross_dip_gap_se=pl.lit(dip_cross[1]),
                    within_dip_gap_se=pl.lit(dip_within[1]))
    return summary, gap


# ---------------------------------------------------------------- V4

def v4(ev):
    two = ev.filter(pl.col("arm") == REF, pl.col("log_price").is_finite())
    rows = []
    for label, fe_col in [("대분류 내", "large"), ("중분류 내", "category")]:
        g = two[fe_col].to_numpy()
        x = np.column_stack([two["log_price"].to_numpy(), two["log_base"].to_numpy(),
                             dummies(two["month"].to_list(), 7)[0]])
        for o in ("units", "revenue"):
            xd, yd = demean(x, g), demean(two[f"y_{o}"].to_numpy(), g)
            b, se = ols(xd, yd, two["item"].to_numpy())
            rows.append({"comparison": label, "outcome": o, "events": two.height, "groups": int(len(set(g))),
                         "per_doubling_price_pp": 100 * b[0] * np.log(2), "low_pp": 100 * (b[0] - 1.96 * se[0]) * np.log(2),
                         "high_pp": 100 * (b[0] + 1.96 * se[0]) * np.log(2)})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- V5

def v5(design, full):
    t, arm_of = design.programs.terms, design.programs.terms_arm
    is2 = (t > 0) & (arm_of[np.maximum(t, 0)] == REF)
    other = design.programs.any_promo & ~is2
    weeks = 52
    wk = lambda a: a[:, :weeks * 7].reshape(len(a), weeks, 7).sum(axis=2)  # noqa: E731
    d2, dother = wk(is2.astype(int)), wk(other.astype(int))
    y = wk(design.panel.values[:, :, 0])
    d = np.where((d2 >= 4) & (dother == 0), 1.0, np.where((d2 == 0) & (dother == 0), 0.0, np.nan))
    lv, large_id = np.unique(design.large_category, return_inverse=True)
    ok_item = design.large_category != ""
    rows = []
    for clean in (0, 4):
        for name, tf in [("units", lambda v: v), ("log_units", lambda v: np.log1p(np.maximum(v, 0)))]:
            yy = tf(y)

            def joiners(w):
                num = den = 0.0
                for s in range(max(1, clean), weeks):
                    prev_off = np.all(d[:, s - max(clean, 1):s] == 0, axis=1)
                    base = yy[:, s - 1] if clean == 0 else np.mean(y[:, s - clean:s], axis=1)
                    elig = ok_item & prev_off & np.isfinite(yy[:, s]) & np.isfinite(yy[:, s - 1])
                    if clean:
                        elig &= np.isfinite(base) & (base >= 10)
                    dy = yy[:, s] - yy[:, s - 1]
                    for code in range(len(lv)):
                        cell = elig & (large_id == code)
                        sw, st = cell & (d[:, s] == 1), cell & (d[:, s] == 0)
                        ws, wt = w[sw].sum(), w[st].sum()
                        if ws and wt:
                            num += ws * ((w[sw] @ dy[sw]) / ws - (w[st] @ dy[st]) / wt)
                            den += ws
                return num / den, den

            point, n = joiners(np.ones(len(y)))
            draws = [joiners(RNG.multinomial(len(y), np.full(len(y), 1 / len(y))).astype(float))[0] for _ in range(200)]
            rows.append({"sample": "전환 직전 1주 무행사(W4)" if clean == 0 else "직전 4주 무행사 + 주평균 10개 이상",
                         "outcome": name, "joiner_cells": n, "effect": point,
                         "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5)})
    k = np.array([r["arm"] == REF for r in full.events])
    lift = full.actual[k, 4, 0].sum() / full.counterfactual[k, 4, 0].sum() - 1
    rows += [{"sample": "참고: 06 설계 2+1 첫 주", "outcome": "units", "joiner_cells": float(k.sum()),
              "effect": float(full.point[k, 4, 0].mean())},
             {"sample": "참고: 06 설계 2+1 첫 주", "outcome": "log_units", "joiner_cells": float(k.sum()),
              "effect": float(np.log1p(lift))}]
    return pl.DataFrame(rows, infer_schema_length=None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)
    ev = prepare(recorded_basis(pl.read_parquet(ROOT / "data/processed/causal_model/events.parquet")), design)
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    full = estimate(design.panel, matches, design.category, n_boot=0)
    a, b, c = v1(ev)
    s3, g3 = v3(ev, design)
    results = {"v1a_permutation": a, "v1b_selection": b, "v1c_adjacent_pairs": c, "v2_lead_placebo": v2(ev),
               "v3_dip_by_arm": s3, "v3_gap": g3, "v4_price_slope": v4(ev), "v5_clean_dcdh": v5(design, full)}
    with pl.Config(tbl_rows=60, tbl_cols=16, tbl_width_chars=230, float_precision=3):
        for name, frame in results.items():
            frame.write_parquet(OUT / f"{name}.parquet")
            print(f"\n== {name}\n{frame}")


if __name__ == "__main__":
    main()
