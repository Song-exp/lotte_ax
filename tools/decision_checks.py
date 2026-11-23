"""Checks the agent's recommendation claims need before it can say "A beats B for this product".

Profit everywhere here = Δrevenue − regular cost × Δunits + supplier share × benefit value (src/profit.py);
A1 and A4 use the default share, A5 sweeps it.

A1 uncertainty of the A − B contrast: refit stage 2 on resampled events; P(best arm stays best), gap interval.
A2 validation of swapped-benefit predictions: same SKU, consecutive events with different benefits.
A3 overlap: propensity of each benefit given onset features; flag product × benefit outside common support.
A4 policy value (plan H3b): model profit policy vs constant / units-max / logged MD policy, doubly robust.

All on the 08 event table and scenario. Run: .venv/Scripts/python.exe tools/decision_checks.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_model import DASHBOARD_ARMS, Effect, month_start  # noqa: E402
from src.profit import ARM_SHARES, DEFAULT_SHARE, SHARES, benefit_value, incremental_profit, share_label, supplier_shares  # noqa: E402
from src.proxy_experiments import ARM_NAMES  # noqa: E402

DATA = ROOT / "data/processed/causal_model"
OUT = ROOT / "data/processed/decision_checks"
META = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
MODEL = META["best"]["effect_model"]
# The model predicts paid units. Profit needs the recorded quantity (free units of pre-settled gifts are goods the
# retailer buys): paid units × this ratio, by benefit (08 meta; 1 when the benefit records no free units).
GOODS = META.get("goods_per_paid", {})


def goods_ratio(arms):
    arms = np.asarray(arms, dtype=object)
    return np.array([GOODS.get(a, 1.0) for a in arms.ravel()], dtype=float).reshape(arms.shape)
RNG = np.random.default_rng(11)
SUPPORT_MIN = .02      # ponytail: fixed propensity floor (also the A4 clip); a per-arm floor if positivity varies a lot
P_FEATURES = ["log_price", "log_base", "trend", "log_stores", "month", "festival", "rivals", "order"]


def increments(frame, lift, base_units, base_revenue, cost, price, share=None):
    """Incremental gross profit and units of a benefit, given its (units, revenue) lift (definition: src/profit.py).
    `share` None takes each benefit's own supplier share."""
    du, dr = base_units * lift[:, 0], base_revenue * lift[:, 1]
    goods = (base_units + du) * goods_ratio(frame["arm"].to_list())
    return incremental_profit(dr, goods - base_units, cost, benefit_value(goods, base_revenue + dr, price),
                              supplier_shares(frame["arm"].to_list(), share)), du


def scenario_price(scen):
    """Regular unit price of a December item: the price on record, else its no-promotion revenue per unit.
    Same rule as the dashboard (compare.js unitPrice). Four in ten items have no price on record; a zero there
    would drop their benefit value, and with it the supplier share, from the profit."""
    price = scen.select(pl.coalesce(pl.col("price").cast(pl.Float64),
                                    pl.when(pl.col("base_units") > 0).then(pl.col("base_revenue") / pl.col("base_units"))))
    return np.nan_to_num(price.to_series().to_numpy())


def policy_arrays(test, lift, share=None):
    """Model profit of every benefit and the observed profit of the benefit that ran, same definition for all."""
    cost, bu, br = (test[k].to_numpy()[:, None] for k in ("regular_cost", "pre28_units", "pre28_revenue"))
    price = np.exp(test["log_price"].to_numpy())
    price = np.nan_to_num(np.where(np.isfinite(price), price, br[:, 0] / np.maximum(bu[:, 0], 1e-9)))
    arms = sorted(DASHBOARD_ARMS)
    goods_a = bu * (1 + lift[:, :, 0]) * goods_ratio(arms)[None, :]
    spend_a = benefit_value(goods_a, br * (1 + lift[:, :, 1]), price[:, None])
    mhat = incremental_profit(br * lift[:, :, 1], goods_a - bu, cost, spend_a, supplier_shares(arms, share)[None, :])
    goods_obs = (test["goods_units"] if "goods_units" in test.columns else test["actual_units"]).to_numpy()
    spend_obs = benefit_value(goods_obs, test["actual_revenue"].to_numpy(), price)
    y = incremental_profit((test["actual_revenue"] - test["cf_revenue"]).to_numpy(),
                           goods_obs - test["cf_units"].to_numpy(), cost[:, 0], spend_obs,
                           supplier_shares(test["arm"].to_list(), share))
    return mhat, y, spend_a, spend_obs


def log_label(frame, o="units"):
    return np.log((frame[f"actual_{o}"].clip(0).to_numpy() + 1) / (frame[f"cf_{o}"].clip(0).to_numpy() + 1))


# ---------------------------------------------------------------- A1

def a1(events, scen, flags, b=100):
    """flags: scenario product × benefit with `in_support` (A3)."""
    train = events.filter(pl.col("day") + 28 <= month_start(12))
    scen = scen.filter(pl.col("unit_cost").is_not_null()).sort("i", "arm")
    arms = sorted(DASHBOARD_ARMS)
    n_items = scen["i"].n_unique()
    assert scen.height == n_items * len(arms)
    bu, br, c = (scen[k].to_numpy() for k in ("base_units", "base_revenue", "unit_cost"))
    price = scenario_price(scen)
    support = scen.select("i", "arm").join(flags.select("i", "arm", "in_support"), on=["i", "arm"], how="left")[
        "in_support"].fill_null(False).to_numpy().reshape(n_items, len(arms))
    # Same candidate set as the dashboard: comparable cases (A3) AND the 08 evidence badge "모델 예측".
    support &= (scen["support"] == "모델 예측").to_numpy().reshape(n_items, len(arms))

    def profit(model):
        p, _ = increments(scen, model.predict(scen)[MODEL], bu, br, c, price)
        return p.reshape(n_items, len(arms))

    point = profit(Effect(train))
    draws = np.stack([profit(Effect(train[RNG.integers(0, train.height, train.height)])) for _ in range(b)])
    rows = np.arange(n_items)
    frames, overall = [], []
    for scope, mask in [("전체 대안", np.ones_like(support)), ("지원 범위 안", support)]:
        pt = np.where(mask, point, -np.inf)
        dr = np.where(mask[None], draws, -np.inf)
        ok = mask.sum(axis=1) >= 2
        best, second = pt.argmax(axis=1), np.argsort(pt, axis=1)[:, -2]
        gap = draws[:, rows, best] - draws[:, rows, second]
        f = scen.select("i", "item", "category").unique("i", keep="first").sort("i").with_columns(
            scope=pl.lit(scope), candidates=mask.sum(axis=1), best=pl.Series([arms[k] for k in best]),
            second=pl.Series([arms[k] for k in second]), best_profit=point[rows, best],
            gap=point[rows, best] - point[rows, second], gap_low=np.percentile(gap, 2.5, axis=0),
            gap_high=np.percentile(gap, 97.5, axis=0), p_best=(dr.argmax(axis=2) == best).mean(axis=0),
            p_beats_none=(draws[:, rows, best] > 0).mean(axis=0), best_in_support=support[rows, best]).filter(pl.Series(ok))
        frames.append(f)
        overall.append(f.select(scope=pl.lit(scope), items=pl.len(),
                                stable_pct=(pl.col("p_best") >= .8).mean() * 100,
                                unstable_pct=(pl.col("p_best") < .5).mean() * 100,
                                gap_excludes_zero_pct=(pl.col("gap_low") > 0).mean() * 100,
                                best_out_of_support_pct=(~pl.col("best_in_support")).mean() * 100))
    items = pl.concat(frames)
    summary = items.group_by("scope", "best").agg(
        items=pl.len(), p_best_median=pl.col("p_best").median(),
        stable_pct=(pl.col("p_best") >= .8).mean() * 100, gap_excludes_zero_pct=(pl.col("gap_low") > 0).mean() * 100,
        beats_none_pct=(pl.col("p_beats_none") >= .9).mean() * 100).sort("scope", "items", descending=[False, True])
    no_cost = int(pl.read_parquet(DATA / "scenario.parquet")["i"].n_unique() - n_items)
    return items, summary, pl.concat(overall).with_columns(excluded_no_cost=pl.lit(no_cost))


# ---------------------------------------------------------------- A2

def a2(events):
    ev = events.sort("item", "day").with_columns(y=pl.Series(log_label(events.sort("item", "day"))))
    ev = ev.with_columns(prev_id=pl.col("id").shift().over("item"))
    first = ev.select(prev_id="id", y1="y", arm1="arm")
    pairs = ev.filter(pl.col("prev_id").is_not_null(), pl.col("month").is_between(3, 11)).join(first, on="prev_id")
    rows = []
    for m in range(3, 12):
        test = pairs.filter(pl.col("month") == m)
        if not test.height:
            continue
        model = Effect(events.filter(pl.col("day") + 28 <= month_start(m)))
        e1 = events.filter(pl.col("id").is_in(test["prev_id"].implode()))
        e1 = test.select("prev_id").join(e1, left_on="prev_id", right_on="id", how="left")
        p2, p1 = model.predict(test), model.predict(e1)
        rows.append(test.select("id", "item", "arm", "arm1", "y", "y1").with_columns(
            m2=np.log1p(p2[MODEL][:, 0]), m1=np.log1p(p1[MODEL][:, 0]),
            t2=np.log1p(p2["유형 평균"][:, 0]), t1=np.log1p(p1["유형 평균"][:, 0]), month=pl.lit(m)))
    p = pl.concat(rows)
    resid1, resid2 = (p["y1"] - p["m1"]).to_numpy(), (p["y"] - p["m2"]).to_numpy()
    persistence = float(np.cov(resid1, resid2)[0, 1] / resid1.var())
    p = p.with_columns(anchor_model=pl.col("y1") + pl.col("m2") - pl.col("m1"),
                       anchor_type=pl.col("y1") + pl.col("t2") - pl.col("t1"),
                       partial=pl.col("m2") + persistence * (pl.col("y1") - pl.col("m1")))
    out = []
    for label, f in [("다른 혜택으로 바뀐 쌍", p.filter(pl.col("arm") != pl.col("arm1"))),
                     ("같은 혜택 반복 쌍", p.filter(pl.col("arm") == pl.col("arm1")))]:
        y, y1 = f["y"].to_numpy(), f["y1"].to_numpy()
        for name, col in [("모델(상품 과거 미사용)", "m2"), ("유형 평균", "t2"), ("직전 행사 효과 그대로", "y1"),
                          ("직전 효과 + 모델 대비", "anchor_model"), ("직전 효과 + 유형 대비", "anchor_type"),
                          (f"모델 + 직전 잔차×{persistence:.2f}", "partial")]:
            pred = f[col].to_numpy()
            err = np.abs(pred - y)
            draws = [err[RNG.integers(0, len(err), len(err))].mean() for _ in range(2000)]
            sign = np.mean(np.sign(pred - y1) == np.sign(y - y1)) if col != "y1" and label.startswith("다른") else None
            out.append({"pairs": label, "predictor": name, "n": len(y), "mae_log": err.mean(),
                        "mae_low": np.percentile(draws, 2.5), "mae_high": np.percentile(draws, 97.5),
                        "contrast_sign_acc_pct": None if sign is None else 100 * sign})
    return pl.DataFrame(out), persistence, p


# ---------------------------------------------------------------- A3

def a3(events, scen):
    ev = events.filter(pl.col("arm").is_in(DASHBOARD_ARMS))
    levels = {c: sorted(set(ev[c]) | set(scen[c])) for c in ("large", "category")}

    def x(frame):
        cat = [np.array([levels[c].index(v) for v in frame[c]], float) for c in ("large", "category")]
        return np.column_stack([*cat, *(frame[c].cast(pl.Float64).to_numpy() for c in P_FEATURES)])

    arms = sorted(DASHBOARD_ARMS)
    y = np.array([arms.index(a) for a in ev["arm"]])

    def clf():
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=20,
                                              l2_regularization=1, categorical_features=[0, 1], random_state=3)
    xe = x(ev)
    prop = np.zeros((ev.height, len(arms)))
    for tr, te in GroupKFold(5).split(xe, y, ev["item"].to_numpy()):
        model = clf().fit(xe[tr], y[tr])
        prop[np.ix_(te, model.classes_)] = model.predict_proba(xe[te])
    own = prop[np.arange(len(y)), y]
    full = clf().fit(xe, y)
    sp = full.predict_proba(x(scen))
    p_s = sp[np.arange(scen.height), [arms.index(a) for a in scen["arm"]]]
    scen_flag = scen.select("i", "item", "arm").with_columns(propensity=p_s,
                                                           in_support=p_s >= SUPPORT_MIN)
    summary = pl.DataFrame([{"arm": ARM_NAMES[a], "events": int((y == k).sum()),
                             "own_propensity_median": float(np.median(own[y == k])),
                             "events_below_floor_pct": 100 * float((own[y == k] < SUPPORT_MIN).mean()),
                             "scenario_out_of_support_pct": 100 * float((~scen_flag.filter(pl.col("arm") == a)["in_support"]).mean())}
                            for k, a in enumerate(arms)])
    events_prop = ev.select("id").with_columns(**{f"p_{a}": prop[:, k] for k, a in enumerate(arms)})
    return summary, scen_flag, events_prop


# ---------------------------------------------------------------- A4

def policy_frame(events, events_prop, months=range(6, 12)):
    """Test events (6~11월, cost known) and the (units, revenue) lift of every benefit from the month's model."""
    arms = sorted(DASHBOARD_ARMS)
    ev = events.filter(pl.col("arm").is_in(DASHBOARD_ARMS), pl.col("regular_cost").is_not_null(), pl.col("regular_cost") > 0)
    ev = ev.join(events_prop, on="id")
    tests, lifts, types = [], [], []
    for m in months:
        test = ev.filter(pl.col("month") == m)
        if not test.height:
            continue
        model = Effect(events.filter(pl.col("day") + 28 <= month_start(m)))
        preds = [model.predict(test.with_columns(arm=pl.lit(a))) for a in arms]
        tests.append(test)
        lifts.append(np.stack([p[MODEL] for p in preds], axis=1))
        types.append(np.stack([p["유형 평균"] for p in preds], axis=1))
    return pl.concat(tests), np.vstack(lifts), np.vstack(types)


def a4(events, events_prop, frame=None):
    arms = sorted(DASHBOARD_ARMS)
    test, lift, tlift = frame or policy_frame(events, events_prop)
    mhat, y_obs, _, _ = policy_arrays(test, lift)
    units_hat = test["pre28_units"].to_numpy()[:, None] * lift[:, :, 0]
    type_hat = policy_arrays(test, tlift)[0]
    a = np.array([arms.index(v) for v in test["arm"]])
    p_all = test.select([f"p_{x}" for x in arms]).to_numpy()
    p = np.clip(p_all[np.arange(len(a)), a], SUPPORT_MIN, 1)
    n = len(a)
    in_sup = p_all >= SUPPORT_MIN
    restricted = np.where(in_sup, mhat, -np.inf).argmax(axis=1)
    policies = {**{f"전부 {ARM_NAMES[x]}": np.full(n, k) for k, x in enumerate(arms)},
                "모델 이익 최대": mhat.argmax(axis=1), "모델 이익 최대(지원 범위 안)": restricted,
                "모델 판매량 최대": units_hat.argmax(axis=1), "유형 평균 이익 최대": type_hat.argmax(axis=1)}

    def values(choice, idx):
        hit = choice[idx] == a[idx]
        dm = mhat[idx, choice[idx]].mean()
        ipw = np.mean(hit / p[idx] * y_obs[idx])
        dr = np.mean(mhat[idx, choice[idx]] + hit / p[idx] * (y_obs[idx] - mhat[idx, a[idx]]))
        return dr, ipw, dm

    idx_all = np.arange(n)
    boots = [RNG.integers(0, n, n) for _ in range(2000)]
    md = np.array([y_obs[b].mean() for b in boots])          # logged MD policy: its value is just the observed mean
    out = [{"policy": "실제 MD 선택", "events": n, "dr_won": float(y_obs.mean()), "ipw_won": float(y_obs.mean()),
            "dm_won": float(mhat[idx_all, a].mean()), "dr_low": float(np.percentile(md, 2.5)),
            "dr_high": float(np.percentile(md, 97.5)), "vs_md_won": 0.0, "vs_md_low": 0.0, "vs_md_high": 0.0,
            "agree_with_md_pct": 100.0, "events_out_of_support_pct": 0.0,
            "chosen": ", ".join(f"{ARM_NAMES[arms[c]]} {100 * np.mean(a == c):.0f}%" for c in np.unique(a))}]
    for k, v in policies.items():
        dr, ipw, dm = values(v, idx_all)
        bd = np.array([values(v, b)[0] for b in boots])
        diff = bd - md
        out.append({"policy": k, "events": n, "dr_won": dr, "ipw_won": ipw, "dm_won": dm,
                    "dr_low": np.percentile(bd, 2.5), "dr_high": np.percentile(bd, 97.5),
                    "vs_md_won": dr - y_obs.mean(), "vs_md_low": np.percentile(diff, 2.5), "vs_md_high": np.percentile(diff, 97.5),
                    "agree_with_md_pct": 100 * float((v == a).mean()),
                    "events_out_of_support_pct": 100 * float((~in_sup[idx_all, v]).mean()),
                    "chosen": ", ".join(f"{ARM_NAMES[arms[c]]} {100 * np.mean(v == c):.0f}%" for c in np.unique(v))})
    calib = float(np.corrcoef(mhat[np.arange(n), a], y_obs)[0, 1])
    meta = {"events": n, "months": sorted(set(test["month"])), "logged_value_raw_mean": float(y_obs.mean()),
            "calibration_corr": calib, "min_propensity": float(p.min()), "clipped_pct": float(100 * np.mean(p <= .02))}
    return pl.DataFrame(out), meta


# ---------------------------------------------------------------- A5: A4 with a fuller objective

def a5(events, events_prop, frame, b=500):
    """Supplier share s of discount spend, 06 after-28 effects, and a spend budget equal to the MD total."""
    arms = sorted(DASHBOARD_ARMS)
    test, lift, _ = frame
    n = test.height
    cost, bu, br = (test[k].to_numpy()[:, None] for k in ("regular_cost", "pre28_units", "pre28_revenue"))
    base_hat, y_base, spend_a, spend_obs = policy_arrays(test, lift, share=0.0)     # regular cost, no supplier share yet
    a = np.array([arms.index(v) for v in test["arm"]])
    rows = np.arange(n)
    after = (pl.read_parquet(ROOT / "data/processed/causal_experiment/after_effects.parquet")
             .filter(pl.col("axis") == "전체", pl.col("period") == "after_28"))
    lift_after = {(r["arm"], r["outcome"]): r["lift_pct"] / 100 for r in after.iter_rows(named=True)}
    after_a = np.column_stack([br[:, 0] * lift_after.get((x, "revenue"), 0) - bu[:, 0] * lift_after.get((x, "units"), 0) * cost[:, 0]
                               for x in arms])
    p_all = test.select([f"p_{x}" for x in arms]).to_numpy()
    p = np.clip(p_all[rows, a], SUPPORT_MIN, 1)
    in_sup = p_all >= SUPPORT_MIN
    budget = spend_obs.sum()
    boots = [RNG.integers(0, n, n) for _ in range(b)]
    out = []
    for share in SHARES:
        share_a = supplier_shares(arms, share)[None, :]
        share_obs = supplier_shares(test["arm"].to_list(), share)
        for with_after in (False, True):
            mhat = base_hat + share_a * spend_a + (after_a if with_after else 0)
            y = y_base + share_obs * spend_obs + (after_a[rows, a] if with_after else 0)

            def dr(choice, idx):
                hit = choice[idx] == a[idx]
                return np.mean(mhat[idx, choice[idx]] + hit / p[idx] * (y[idx] - mhat[idx, a[idx]]))

            def choose(lam):
                return np.where(in_sup, mhat - lam * spend_a, -np.inf).argmax(axis=1)

            lo, hi = 0.0, 10.0
            if spend_a[rows, choose(0.0)].sum() > budget:
                for _ in range(40):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if spend_a[rows, choose(mid)].sum() > budget else (lo, mid)
                lam = hi
            else:
                lam = 0.0
            md = np.array([y[i].mean() for i in boots])
            policies = {"전부 2+1": np.full(n, arms.index("gift_2p1")), "모델(범위 안)": choose(0.0),
                        "모델(범위 안, 예산 = MD 총 혜택액)": choose(lam)}
            out.append({"share_basis": share_label(share), "supplier_share": share, "after_effect": with_after, "policy": "실제 MD 선택",
                        "value_won": float(y.mean()), "vs_md_won": 0.0, "vs_md_low": 0.0, "vs_md_high": 0.0,
                        "spend_vs_md_pct": 100.0, "share_1p1_pct": 100 * float(np.mean(a == arms.index("gift_1p1")))})
            for name, c in policies.items():
                diff = np.array([dr(c, i) for i in boots]) - md
                out.append({"share_basis": share_label(share), "supplier_share": share, "after_effect": with_after, "policy": name,
                            "value_won": float(dr(c, rows)), "vs_md_won": float(dr(c, rows) - y.mean()),
                            "vs_md_low": float(np.percentile(diff, 2.5)), "vs_md_high": float(np.percentile(diff, 97.5)),
                            "spend_vs_md_pct": 100 * float(spend_a[rows, c].sum() / budget),
                            "share_1p1_pct": 100 * float(np.mean(c == arms.index("gift_1p1")))})
    return pl.DataFrame(out, schema_overrides={"supplier_share": pl.Float64})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = pl.read_parquet(DATA / "events.parquet")
    scen = pl.read_parquet(DATA / "scenario.parquet")
    s3, flag3, prop3 = a3(events, scen)
    items, s1, o1 = a1(events, scen, flag3)
    t2, persistence, pairs = a2(events)
    frame4 = policy_frame(events, prop3)
    t4, meta4 = a4(events, prop3, frame4)
    t5 = a5(events, prop3, frame4)
    files = {"a1_items": items, "a1_by_best": s1, "a1_overall": o1, "a2_swap_validation": t2, "a2_pairs": pairs,
             "a3_support": s3, "a3_scenario_flags": flag3, "a4_policy_value": t4, "a5_policy_objective": t5}
    for name, frame in files.items():
        frame.write_parquet(OUT / f"{name}.parquet")
    (OUT / "meta.json").write_text(json.dumps({"model": MODEL, "a2_persistence": persistence, "a4": meta4,
                                               "support_min": SUPPORT_MIN, "supplier_shares": ARM_SHARES,
                                               "supplier_share_default": DEFAULT_SHARE},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    with pl.Config(tbl_rows=40, tbl_cols=16, tbl_width_chars=230, float_precision=3, fmt_str_lengths=60):
        for name in ("a1_overall", "a1_by_best", "a2_swap_validation", "a3_support", "a4_policy_value", "a5_policy_objective"):
            print(f"\n== {name}\n{files[name]}")
        print("\nmeta", json.dumps(json.loads((OUT / "meta.json").read_text(encoding="utf-8")), ensure_ascii=False))


if __name__ == "__main__":
    main()
