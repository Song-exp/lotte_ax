"""Balance, supported benefit comparisons, and temporal validation for notebook 06."""

from itertools import combinations

import numpy as np
import polars as pl
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.causal_experiment import (
    ARMS, DAYS, FEATURES, HOLDOUT_STOP, MAIN_ARMS, OUTCOMES, TRAIN_STOP,
    event_context, grouped_indices, summarize,
)


REASONS = [
    "관측창 경계", "혼합·기타 유형", "행사 길이·종료 후 재행사", "직전 무행사 기간 부족",
    "위약 창의 실제 행사", "상품 중분류 미상", "필수 결과 관측 누락", "사전 판매주 80% 미달",
    "사전 4주 연속 판매 미달", "사전 주평균 10개 미달", "기저 행사 상태·조건 변경",
    "동일 범위 무행사 대조군 없음", "사전 판매 규모 겹침 부족",
]


def sample_flow(audit):
    rows = []
    for (arm,), values in audit.group_by("arm"):
        remain = values.height
        rows.append({"arm": arm, "step": 0, "rule": "전체 블록", "excluded": 0, "remaining": remain})
        for i, reason in enumerate(REASONS, 1):
            excluded = values.filter(pl.col("reason") == reason).height
            remain -= excluded
            rows.append({"arm": arm, "step": i, "rule": reason, "excluded": excluded, "remaining": remain})
        assert remain == values.filter(pl.col("reason") == "사용").height
    return pl.DataFrame(rows).sort("arm", "step")


def balance_report(design, matches):
    rows = []
    for arm in ARMS:
        kept = [r for r in matches if r["arm"] == arm]
        if not kept:
            continue
        for j, feature in enumerate(FEATURES):
            item_values, weighted, unweighted = [], [], []
            for r in kept:
                x = design.pre(r["day"])[5][:, j]
                controls = x[r["controls"]]
                valid = np.isfinite(controls)
                if np.isfinite(x[r["i"]]) and valid.any():
                    item_values.append(x[r["i"]])
                    weighted.append(np.average(controls[valid], weights=r["weights"][valid]))
                    unweighted.append(controls[valid].mean())
            scale = np.sqrt((np.var(item_values) + np.var(unweighted)) / 2) if item_values else 0
            rows.append({"arm": arm, "feature": feature, "events": len(item_values),
                         "before": float((np.mean(item_values) - np.mean(unweighted)) / scale) if scale else None,
                         "after": float((np.mean(item_values) - np.mean(weighted)) / scale) if scale else None})
    return pl.DataFrame(rows)


def pretrend_tests(effects):
    rows = []
    for (arm, _, _), indices in grouped_indices(effects.events).items():
        idx = np.asarray(indices)
        matched = [effects.events[i] for i in idx]
        sku = [r["i"] for r in matched]
        categories = {r["category"] for r in matched}
        use_category = len(categories) >= 10
        boot = effects.boot_category if use_category else effects.boot_sku
        weights = effects.draws_category if use_category else effects.draws_sku
        paths = boot[idx, :, :3].sum(axis=0) / weights[sku].sum(axis=0)[:, None, None]
        for j, outcome in enumerate(OUTCOMES):
            points = effects.point[idx, :3, j].mean(axis=0)
            cov = np.cov(paths[:, :, j], rowvar=False)
            rank = np.linalg.matrix_rank(cov)
            test = float(chi2.sf(points @ np.linalg.pinv(cov) @ points, rank)) if rank else None
            rows.append({"arm": arm, "outcome": outcome, "events": len(idx),
                         "treated_skus": len(set(sku)), "cluster": "중분류" if use_category else "SKU",
                         "joint_pretrend_p": test if len(set(sku)) >= 5 else None})
    return pl.DataFrame(rows)


def supported_contrasts(effects, bands):
    """Compare arm-specific estimates standardized to jointly represented situations."""
    groups = {}
    for i, r in enumerate(effects.events):
        if r["arm"] not in MAIN_ARMS:
            continue
        context = event_context(r, bands)
        if context["정상가"] == "미상":
            continue
        key = (r["day"], r["category"], context["기준 판매 규모"], context["정상가"])
        groups.setdefault(key, {}).setdefault(r["arm"], []).append(i)
    first_28 = effects.point[:, 4:8].sum(axis=1)
    rows = []
    for a, b in combinations(MAIN_ARMS, 2):
        support = [(g[a], g[b]) for g in groups.values() if a in g and b in g]
        if support:
            weights = [min(len(left), len(right)) for left, right in support]
            diffs = np.vstack([first_28[left].mean(axis=0) - first_28[right].mean(axis=0)
                               for left, right in support])
            average = np.average(diffs, axis=0, weights=weights)
        else:
            average = [None, None]
        for outcome, diff in zip(OUTCOMES, average):
            rows.append({"arm_a": a, "arm_b": b, "outcome": outcome, "common_cells": len(support),
                         "events_a": sum(len(left) for left, _ in support),
                         "events_b": sum(len(right) for _, right in support),
                         "standardized_gap": float(diff) if len(support) >= 5 else None})
    return pl.DataFrame(rows)


def first_onset_dr(design, matches):
    """DR change-score checks with first observed onsets and untreated controls."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    no_early = ~design.programs.any_promo
    y = design.panel.values
    rows = []
    for arm in MAIN_ARMS:
        stacks = {}
        for r in matches:
            i, day = r["i"], r["day"]
            if r["arm"] == arm and no_early[i, :day].all():
                t, c = stacks.setdefault((day, r["category"]), (set(), set()))
                t.add(i)
                c.update(j for j in r["controls"] if no_early[j, :day].all())
        frames = []
        for (day, category), (treated, controls) in sorted(stacks.items()):
            if not controls:
                continue
            sku = sorted(treated) + sorted(controls)
            feature = design.pre(day)[5][sku]
            changes = y[sku, day:day + 28].sum(axis=1) - 4 * y[sku, day - 7:day].sum(axis=1)
            for j, item in enumerate(sku):
                frames.append((day, category, item, j < len(treated), feature[j], changes[j]))
        if not frames:
            continue
        unique_items = {f[2] for f in frames}
        if len(unique_items) < 5:
            continue
        numeric = np.vstack([np.r_[f[4], f[0]] for f in frames])
        x = np.column_stack([numeric.astype(object), [f[1] for f in frames]])
        treatment = np.array([f[3] for f in frames])
        item = np.array([f[2] for f in frames])
        changes = np.vstack([f[5] for f in frames])
        m0, prop = np.full_like(changes, np.nan), np.full(len(x), np.nan)

        def encoder():
            return ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(add_indicator=True), StandardScaler()), list(range(5))),
                ("category", OneHotEncoder(handle_unknown="ignore"), [5]),
            ])

        with threadpool_limits(limits=4):
            for train, test in GroupKFold(5).split(x, treatment, item):
                if not treatment[train].any() or treatment[train].all():
                    continue
                trainer = make_pipeline(encoder(), LogisticRegression(max_iter=500))
                prop[test] = trainer.fit(x[train], treatment[train]).predict_proba(x[test])[:, 1]
                c = train[~treatment[train]]
                fit = make_pipeline(encoder(), Ridge(alpha=20))
                m0[test] = fit.fit(x[c], changes[c]).predict(x[test])
        kept = np.isfinite(prop) & np.isfinite(m0).all(axis=1) & (prop >= .02) & (prop <= .98)
        residual = changes - m0
        groups = {}
        for j, (day, category, *_rest) in enumerate(frames):
            if kept[j]:
                groups.setdefault((day, category), []).append(j)
        values, counts = [], []
        for idx in groups.values():
            idx = np.asarray(idx)
            t, c = idx[treatment[idx]], idx[~treatment[idx]]
            if len(t) and len(c):
                w = prop[c] / (1 - prop[c])
                values.append(residual[t].mean(axis=0) - np.average(residual[c], axis=0, weights=w))
                counts.append(len(t))
        result = np.average(values, axis=0, weights=counts) if counts else [None, None]
        for outcome, effect in zip(OUTCOMES, result):
            rows.append({"arm": arm, "outcome": outcome, "first_onsets_in_diagnostic": int(treatment.sum()),
                         "onsets_used": sum(counts), "same_day_category_cells": len(counts), "effect": effect})
    return pl.DataFrame(rows)


def _forecast_features(design, day, categories):
    y = design.panel.values[:, day - 28:day]
    weeks = y.reshape(len(y), 4, 7, len(OUTCOMES)).sum(axis=2)
    angles = day * (2 * np.pi / DAYS)
    x = np.column_stack([
        weeks.reshape(len(y), -1), design.pre(day)[5],
        categories, np.full(len(y), np.sin(angles)), np.full(len(y), np.cos(angles)),
    ])
    return x, weeks.sum(axis=1)


def _training_frame(design, day, categories):
    program = design.programs.any_promo
    units = design.panel.values
    features, naive = _forecast_features(design, day, categories)
    known = np.isfinite(units[:, day - 28:day + 28]).all(axis=(1, 2))
    no_promo = ~program[:, day - 28:day + 28].any(axis=1)
    included = known & no_promo & (naive[:, 0] > 0)
    return included, features, naive, units[:, day:day + 28].sum(axis=1)


def _wape(rows):
    errors = np.array([r["error"] for r in rows])
    actual = np.abs([r["actual"] for r in rows]).sum()
    return {"windows": len(rows), "mae": float(np.abs(errors).mean()),
            "wape_pct": float(100 * np.abs(errors).sum() / actual) if actual else None,
            "mean_error": float(errors.mean())}


def _validation_report(rows, *, by_arm=False):
    groups = {}
    for r in rows:
        for arm in [r["arm"], "전체"] if by_arm else ["전체"]:
            groups.setdefault((arm, r["outcome"], r["model"]), []).append(r)
    return pl.DataFrame([{"arm": arm, "outcome": outcome, "model": model, **_wape(g)}
                         for (arm, outcome, model), g in sorted(groups.items())])


def validate_time(design, train_effects, held_matches, bands):
    """Evaluate forecasts before any pooled estimate is supplied to this function."""
    _, category_id = np.unique(design.category, return_inverse=True)
    x, y = [], []
    for day in range(28, TRAIN_STOP - 27, 7):
        eligible, frame, _, target = _training_frame(design, day, category_id)
        x.append(frame[eligible])
        y.append(target[eligible])
    train_x, train_y = np.vstack(x), np.vstack(y)
    models = []
    with threadpool_limits(limits=4):
        for k in range(len(OUTCOMES)):
            model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=140,
                                                 max_leaf_nodes=23, l2_regularization=4, random_state=17)
            models.append(model.fit(train_x, train_y[:, k]))

    def forecasts(frame):
        with threadpool_limits(limits=4):
            return np.column_stack([model.predict(frame) for model in models])

    baseline_rows = []
    for day in range(TRAIN_STOP, HOLDOUT_STOP, 7):
        ok, frame, naive, actual = _training_frame(design, day, category_id)
        pred = forecasts(frame[ok])
        for matrix, method in [(naive[ok], "직전 28일"), (pred, "무행사 예측모형")]:
            for k, outcome in enumerate(OUTCOMES):
                baseline_rows.extend(
                    {"model": method, "outcome": outcome, "actual": y, "error": p - y}
                    for p, y in zip(matrix[:, k], actual[ok, k])
                )
    train_table = summarize(train_effects, grouped_indices(train_effects.events, bands),
                            period_names=["first_28"])
    lifts = {(r["arm"], r["axis"], r["context"], r["outcome"]): r["lift_pct"] / 100
             for r in train_table.filter(pl.col("lift_pct").is_not_null()).iter_rows(named=True)}
    holdout = [r for r in held_matches if TRAIN_STOP <= r["day"] < HOLDOUT_STOP and r["arm"] in MAIN_ARMS]
    features = {t: _forecast_features(design, t, category_id)[0] for t in {r["day"] for r in holdout}}
    x = np.vstack([features[r["day"]][r["i"]] for r in holdout])
    preds = forecasts(x)
    errors, source_rows = [], []
    for r, baseline in zip(holdout, preds):
        day, i, arm = r["day"], r["i"], r["arm"]
        actual = design.panel.values[i, day:day + 28].sum(axis=0)
        context = event_context(r, bands)
        for k, outcome in enumerate(OUTCOMES):
            fallback = lifts.get((arm, "전체", "전체", outcome))
            if fallback is None:
                continue
            lift, tier = fallback, "유형 평균"
            for axis in ["중분류 × 기준 판매", "중분류", "기준 판매 규모"]:
                local = lifts.get((arm, axis, context[axis], outcome))
                if local is not None:
                    lift, tier = local, axis
                    break
            source_rows.append({"arm": arm, "outcome": outcome, "tier": tier})
            for method, forecast in [("무행사만", baseline[k]), ("유형 평균", baseline[k] * (1 + fallback)),
                                     ("상황별", baseline[k] * (1 + lift))]:
                errors.append({"arm": arm, "outcome": outcome, "model": method,
                               "actual": actual[k], "error": forecast - actual[k]})
    return (_validation_report(baseline_rows), _validation_report(errors, by_arm=True),
            pl.DataFrame(source_rows).group_by("arm", "outcome", "tier").len().sort("arm", "outcome", "tier"),
            {"train_windows": len(train_x), "holdout_events": len(holdout)})


def profit_scenario(effects):
    """Cost sensitivity using explicit assumptions, with no invented settlement data."""
    eligible = effects.filter(pl.col("supported"), pl.col("axis") == "전체",
                              pl.col("period") == "first_28", pl.col("arm") != "pay")
    units = eligible.filter(pl.col("outcome") == "units").select(
        "arm", "events", units_effect=pl.col("effect"), baseline_units=pl.col("baseline"))
    revenue = eligible.filter(pl.col("outcome") == "revenue").select(
        "arm", revenue_effect=pl.col("effect"), baseline_revenue=pl.col("baseline"))
    joined = units.join(revenue, on="arm")
    assumptions = pl.DataFrame({"cost_share": [.60, .75, .90]})
    return (joined.join(assumptions, how="cross")
            .with_columns(assumed_unit_cost=pl.col("baseline_revenue") / pl.col("baseline_units") * pl.col("cost_share"))
            .with_columns(scenario_gain=pl.col("revenue_effect") - pl.col("units_effect") * pl.col("assumed_unit_cost"))
            .sort("arm", "cost_share"))
