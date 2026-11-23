"""Export notebook-08 predictions as dashboard/model-data.js (compact arrays keyed by SKU)."""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.causal_experiment import START
from src.causal_model import DASHBOARD_ARMS


def _r(x, digits=0):
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def influence(root):
    """{benefit: sensitive to a few items?, share of the top five items, largest change from leaving one out}
    from the 07 notebook (src/proxy_estimates.py influence_summary)."""
    path = Path(root) / "data/processed/proxy_experiments/influence.parquet"
    if not path.exists():
        return {}
    return {r["arm"]: {"sensitive": bool(r["sensitive"]), "top5_share_pct": _r(r["top5_share_pct"], 1),
                       "max_change_pct": _r(r["max_relative_change_pct"], 1), "events": int(r["events"]),
                       "items": int(r["items"])}
            for r in pl.read_parquet(path).iter_rows(named=True)}


def build(root, names, panel_values, index):
    d = Path(root) / "data/processed/causal_model"
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    scen = pl.read_parquet(d / "scenario.parquet")
    hist = pl.read_parquet(d / "history.parquet")
    checks = Path(root) / "data/processed/decision_checks"     # tools/decision_checks.py (A1, A3)
    in_range = {(r["item"], r["arm"]): r["in_support"]
                for r in pl.read_parquet(checks / "a3_scenario_flags.parquet").iter_rows(named=True)}
    decision = {r["item"]: [r["best"], r["second"], _r(r["p_best"], 3), _r(r["gap_low"]), _r(r["gap_high"]),
                            int(r["candidates"])]
                for r in pl.read_parquet(checks / "a1_items.parquet").filter(pl.col("scope") == "지원 범위 안").iter_rows(named=True)}
    decision_day = (pl.Series([meta["decision_day"]]).str.to_date()[0] - START).days
    items = []
    for (item,), g in scen.sort("item").group_by("item", maintain_order=True):
        r = g.row(0, named=True)
        i = index[item]
        weeks = panel_values[i, decision_day - 28:decision_day, 0].reshape(4, 7).sum(axis=1)
        by_arm = {row["arm"]: row for row in g.iter_rows(named=True)}
        items.append({
            "id": item, "name": names.get(item, item), "category": r["category"], "large": r["large"],
            "base": [_r(r["base_units"]), _r(r["base_revenue"])], "price": _r(r["price"]),
            "cost": _r(r["unit_cost"]), "costSource": r["cost_source"], "weeks": [_r(w) for w in weeks],
            # per arm: units, revenue, p10, p80, p90, support code
            "arms": [[_r(a["units"]), _r(a["revenue"]), _r(a["units_p10"]), _r(a["units_p80"]), _r(a["units_p90"]),
                      ["모델 예측", "대분류 사례 없음", "근거 부족"].index(a["support"])]
                     for a in (by_arm[x] for x in DASHBOARD_ARMS)],
            # A3: 1 if the benefit has comparable past cases (propensity ≥ 2%), per DASHBOARD_ARMS
            "range": [int(in_range.get((item, x), False)) for x in DASHBOARD_ARMS],
            # A1 within range: best, second, P(best stays best), gap 95% low/high, candidates (None if no cost)
            "decision": decision.get(item),
        })
    keep = set(scen["item"])
    history = {}
    for r in hist.filter(pl.col("item").is_in(list(keep))).sort("day").iter_rows(named=True):
        history.setdefault(r["item"], []).append([
            (START + timedelta(days=r["day"])).isoformat(), r["arm"], _r(r["actual_units"]), _r(r["cf_units"]),
            _r(r["pred_units"])])
    by_arm = pl.read_parquet(d / "rolling_by_arm.parquet")
    by_month = pl.read_parquet(d / "rolling_by_month.parquet")
    coverage = pl.read_parquet(d / "coverage.parquet")
    trained = pl.read_parquet(d / "events.parquet").filter(pl.col("day") + 28 <= decision_day)
    did = {a: [_r(100 * (u - 1), 1), _r(100 * (r - 1), 1)] for a, u, r in trained.group_by("arm").agg(
        pl.col("actual_units").sum() / pl.col("cf_units").sum(),
        pl.col("actual_revenue").sum() / pl.col("cf_revenue").sum()).iter_rows()}
    return {
        "didLift": did,
        "influence": influence(root),
        "arms": DASHBOARD_ARMS, "meta": meta, "items": items, "history": history,
        "validation": {
            "byArm": by_arm.select("arm", "events", "wape_units", "wape_revenue").to_dicts(),
            "byMonth": by_month.select("month", "model", "events", "wape_units").to_dicts(),
            "coverage": coverage.to_dicts(),
        },
    }


def write(root, payload):
    out = Path(root) / "dashboard/md-promo-site/dist/model-data.js"
    out.write_text("window.MODEL_DATA = " + json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                                       separators=(",", ":")) + ";\n", encoding="utf-8")
    return out.stat().st_size
