"""Model upgrade candidates from docs/실험결과_기록.md §10, on the 08 rolling folds (3–11월).

4b carryover features (days since last promotion, previous promotion was 1+1) in stage 2.
4a same-benefit repeat anchoring: scale the prediction by exp(λ × last same-benefit residual of the SKU),
   using only residuals of events whose 28 days ended before the forecast month (λ = 0.24 from A2, and 0.5).

Run: .venv/Scripts/python.exe tools/model_upgrade_check.py   (writes data/processed/model_upgrade/*.parquet)
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import estimate  # noqa: E402
from src.causal_model import CARRY, NUMERIC, event_table, month_start, rolling_validation, wape_table  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import PROXY_ARMS, build_design, event_attributes  # noqa: E402
from src.unit_basis import recorded_free_units  # noqa: E402

OUT = ROOT / "data/processed/model_upgrade"
CHOSEN = json.loads((ROOT / "data/processed/causal_model/meta.json").read_text(encoding="utf-8"))["best"]["effect_model"]


def anchored(preds, events, lam):
    """Multiply each prediction by exp(λ·r), r = log((actual+1)/(pred+1)) of the SKU's last finished same-benefit event."""
    p = preds.join(events.select("id", "item", "day"), on="id").sort("item", "day")
    rows = p.to_dicts()
    last = {}                                   # (item, arm) -> list of (finish day, residual)
    out = []
    for r in rows:
        start = month_start(r["month"])
        prior = [res for finish, res in last.get((r["item"], r["arm"]), []) if finish <= start]
        adj = r["pred_units"] * np.exp(lam * prior[-1]) if prior else r["pred_units"]
        out.append(adj)
        last.setdefault((r["item"], r["arm"]), []).append(
            (r["day"] + 28, float(np.log((r["actual_units"] + 1) / (r["pred_units"] + 1)))))
    return p.with_columns(pred_units=pl.Series(out), effect_model=pl.lit(f"{CHOSEN} + 반복 잔차 λ={lam}"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, promo, design, _ = build_design(ROOT, paths, config)
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    attrs, _ = event_attributes(design, promo, matches)
    free = recorded_free_units(ROOT, promo, matches, dict(zip(attrs["id"], attrs["settle"])))     # paid units, as in 08
    events = event_table(design, estimate(design.panel, matches, design.category, n_boot=0), attrs, free=free)
    old = pl.read_parquet(ROOT / "data/processed/causal_model/events.parquet")
    assert (events.height == old.height and np.allclose(events["cf_units"], old["cf_units"])
            and np.allclose(events["actual_units"], old["actual_units"])), "08 event table changed"
    print(events.select(pl.col(CARRY).is_null().mean()))

    _, preds = rolling_validation(design, events, feature_sets={"": NUMERIC, " + 이월": NUMERIC + CARRY})
    preds = preds.filter(pl.col("baseline_model") == "직전 28일")
    base = preds.filter(pl.col("effect_model") == CHOSEN)
    repeat_ids = set(anchored(base, events, 0).join(events.select("id"), on="id")["id"])  # all ids
    extra = [anchored(base, events, lam) for lam in (0.24, 0.5)]
    allp = pl.concat([preds, *[e.select(preds.columns) for e in extra]])
    overall = wape_table(allp).sort("effect_model")
    by_month = wape_table(allp.filter(pl.col("effect_model").str.starts_with(CHOSEN)), by=["month"]).sort("effect_model", "month")
    # events where anchoring can act: a finished same-benefit event of the SKU exists
    act = extra[0].join(base.select("id", base_pred="pred_units"), on="id").filter(pl.col("pred_units") != pl.col("base_pred"))
    sub = wape_table(allp.filter(pl.col("id").is_in(act["id"].implode()), pl.col("effect_model").str.starts_with(CHOSEN)))
    for name, frame in {"wape_overall": overall, "wape_by_month": by_month, "wape_anchor_subset": sub}.items():
        frame.write_parquet(OUT / f"{name}.parquet")
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=200, float_precision=2):
        print(overall.select("effect_model", "events", "wape_units", "wape_revenue", "effect_mae"))
        print(f"anchoring acts on {act.height} of {base.height} events")
        print(sub.select("effect_model", "events", "wape_units", "wape_revenue"))
        print(by_month.pivot("effect_model", index="month", values="wape_units").sort("month"))
    assert len(repeat_ids) == base.height


if __name__ == "__main__":
    main()
