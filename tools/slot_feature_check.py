"""Does the pre-onset purchase-time mix improve the 08 stage-2 model? Same folds, same baseline.

Run: .venv/Scripts/python.exe tools/slot_feature_check.py   (writes data/processed/causal_model/slot_*.parquet)
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import estimate  # noqa: E402
from src.causal_model import (NUMERIC, SLOT_FEATURES, SLOTS, event_table, rolling_validation,  # noqa: E402
                              slot_panel, slot_shares, wape_table)
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.pos_extended_panel import build_extended_panel  # noqa: E402
from src.proxy_experiments import PROXY_ARMS, build_design, event_attributes  # noqa: E402

UNIT_SHARES = [c for c in SLOT_FEATURES if c.startswith("slot_u")]
FEATURE_SETS = {"": NUMERIC, " + 시간대 수량": NUMERIC + UNIT_SHARES, " + 시간대 수량·영수증": NUMERIC + SLOT_FEATURES}


def main():
    out = ROOT / "data/processed/causal_model"
    paths, _ = build_pos_panel(ROOT)
    ext_paths, _ = build_extended_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    items, promo, design, _ = build_design(ROOT, paths, config)
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    attrs, _ = event_attributes(design, promo, matches)
    from src.unit_basis import recorded_free_units
    free = recorded_free_units(ROOT, promo, matches, dict(zip(attrs["id"], attrs["settle"])))     # paid units, as in 08
    events = event_table(design, estimate(design.panel, matches, design.category, n_boot=0), attrs, free=free)

    slots = slot_panel(ext_paths, items)
    # Same store scope as the 08 panel: slot units must add back to its daily units wherever 08 is observed.
    known = np.isfinite(design.panel.values[:, :, 0])
    gap = np.abs(slots[:, :, :, 0].sum(axis=2)[known] - design.panel.values[:, :, 0][known]).max()
    assert gap < 1e-6, f"slot panel differs from the 08 panel by {gap}"
    events = pl.concat([events, slot_shares(slots, zip(events["i"], events["day"]))], how="horizontal")
    missing = events.select(pl.col(SLOT_FEATURES[0]).is_null().mean()).item()
    print(f"events {events.height:,}; slot units reconcile to 08 panel (max gap {gap:.1e}); "
          f"no pre-28 sales share {100 * missing:.1f}%")
    print(events.group_by("arm").agg(n=pl.len(), **{SLOTS[s]: pl.col(f"slot_u{s}").mean() * 100 for s in range(4)})
          .sort("arm"))

    _, preds = rolling_validation(design, events, feature_sets=FEATURE_SETS)
    preds = preds.filter(pl.col("baseline_model") == "직전 28일")
    overall = wape_table(preds).sort("effect_model")
    by_month = wape_table(preds, by=["month"]).sort("effect_model", "month")
    by_arm = wape_table(preds, by=["arm"]).sort("effect_model", "arm")
    for name, frame in {"slot_events": events.select("id", *SLOT_FEATURES), "slot_rolling_wape": overall,
                        "slot_rolling_by_month": by_month, "slot_rolling_by_arm": by_arm}.items():
        frame.write_parquet(out / f"{name}.parquet")
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=160):
        print(overall.select("effect_model", "events", "wape_units", "wape_revenue", "effect_mae"))
        main_models = ["GBM 축소" + s for s in FEATURE_SETS]
        print(by_month.filter(pl.col("effect_model").is_in(main_models))
              .pivot("effect_model", index="month", values="wape_units").sort("month"))


if __name__ == "__main__":
    main()
