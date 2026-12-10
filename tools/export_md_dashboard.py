"""Export aggregates and selected matching examples for the MD dashboard."""

import json
import math
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import START, read_daily  # noqa: E402
from src.causal_pos_panel import input_stamp  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
import model_payload  # noqa: E402
import proxy_cards  # noqa: E402


def pretrend_sensitivity():
    """B7 by benefit and outcome: how large a parallel-trend violation (in units of the largest pre-period change)
    it takes to overturn the effect. Lets a reader of the payload say "signal, but robust" (M̄ ≥ 1) instead of
    holding back every benefit that shows a pre-trend. Measured on the 07 design (all stores)."""
    path = ROOT / "data/processed/method_checks/b7_pretrend_sensitivity.parquet"
    if not path.exists():
        return []
    from src.proxy_experiments import ARM_NAMES
    code = {name: arm for arm, name in ARM_NAMES.items()}
    rows = []
    for r in pl.read_parquet(path).iter_rows(named=True):
        m = r["breakdown_Mbar"]
        m = float(m) if m is not None and math.isfinite(m) else None
        rows.append({"arm": code.get(r["arm"], r["arm"]), "outcome": r["outcome"], "events": r["events"],
                     "lift_pct": r["lift_pct"], "linear_adjusted_lift_pct": r["linear_adjusted_lift_pct"],
                     "breakdown_Mbar": m, "sensitive": None if m is None else m < 1})
    return rows


def export():
    cache = ROOT / "data/processed/causal_experiment"
    audit = pl.read_parquet(cache / "control_matches.parquet").filter(pl.col("layer") == "A")
    lookup = pl.read_parquet(cache / "effect_lookup.parquet")
    source = json.loads((cache / "pos_manifest.json").read_text(encoding="utf-8"))
    raw, = (ROOT / "data/raw_convenience").glob("pos_data*.parquet")
    if any(source["input"][key] != value for key, value in input_stamp(raw).items()):
        raise ValueError("Refresh the analysis before exporting results for this POS snapshot.")
    if audit.filter(
        (pl.col("treated_large_category") != pl.col("control_large_category"))
        | (pl.col("treated_category") == pl.col("control_category"))
    ).height:
        raise ValueError("The dashboard expects controls from the same major and a different middle category.")

    paths = sorted(cache.glob("pos_q*.parquet"))
    items = (
        pl.scan_parquet(paths).filter("valid_item").select("item").unique().collect()
        .sort("item").with_row_index("i")
    )
    index = dict(items.select("item", "i").iter_rows())
    panel = read_daily(paths, items, include_unclassified=False)
    names = dict(
        pl.read_csv(ROOT / "data/raw_convenience/B4_ITEM_DV_INFO.csv", infer_schema_length=0)
        .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6), name=pl.col("ITEM_NM"))
        .group_by("item").agg(pl.col("name").drop_nulls().sort().first()).iter_rows()
    )

    examples = []
    for event in ("S7702", "S204"):
        records = audit.filter(pl.col("event") == event).sort("weight", descending=True)
        r = records.row(0, named=True)
        day = (r["start"] - START).days
        treated = panel.values[index[r["treated_sku"]]]
        controls = panel.values[[index[item] for item in records["control_sku"]]]
        weights = records["weight"].to_numpy()
        actual = treated[day:day + 28].sum(axis=0)
        control_change = controls[:, day:day + 28].sum(axis=1) - 4 * controls[:, day - 7:day].sum(axis=1)
        baseline = 4 * treated[day - 7:day].sum(axis=0) + weights @ control_change
        examples.append({
            "arm": r["arm"], "start": r["start"].isoformat(), "major": r["treated_large_category"],
            "category": r["treated_category"], "name": names[r["treated_sku"]],
            "count": records.height, "actual": actual.tolist(), "baseline": baseline.tolist(),
            "effect": (actual - baseline).tolist(),
            "controls": [
                {"name": names[c["control_sku"]], "category": c["control_category"], "weight": c["weight"]}
                for c in records.head(5).iter_rows(named=True)
            ],
        })
    holdout = pl.read_parquet(cache / "holdout_effects.parquet").filter(pl.col("arm") == "전체")
    totals = lookup.filter(pl.col("axis") == "전체", pl.col("outcome") == "units")
    assert totals["events"].sum() == audit["event"].n_unique()
    payload = {
        "summary": {
            "events": audit["event"].n_unique(),
            "stores": sum(row["len"] for row in source["store_bands"]),
            "holdout": holdout["windows"][0],
        },
        "effects": lookup.to_dicts(),
        "holdout": holdout.to_dicts(),
        "sensitivity": pl.read_parquet(cache / "paired_control_sensitivity.parquet").to_dicts(),
        "examples": examples,
        "pretrend_sensitivity": pretrend_sensitivity(),
        # benefits whose overall lift moves by more than a fifth when one item is left out (07 notebook)
        "influence": model_payload.influence(ROOT),
        "proxy": proxy_cards.build(ROOT),
    }
    out = ROOT / "dashboard/md-promo-site/dist/analysis-data.js"
    out.write_text("window.PROMO_DATA = " + json.dumps(payload, ensure_ascii=False, allow_nan=False) + ";\n",
                   encoding="utf-8")
    print(f"Exported {lookup.height:,} aggregate results and {len(examples)} matching examples.")
    full_panel = read_daily(paths, items, include_unclassified=True)
    size = model_payload.write(ROOT, model_payload.build(ROOT, names, full_panel.values, index))
    print(f"Exported model predictions ({size / 1e6:.1f} MB).")


if __name__ == "__main__":
    export()
