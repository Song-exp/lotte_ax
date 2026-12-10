"""Experiment setup report for notebook 07: sample sizes and representative treated vs control."""

import json
from datetime import timedelta
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import (HOLDOUT_STOP, MAIN_ARMS, START, TRAIN_STOP, read_daily)  # noqa: E402
from src.causal_experiment_checks import _training_frame  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.pos_extended_panel import build_extended_panel  # noqa: E402
from src.proxy_estimates import item_first_last  # noqa: E402
from src.proxy_experiments import (PROXY_ARMS, PROXY_AXES, build_design, category_total_panel,  # noqa: E402
                                   day_mask_panel, event_attributes, representative, zero_fill)



def groups(matches, attrs, column):
    frame = pl.DataFrame({"id": [r["id"] for r in matches], "item": [r["item"] for r in matches]}).join(
        attrs.select("id", "arm", column), on="id")
    return (frame.group_by("arm", column).agg(events=pl.len(), treated_skus=pl.col("item").n_unique())
            .sort("arm", column).to_dicts())


def main():
    paths, manifest = build_pos_panel(ROOT)
    ext_paths, ext = build_extended_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    items, promo, design, _ = build_design(ROOT, paths, config)
    codes = items["item"].to_list()
    names = dict(pl.read_csv(ROOT / "data/raw_convenience/B4_ITEM_DV_INFO.csv", infer_schema_length=0)
                 .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6), name=pl.col("ITEM_NM"))
                 .group_by("item").agg(pl.col("name").drop_nulls().sort().first()).iter_rows())
    rule = {"control_scope": "other_category", "profile_matching": True}
    matches, audit = design.matches(arm_set=PROXY_ARMS, **rule)
    attrs, rival_cuts = event_attributes(design, promo, matches)
    by_id = {r["id"]: r for r in matches}
    report = {
        "scope": {"pos_rows": manifest["raw"]["rows"], "stores": manifest["raw"]["stores"], "skus": items.height,
                  "online_linked_rows": sum(q["online_rows"] for q in ext["quarterly"]), "b3_keys": ext["b3_keys"]},
        "flow": audit.group_by("arm", "reason").len().sort("arm", "reason").to_dicts(),
        "used": audit.filter(pl.col("reason") == "사용").group_by("arm").len().sort("arm").to_dicts(),
        "rival_cuts": rival_cuts.tolist(),
        "examples": {}, "axes": {}, "panels": {}, "forecast": {},
    }
    panel = design.panel
    for arm in PROXY_ARMS:
        report["examples"][arm] = representative([r for r in matches if r["arm"] == arm], panel, names, codes)
    for key, (label, column) in PROXY_AXES.items():
        report["axes"][key] = {"label": label, "groups": groups(matches, attrs, column), "examples": {}}
        for value in attrs[column].unique().sort().to_list():
            ids = set(attrs.filter(pl.col(column) == value)["id"])
            report["axes"][key]["examples"][str(value)] = representative(
                [by_id[i] for i in ids], panel, names, codes)
    cost = attrs.filter(pl.col("promo_cost").is_not_null())
    report["axes"]["E4"] = {"label": "행사원가 결합", "events_with_cost": cost.height, "events": attrs.height,
                            "by_arm": cost.group_by("arm").agg(events=pl.len(), median_cost=pl.col("promo_cost").median(),
                                                               median_price=pl.col("promo_price").median())
                            .sort("arm").to_dicts()}

    # Alternate-outcome panels on the same treated/control sets (E6, E7, E9, E10, R3).
    main = [r for r in matches if r["arm"] in MAIN_ARMS]
    weekend = np.array([(START + timedelta(days=d)).weekday() >= 5 for d in range(panel.values.shape[1])])
    alt = {
        "E6_online": zero_fill(read_daily(ext_paths, items, where=pl.col("online")), panel),
        "E6_store": zero_fill(read_daily(ext_paths, items, where=~pl.col("online")), panel),
        "E7_weekend": day_mask_panel(panel, weekend),
        "E7_weekday": day_mask_panel(panel, ~weekend),
        "E9_receipts": read_daily(ext_paths, items, columns=("receipts", "revenue")),
        "E10_basket": read_daily(ext_paths, items, columns=("basket_other_revenue", "revenue")),
        "R3_category": category_total_panel(panel, design.category),
    }
    for key, p in alt.items():
        report["panels"][key] = {
            "total_units_or_metric": float(np.nansum(p.values[:, :, 0])),
            "example": representative(main, p, names, codes),
        }
    slot = read_daily(paths, items, slot=2)
    report["panels"]["E8_16-21h"] = {"example": representative(main, slot, names, codes)}

    # Forecast experiments: sample sizes only (no outcomes are evaluated before confirmation).
    _, category_id = np.unique(design.category, return_inverse=True)
    horizons = {}
    for h in (0, 7, 14, 21):
        windows = 0
        for day in range(TRAIN_STOP, HOLDOUT_STOP, 7):
            ok, *_ = _training_frame(design, day - h, category_id)
            clean = ~design.programs.any_promo[:, day - h - 28:day + 28].any(axis=1)
            windows += int((ok & clean).sum())
        horizons[h] = windows
    report["forecast"]["P2_windows_by_horizon"] = horizons
    holdout = [r for r in matches if TRAIN_STOP <= r["day"] < HOLDOUT_STOP and r["arm"] in MAIN_ARMS]
    report["forecast"]["P3_R1_holdout_events"] = len(holdout)
    r = representative(holdout, panel, names, codes)
    ev = next(x for x in holdout if x["id"] == r["event"])
    daily = panel.values[ev["i"], ev["day"]:ev["day"] + 28, 0]
    report["forecast"]["P4_example"] = {**r, "cum_day1_3_7_28": [float(daily[:k].sum()) for k in (1, 3, 7, 28)]}

    first = item_first_last(ROOT)
    a7 = set(pl.read_csv(ROOT / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0)["ITEM_CD"]
             .str.strip_chars().str.zfill(6))
    new = first.filter(pl.col("f").is_between(pl.date(2025, 2, 1), pl.date(2025, 10, 31))).with_columns(
        a7=pl.col("item").is_in(list(a7)))
    index = {c: i for i, c in enumerate(codes)}
    new = new.filter(pl.col("item").is_in(codes)).with_columns(
        category=pl.col("item").map_elements(lambda c: design.category[index[c]], pl.String),
        first28=pl.struct("item", "f").map_elements(
            lambda s: float(np.nansum(panel.values[index[s["item"]], (s["f"] - START).days:(s["f"] - START).days + 28, 0])),
            pl.Float64))
    report["forecast"]["P1"] = {
        "new_skus": new.height, "with_a7": int(new["a7"].sum()),
        "train_launch_feb_aug": new.filter(pl.col("f") < pl.date(2025, 9, 1)).height,
        "test_launch_sep_oct": new.filter(pl.col("f") >= pl.date(2025, 9, 1)).height,
    }
    test = new.filter(pl.col("f") >= pl.date(2025, 9, 1), pl.col("a7")).sort("first28")
    if test.height:
        t = test.row(test.height // 2, named=True)
        analogs = new.filter(pl.col("category") == t["category"], pl.col("f") < pl.date(2025, 9, 1), pl.col("a7"))
        report["forecast"]["P1"]["example"] = {
            "item": names.get(t["item"], t["item"]), "category": t["category"], "launch": t["f"].isoformat(),
            "first28_units": t["first28"], "analogs": analogs.height,
            "analog_median_first28": float(analogs["first28"].median()) if analogs.height else None,
            "analog_names": [names.get(x, x) for x in analogs.sort("first28")["item"].head(5)],
        }
    out = ROOT / "data/processed/proxy_experiments/setup_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
