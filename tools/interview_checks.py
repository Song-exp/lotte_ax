"""Consumer-interview hypotheses that the 2025 POS can test now (docs/소비자인터뷰_인사이트.md).

X1 same-item bonus (1+1·2+1·N+M) vs separate gift (combo), reweighted to the combo events' large-category × price mix.
X2 price band × benefit type.
X3 do promotions raise returns / in-receipt cancellations? (06 controls, outcome = returned or cancelled units)
X4 post-promotion timing shift (06 after-effects, cached).

Event-level bootstrap only (control-side noise ignored): every result here is exploratory.
Run: .venv/Scripts/python.exe tools/interview_checks.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal_experiment import estimate, read_daily  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import ARM_NAMES, PROXY_ARMS, build_design  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402

OUT = ROOT / "data/processed/interview_checks"
SAME_ITEM = ["gift_1p1", "gift_2p1", "gift_nm"]
QUARTERS = list(zip([20250101, 20250401, 20250701, 20251001], [20250401, 20250701, 20251001, 20260101]))
RNG = np.random.default_rng(20251122)
B = 2000


def lift(frame, a="actual", c="cf"):
    s = frame.select(pl.col(a).sum(), pl.col(c).sum()).row(0)
    return s[0] / s[1] - 1 if s[1] else np.nan


def boot(frame, stat):
    """Point estimate and 95% interval, resampling events with replacement."""
    n = frame.height
    draws = [stat(frame[RNG.integers(0, n, n)]) for _ in range(B)]
    return stat(frame), *np.nanpercentile(draws, [2.5, 97.5])


def outcome(events, name):
    return events.with_columns(actual=pl.col(f"actual_{name}"), cf=pl.col(f"cf_{name}"))


# ---------------------------------------------------------------- X1, X2: cached 08 event table

def x1_same_item_vs_combo(events):
    rows = []
    combo_all = events.filter(pl.col("arm") == "gift_combo")
    target = {(lg, pt): n for lg, pt, n in combo_all.group_by("large", "ptile").len().iter_rows()}
    for label, arms in [*((ARM_NAMES[a], [a]) for a in SAME_ITEM), ("본품 증정 합계", SAME_ITEM),
                        ("단품할인", ["disc_uncond"])]:
        other_all = events.filter(pl.col("arm").is_in(arms))
        overlap = set(target) & set(other_all.group_by("large", "ptile").len().select("large", "ptile").iter_rows())
        key = pl.struct("large", "ptile").map_elements(lambda s: (s["large"], s["ptile"]) in overlap, pl.Boolean)
        combo, other = combo_all.filter(key), other_all.filter(key)

        def reweighted(frame):
            num = den = 0.0
            for (lg, pt), g in frame.group_by("large", "ptile"):
                w = target[(lg, pt)] / max(g.height, 1)    # scale each stratum to the combo event count
                num += w * g["actual"].sum()
                den += w * g["cf"].sum()
            return num / den - 1 if den else np.nan

        for name in ("units", "revenue"):
            c, o = outcome(combo, name), outcome(other, name)
            draws = [reweighted(o[RNG.integers(0, o.height, o.height)]) - lift(c[RNG.integers(0, c.height, c.height)])
                     for _ in range(B)]
            rows.append({"comparison": f"{label} − 콤보증정", "outcome": name, "combo_events": combo.height,
                         "other_events": other.height, "strata": len(overlap),
                         "combo_lift_pct": 100 * lift(c), "other_lift_pct": 100 * reweighted(o),
                         "gap_pp": 100 * (reweighted(o) - lift(c)),
                         "low_pp": 100 * np.nanpercentile(draws, 2.5), "high_pp": 100 * np.nanpercentile(draws, 97.5)})
    return pl.DataFrame(rows)


def x2_price_band(events, cuts):
    rows = []
    for arm in ["disc_uncond", "disc_cond", "gift_1p1", "gift_2p1"]:
        for p, g in events.filter(pl.col("arm") == arm).group_by("ptile"):
            for name in ("units", "revenue"):
                point, lo, hi = boot(outcome(g, name), lift)
                rows.append({"arm": ARM_NAMES[arm], "price_band": ["저가", "중가", "고가"][p[0]], "outcome": name,
                             "events": g.height, "median_price": float(np.exp(g["log_price"].median())),
                             "lift_pct": 100 * point, "low": 100 * lo, "high": 100 * hi})
    return pl.DataFrame(rows).sort("arm", "outcome", "price_band")


# ---------------------------------------------------------------- X3: returns and cancellations

def build_return_panel():
    """Per receipt × item: net > 0 → bought, net < 0 → returned; negative lines offset inside the receipt → cancelled."""
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"returns_q{q}.parquet" for q in range(1, 5)]
    if all(p.exists() for p in paths):      # ponytail: no input stamp; delete the folder after the POS file changes
        return paths
    path, = (ROOT / "data/raw_convenience").glob("pos_data*.parquet")
    src = pl.scan_parquet(path).select(
        day=pl.col("영업일자"), item=pl.col("상품코드").str.strip_chars().str.zfill(6),
        receipt=pl.col("거래_고유키"), units=pl.col("매출수량").cast(pl.Float64), revenue=pl.col("매출금액").cast(pl.Float64))
    valid = pl.col("units").is_finite() & pl.col("revenue").is_finite()
    for p, (lo, hi) in zip(paths, QUARTERS):
        lines = (src.filter(pl.col("day") >= lo, pl.col("day") < hi, valid.fill_null(False))
                 .group_by("receipt", "item", "day")
                 .agg(net=pl.col("units").sum(), negative=-pl.col("units").filter(pl.col("units") < 0).sum()))
        returned = pl.max_horizontal(-pl.col("net"), 0)
        (lines.with_columns(gross=pl.max_horizontal("net", 0), returns=returned, cancels=pl.col("negative") - returned)
         .group_by("item", "day").agg(pl.col("gross", "returns", "cancels").sum(), rows=pl.len())
         .with_columns(units=pl.col("gross") - pl.col("returns"), revenue=pl.lit(0.0), bad_y=pl.lit(0, pl.UInt32),
                       stores=pl.lit(0, pl.UInt32), size=pl.lit(0, pl.Int8), slot=pl.lit(0, pl.Int8),
                       valid_item=pl.col("item").is_not_null() & (pl.col("item") != "000000"))
         .collect(engine="streaming").write_parquet(p))
        print(f"return panel {p.name} written", flush=True)
    return paths


def x3_returns(design, matches):
    paths = build_return_panel()
    net = read_daily(paths, design.items, columns=("units", "gross")).values[:, :, 0]
    known = np.isfinite(design.panel.values[:, :, 0])
    gap = np.abs(net[known] - design.panel.values[:, :, 0][known]).max()
    assert gap < 1e-6, f"gross − returns differs from the 06 net units by {gap}"
    frames = {}
    for kind in ("returns", "cancels"):
        e = estimate(read_daily(paths, design.items, columns=(kind, "gross")), matches, design.category, n_boot=0)
        a, c = e.actual[:, 4:8].sum(axis=1), e.counterfactual[:, 4:8].sum(axis=1)
        frames[kind] = pl.DataFrame({"arm": [r["arm"] for r in e.events], "bad": a[:, 0], "bad_cf": c[:, 0],
                                     "gross": a[:, 1], "gross_cf": c[:, 1]})
    rows = []
    for kind, f in frames.items():
        for arm, g in [*f.group_by("arm"), (("전체",), f)]:
            def rate_gap(x):
                actual = x["bad"].sum() / x["gross"].sum()
                cf = x["bad_cf"].sum() / x["gross_cf"].sum() if x["gross_cf"].sum() > 0 else np.nan
                return 100 * (actual - cf)
            point, lo, hi = boot(g, rate_gap)
            rows.append({"kind": {"returns": "반품(영수증 순수량 < 0)", "cancels": "영수증 내 취소"}[kind],
                         "arm": ARM_NAMES.get(arm[0], arm[0]), "events": g.height,
                         "rate_actual_pct": 100 * g["bad"].sum() / g["gross"].sum(),
                         "rate_cf_pct": 100 * g["bad_cf"].sum() / max(g["gross_cf"].sum(), 1e-9),
                         "gap_pp": point, "low_pp": lo, "high_pp": hi,
                         "extra_bad_units_per_event": float((g["bad"] - g["bad_cf"]).mean()),
                         "extra_gross_units_per_event": float((g["gross"] - g["gross_cf"]).mean())})
    return pl.DataFrame(rows).sort("kind", "arm")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = recorded_basis(pl.read_parquet(ROOT / "data/processed/causal_model/events.parquet"))
    cuts = np.quantile(events["log_price"].drop_nans().to_numpy(), [1 / 3, 2 / 3])
    events = events.with_columns(ptile=pl.Series(np.searchsorted(cuts, events["log_price"].to_numpy())).clip(0, 2))
    x1 = x1_same_item_vs_combo(events)
    x2 = x2_price_band(events, cuts)

    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    x3 = x3_returns(design, matches)

    x4 = (pl.read_parquet(ROOT / "data/processed/causal_experiment/after_effects.parquet")
          .filter(pl.col("axis") == "전체", pl.col("period").is_in(["full_event", "after_28"]), pl.col("outcome") == "units")
          .select("arm", "period", "events", "effect", "low", "high", "lift_pct").sort("arm", "period"))

    with pl.Config(tbl_rows=80, tbl_cols=14, tbl_width_chars=220, float_precision=1):
        print("price cuts (won):", np.exp(cuts).round())
        for name, frame in {"x1_same_item_vs_combo": x1, "x2_price_band": x2, "x3_returns": x3,
                            "x4_after_effects": x4}.items():
            frame.write_parquet(OUT / f"{name}.parquet")
            print(f"\n== {name}\n{frame}")


if __name__ == "__main__":
    main()
