"""Review checks for 13.1 (docs/실험_검토기록.md section 5). Writes only under data/processed.

R13-1  The empirical-Bayes P(best) in advanced_checks.py draws the units effect and the revenue effect of a benefit
       independently. Profit is revenue lift minus cost × units lift, and the two lifts move together, so independent
       draws overstate the spread of profit. Redo the draws with the correlation seen in the event labels.

Run after tools/advanced_checks.py inputs exist: .venv/Scripts/python.exe tools/review_checks_b13.py
"""

from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from advanced_checks import ARMS, DATA, EB, label  # noqa: E402
from decision_checks import a3  # noqa: E402
from src.causal_model import month_start  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402

OUT = ROOT / "data/processed/review_checks/b13"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = recorded_basis(pl.read_parquet(DATA / "events.parquet"))
    scen = pl.read_parquet(DATA / "scenario.parquet")
    _, flags, _ = a3(events, scen)
    yu, yr = label(events, "units"), label(events, "revenue")
    centred = events.select("arm").with_columns(u=pl.Series(yu), r=pl.Series(yr)).with_columns(
        u=pl.col("u") - pl.col("u").mean().over("arm"), r=pl.col("r") - pl.col("r").mean().over("arm"))
    rho = float(np.corrcoef(centred["u"].to_numpy(), centred["r"].to_numpy())[0, 1])

    train = events.filter(pl.col("day") + 28 <= month_start(12))
    eb_u, eb_r = EB(train, "units"), EB(train, "revenue")
    scen = scen.filter(pl.col("unit_cost").is_not_null()).sort("i", "arm")
    n_items = scen["i"].n_unique()
    mu, vu = eb_u.predict(scen)
    mr, vr = eb_r.predict(scen)
    bu, br, c = (scen[k].to_numpy() for k in ("base_units", "base_revenue", "unit_cost"))
    ok = (scen.select("i", "arm").join(flags.select("i", "arm", "in_support"), on=["i", "arm"], how="left",
                                       maintain_order="left")["in_support"].fill_null(False).to_numpy()
          & (scen["support"] == "모델 예측").to_numpy()).reshape(n_items, len(ARMS))
    point = np.where(ok, (br * np.expm1(mr) - bu * np.expm1(mu) * c).reshape(n_items, len(ARMS)), -np.inf)
    keep = ok.sum(axis=1) >= 2
    best, second = point.argmax(axis=1), np.argsort(point, axis=1)[:, -2]
    rows_idx = np.arange(n_items)
    out = []
    for name, r in [("독립(원 기록)", 0.0), (f"라벨 상관 {rho:.2f}", rho), ("완전 상관", 1.0)]:
        rng = np.random.default_rng(23)
        z1 = rng.standard_normal((1000, len(mu)))
        z2 = r * z1 + np.sqrt(1 - r ** 2) * rng.standard_normal((1000, len(mu)))
        profit = br * np.expm1(mr + np.sqrt(vr) * z2) - bu * np.expm1(mu + np.sqrt(vu) * z1) * c
        draws = np.where(ok[None], profit.reshape(1000, n_items, len(ARMS)), -np.inf)
        p_best = (draws.argmax(axis=2) == best).mean(axis=0)
        gap = draws[:, rows_idx, best] - draws[:, rows_idx, second]
        low = np.percentile(np.where(np.isfinite(gap), gap, np.nan), 2.5, axis=0)
        out.append({"draws": name, "items": int(keep.sum()), "stable_pct": float(100 * (p_best[keep] >= .8).mean()),
                    "gap_excludes_zero_pct": float(100 * (low[keep] > 0).mean())})
    table = pl.DataFrame(out)
    table.write_parquet(OUT / "eb_pbest_correlation.parquet")
    print("## R13-1 계층적 축소로 본 1순위 안정성: 수량·매출 효과를 어떻게 뽑느냐에 따라")
    print(" | ".join(table.columns))
    for row in table.iter_rows():
        print(" | ".join(f"{v:,.1f}" if isinstance(v, float) else str(v) for v in row))


if __name__ == "__main__":
    main()
