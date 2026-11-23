"""Review checks for W2 / V2 (docs/실험_검토기록.md). Writes only under data/processed.

RW-1  W2 and V2 read "the previous promotion was 1+1" from the SKU's previous ANALYSED event. Promotions that failed
      the eligibility rules can sit in between, and a SKU's first analysed event has no previous row at all.
      Compare with the benefit actually in force on the last promotion day before the gap, and re-fit both models.

Run after tools/within_sku_checks.py inputs exist: .venv/Scripts/python.exe tools/review_checks_wv.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.proxy_experiments import build_design  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402
from verify_findings import arm_fit  # noqa: E402
from within_sku_checks import REF, dummies, fit, prepare  # noqa: E402

OUT = ROOT / "data/processed/review_checks/wv"


def show(title, frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(OUT / f"{name}.parquet")

    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:,.1f}" if np.isfinite(value) else "—"
        return str(value)

    print(f"\n## {title}\n" + " | ".join(frame.columns))
    for row in frame.iter_rows():
        print(" | ".join(cell(v) for v in row))
    sys.stdout.flush()


def benefit_before_gap(design, events):
    """Arm in force on the last promotion day before each event (main four arms; anything else is '기타·혼합')."""
    promo, terms, arm_of = design.programs.any_promo, design.programs.terms, design.programs.terms_arm
    out = []
    for i, day in zip(events["i"].to_list(), events["day"].to_list()):
        before = np.flatnonzero(promo[i, :day])
        if not len(before):
            out.append(None)
            continue
        code = terms[i, before.max()]
        out.append(str(arm_of[code]) if code > 0 else "기타·혼합")
    return out


def pct(c, s):
    return {"pct": float(100 * np.expm1(c)), "low_pct": float(100 * np.expm1(c - 1.96 * s)),
            "high_pct": float(100 * np.expm1(c + 1.96 * s))}


def main():
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)
    ev = prepare(recorded_basis(pl.read_parquet(ROOT / "data/processed/causal_model/events.parquet")), design)
    ev = ev.with_columns(true_prev=pl.Series(benefit_before_gap(design, ev), dtype=pl.String))
    rep = (ev.sort("item", "day")
           .with_columns(next_arm=pl.col("arm").shift(-1).over("item"), analysed_prev=pl.col("arm").shift().over("item"))
           .filter(pl.col("gap").is_not_null()))
    table = (rep["analysed_prev"] == "gift_1p1").fill_null(False).to_numpy()   # the definition before 수정 3
    actual = (rep["true_prev"] == "gift_1p1").to_numpy()
    show("RW-1a 직전 행사가 있는 행사에서 '직전 1+1' 표시 비교", pl.DataFrame([{
        "events": rep.height, "no_previous_analysed_event": int(rep["analysed_prev"].is_null().sum()),
        "flag_by_previous_analysed_event": int(table.sum()), "flag_by_benefit_before_gap": int(actual.sum()),
        "both": int((table & actual).sum()), "only_analysed": int((table & ~actual).sum()),
        "only_before_gap": int((~table & actual).sum())}]), "prev_flag_comparison")
    show("RW-1b 간격 직전에 걸려 있던 혜택의 분포", rep.group_by("true_prev").len().sort("len", descending=True),
         "benefit_before_gap")

    rows = []
    for label, flag in [("직전 분석 행사 기준(원 기록)", table), ("간격 직전 혜택 기준", actual)]:
        lag = flag.astype(float)[:, None]
        arm_x, arms = dummies(rep["arm"].to_list(), REF)
        month_x, months = dummies(rep["month"].to_list(), 7)
        gap_x, gaps = dummies(rep["gap_band"].to_list(), "121일 이상")
        terms = [("arm", arm_x, arms), ("month", month_x, months), ("gap", gap_x, gaps), ("prev", lag, ["직전 1+1"])]
        for fe in (False, True):
            for o in ("units", "revenue"):
                c, s = fit(rep, f"y_{o}", terms, fe)["prev:직전 1+1"]
                rows.append({"check": "W2", "definition": label, "model": "같은 SKU" if fe else "SKU 간", "outcome": o,
                             "term": "직전 1+1", "flagged": int(flag.sum()), **pct(c, s)})
        lead = (rep["next_arm"] == "gift_1p1").fill_null(False).to_numpy().astype(float)[:, None]
        for o in ("units", "revenue"):
            res = arm_fit(rep, f"y_{o}", [("carry", np.column_stack([lag, lead]), ["직전", "다음(위약)"])])
            for t in ("직전", "다음(위약)"):
                c, s = res[f"carry:{t}"]
                rows.append({"check": "V2", "definition": label, "model": "같은 SKU", "outcome": o,
                             "term": f"{t} 1+1", "flagged": int((lag if t == "직전" else lead).sum()), **pct(c, s)})
    show("RW-1c W2·V2 다시 맞춤", pl.DataFrame(rows), "refit")


if __name__ == "__main__":
    main()
