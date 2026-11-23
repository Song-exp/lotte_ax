"""Supplier share by benefit, measured on pre-settled events (docs/실험_검토기록.md 수정 9).

    share = Σ (regular unit cost − promotion cost) × units sold ÷ Σ benefit value

Pre-settlement is the only settlement whose support is on record: the supplier cuts the unit cost, for every unit
sold in the event. Post-settled events record full-price sales and their reimbursement is not in the data.
A benefit with fewer than MIN_EVENTS pre-settled events keeps the default.

Run after the 08 event table exists:
    .venv/Scripts/python.exe tools/supplier_share.py            (prints the measurement)
    .venv/Scripts/python.exe tools/supplier_share.py --write    (also rewrites config/supplier_shares.json)
"""

from datetime import date
from pathlib import Path
import json
import sys

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.profit import CONFIG, DEFAULT_SHARE, FILLED, regular_costs  # noqa: E402
from src.promo_types import load_promos  # noqa: E402
from src.proxy_experiments import proxy_promos  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402

MIN_EVENTS = 30


def measure():
    promo = proxy_promos(load_promos(ROOT / "data/processed/b5_raw.parquet", include_event_code=True))
    regular, source = regular_costs(ROOT, promo)
    events = (recorded_basis(pl.read_parquet(ROOT / "data/processed/causal_model/events.parquet"))
              .join(pl.read_parquet(ROOT / "data/processed/proxy_experiments/event_attributes.parquet").select("id", "settle"), on="id")
              .filter(pl.col("promo_cost").is_not_null(), pl.col("settle") == "사전정산")
              .with_columns(regular=pl.col("item").replace_strict(regular, default=None, return_dtype=pl.Float64),
                            filled=pl.col("item").replace_strict(source, default=None, return_dtype=pl.String) == FILLED,
                            price=pl.col("log_price").exp())
              .filter(pl.col("regular").is_not_null())
              .with_columns(benefit=(pl.col("actual_units") * pl.col("price") - pl.col("actual_revenue")).clip(0),
                            support=(pl.col("regular") - pl.col("promo_cost")).clip(0) * pl.col("actual_units"))
              .with_columns(ratio=pl.when(pl.col("benefit") > 0).then(pl.col("support") / pl.col("benefit"))))
    return (events.group_by("arm").agg(
        events=pl.len(), filled_cost_pct=100 * pl.col("filled").mean(),
        cost_cut_pct=100 * (pl.col("regular") > pl.col("promo_cost") * 1.02).mean(),
        share=pl.col("support").sum() / pl.col("benefit").sum(),
        share_clean_only=pl.col("support").filter(~pl.col("filled")).sum() / pl.col("benefit").filter(~pl.col("filled")).sum(),
        ratio_median=pl.col("ratio").median(), ratio_q25=pl.col("ratio").quantile(.25), ratio_q75=pl.col("ratio").quantile(.75))
        .sort("arm"))


def main():
    table = measure()
    with pl.Config(tbl_rows=20, tbl_cols=12, tbl_width_chars=200, float_precision=2):
        print(table)
    arms = {r["arm"]: round(r["share"], 2) for r in table.iter_rows(named=True) if r["events"] >= MIN_EVENTS}
    config = {
        "default": DEFAULT_SHARE,
        "arms": arms,
        "method": "사전정산 행사에서 Σ(평소 원가 − 행사원가) × 판매 수량 ÷ Σ 혜택액. 사전정산 행사가 "
                  f"{MIN_EVENTS}건 미만인 혜택은 default를 쓴다. 사후정산 보전액은 자료에 없다.",
        "measured_on": date.today().isoformat(),
        "detail": {r["arm"]: {"pre_settled_events": r["events"], "share": round(r["share"], 3),
                              "event_ratio_median": None if r["ratio_median"] is None else round(r["ratio_median"], 3),
                              "regular_cost_filled_pct": round(r["filled_cost_pct"], 1)}
                   for r in table.iter_rows(named=True)},
    }
    print(json.dumps(config["arms"], ensure_ascii=False))
    if "--write" in sys.argv:
        CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", CONFIG)


if __name__ == "__main__":
    main()
