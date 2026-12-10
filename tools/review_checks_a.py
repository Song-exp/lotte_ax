"""Review checks for A4/A5 (docs/실험_검토기록.md 4.4): the profit definition. Writes only under data/processed.

A4/A5 price every benefit at the promotion cost of the benefit that actually ran, and the no-promotion baseline at
that cost too. Under pre-settlement that cost is already cut by the supplier (1+1 ≈ half, 2+1 ≈ two thirds).

RA-1  Same events, same models, same doubly robust estimator; only the profit definition changes:
      profit = Δrevenue − regular cost × Δunits + supplier share × benefit value, for every benefit alike.
      Regular cost (observed) = highest of the item's A7 cost and B5 promotion costs.
      Regular cost (rule)     = observed, or for pre-settled events with no higher cost on record the cost implied by
                                the settlement pattern in B5 (1+1 ×2, 2+1 ×1.5, single discount ÷0.60, conditional ÷0.59).
RA-2  Supplier share implied by pre-settled events: (regular − promotion cost) × units sold ÷ benefit value.

Run after tools/decision_checks.py inputs exist: .venv/Scripts/python.exe tools/review_checks_a.py
"""

from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from decision_checks import DATA, SUPPORT_MIN, a3, policy_frame  # noqa: E402
from src.causal_experiment import START  # noqa: E402
from src.causal_model import DASHBOARD_ARMS  # noqa: E402
from src.promo_types import load_promos  # noqa: E402
from src.proxy_experiments import ARM_NAMES, proxy_promos  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402

OUT = ROOT / "data/processed/review_checks/a"
RULE = {"gift_1p1": 2.0, "gift_2p1": 1.5, "disc_uncond": 1 / .60, "disc_cond": 1 / .59}
ARMS = sorted(DASHBOARD_ARMS)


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


def regular_costs(test):
    promo = proxy_promos(load_promos(ROOT / "data/processed/b5_raw.parquet", include_event_code=True))
    by_item = {k[0]: g for k, g in promo.group_by("item")}
    b5_max = dict(promo.filter(pl.col("promo_cost") > 0).group_by("item").agg(pl.col("promo_cost").max()).iter_rows())
    a7 = dict(pl.read_csv(ROOT / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0)
              .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6),
                      cost=pl.col("ST_CPM_AMT").str.replace_all(",", "").cast(pl.Float64, strict=False))
              .filter(pl.col("cost") > 0).group_by("item").agg(pl.col("cost").max()).iter_rows())
    observed, ruled, settles = [], [], []
    for item, day, arm, cost in zip(test["item"], test["day"], test["arm"], test["promo_cost"]):
        start = START + timedelta(days=day)
        regs = by_item[item].filter(pl.col("start") <= start + timedelta(days=27), pl.col("end") >= start)
        kinds = sorted({s.split(" : ")[-1] for s in regs["settle"].drop_nulls().to_list()})
        settle = kinds[0] if len(kinds) == 1 else "혼합"
        obs = max(cost, b5_max.get(item, 0), a7.get(item, 0))
        rule = cost * RULE.get(arm, 1.0) if settle == "사전정산" and obs <= cost * 1.02 else obs
        observed.append(obs)
        ruled.append(rule)
        settles.append(settle)
    return np.array(observed), np.array(ruled), settles


def evaluate(test, lift, cost, share, label, boots):
    n = test.height
    rows = np.arange(n)
    bu, br = test["pre28_units"].to_numpy()[:, None], test["pre28_revenue"].to_numpy()[:, None]
    price = np.exp(test["log_price"].to_numpy())
    spend_a = np.maximum(bu * (1 + lift[:, :, 0]) * price[:, None] - br * (1 + lift[:, :, 1]), 0)
    mhat = br * lift[:, :, 1] - bu * lift[:, :, 0] * cost[:, None] + share * spend_a
    a = np.array([ARMS.index(v) for v in test["arm"]])
    spend_obs = np.maximum(test["actual_units"].to_numpy() * price - test["actual_revenue"].to_numpy(), 0)
    y = ((test["actual_revenue"] - test["cf_revenue"]).to_numpy()
         - (test["actual_units"] - test["cf_units"]).to_numpy() * cost + share * spend_obs)
    p_all = test.select([f"p_{x}" for x in ARMS]).to_numpy()
    p = np.clip(p_all[rows, a], SUPPORT_MIN, 1)
    in_sup = p_all >= SUPPORT_MIN
    policies = {"전부 2+1": np.full(n, ARMS.index("gift_2p1")), "전부 1+1": np.full(n, ARMS.index("gift_1p1")),
                "모델 이익 최대(범위 안)": np.where(in_sup, mhat, -np.inf).argmax(axis=1),
                "모델 이익 최대(전체 대안)": mhat.argmax(axis=1)}

    def dr(choice, idx):
        hit = choice[idx] == a[idx]
        return np.mean(mhat[idx, choice[idx]] + hit / p[idx] * (y[idx] - mhat[idx, a[idx]]))

    md = np.array([y[b].mean() for b in boots])
    out = [{"definition": label, "supplier_share": share, "policy": "실제 MD 선택", "value_10k": float(y.mean() / 1e4),
            "vs_md_10k": 0.0, "low_10k": 0.0, "high_10k": 0.0, "agree_with_md_pct": 100.0, "out_of_support_pct": 0.0,
            "chooses_1p1_pct": float(100 * np.mean(a == ARMS.index("gift_1p1")))}]
    for name, c in policies.items():
        diff = np.array([dr(c, b) for b in boots]) - md
        out.append({"definition": label, "supplier_share": share, "policy": name, "value_10k": float(dr(c, rows) / 1e4),
                    "vs_md_10k": float((dr(c, rows) - y.mean()) / 1e4), "low_10k": float(np.percentile(diff, 2.5) / 1e4),
                    "high_10k": float(np.percentile(diff, 97.5) / 1e4),
                    "agree_with_md_pct": float(100 * np.mean(c == a)),
                    "out_of_support_pct": float(100 * np.mean(~in_sup[rows, c])),
                    "chooses_1p1_pct": float(100 * np.mean(c == ARMS.index("gift_1p1")))})
    return out


def main():
    events = recorded_basis(pl.read_parquet(DATA / "events.parquet"))
    scen = pl.read_parquet(DATA / "scenario.parquet")
    _, _, prop = a3(events, scen)
    test, lift, _ = policy_frame(events, prop)
    promo_cost = test["promo_cost"].to_numpy()
    observed, ruled, settles = regular_costs(test)
    price = np.exp(test["log_price"].to_numpy())
    spend_obs = np.maximum(test["actual_units"].to_numpy() * price - test["actual_revenue"].to_numpy(), 0)

    info = test.select("arm").with_columns(settle=pl.Series(settles), promo=pl.Series(promo_cost),
                                           observed=pl.Series(observed), ruled=pl.Series(ruled),
                                           price=pl.Series(price), spend=pl.Series(spend_obs),
                                           units=test["actual_units"])
    costs = (info.group_by("arm", "settle")
             .agg(events=pl.len(), promo_cost_to_price=(pl.col("promo") / pl.col("price")).median(),
                  observed_to_promo=(pl.col("observed") / pl.col("promo")).median(),
                  rule_to_promo=(pl.col("ruled") / pl.col("promo")).median(),
                  observed_above_pct=((pl.col("observed") > pl.col("promo") * 1.02).mean() * 100))
             .sort("arm", "settle").with_columns(arm=pl.col("arm").replace_strict(ARM_NAMES, default=pl.col("arm"))))
    show("RA-1a 평가 행사의 원가: 행사원가 대비 평소 원가(관측 최댓값 / 정산 규칙 역산)", costs, "costs")

    pre = info.filter(pl.col("settle") == "사전정산", pl.col("spend") > 0, pl.col("ruled") > pl.col("promo") * 1.02)
    implied = (pre.with_columns(s=(pl.col("ruled") - pl.col("promo")) * pl.col("units") / pl.col("spend"))
               .group_by("arm").agg(events=pl.len(), share_q25=pl.col("s").quantile(.25), share_median=pl.col("s").median(),
                                    share_q75=pl.col("s").quantile(.75))
               .sort("arm").with_columns(arm=pl.col("arm").replace_strict(ARM_NAMES, default=pl.col("arm"))))
    show("RA-2 사전정산 행사에서 역산한 협력사 분담률 (원가 인하액 × 판매 수량 ÷ 혜택액)", implied, "implied_share")

    rng = np.random.default_rng(11)
    boots = [rng.integers(0, test.height, test.height) for _ in range(2000)]
    rows = []
    for label, cost, shares in [("원 기록: 행사원가", promo_cost, (0.0,)),
                                ("평소 원가(관측 최댓값)", observed, (0.0, 0.3, 0.5)),
                                ("평소 원가(정산 규칙 역산 포함)", ruled, (0.0, 0.3, 0.5))]:
        for share in shares:
            rows += evaluate(test, lift, cost, share, label, boots)
    show(f"RA-1b 정책 평가 (행사 {test.height}건, 6~11월, 만 원/행사, 구간은 행사 단위 재표본)", pl.DataFrame(rows), "policy_value")

    official = pl.read_parquet(ROOT / "data/processed/decision_checks/a4_policy_value.parquet").select(
        "policy", "events", pl.col("dr_won") / 1e4, pl.col("vs_md_won") / 1e4, pl.col("vs_md_low") / 1e4,
        pl.col("vs_md_high") / 1e4, "events_out_of_support_pct")
    show("참고: decision_checks.py 의 A4 (수정 1·2 반영 뒤, 만 원)", official, "a4_official")


if __name__ == "__main__":
    main()
