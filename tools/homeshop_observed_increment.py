"""Compare observed registered 5% coupon broadcasts with matched unregistered broadcasts."""

import json
from datetime import timedelta

import numpy as np
import polars as pl

from homeshop_control_overlap import SLOT_QUARTER


C = pl.col
OUTCOMES = ["orders_net", "CONTB_PRFT_AMT"]
SKU = ["GOODS_CODE", "CHANNEL"]
CATEGORY = ["CATEGORY_NM", "CHANNEL"]


def shared(frame):
    groups = frame.group_by(SLOT_QUARTER).agg(C("trial").n_unique().alias("sides"))
    return frame.join(groups.filter(C("sides") == 2).select(SLOT_QUARTER), on=SLOT_QUARTER, how="semi")


def score(pairs, history):
    parts = []
    for month in sorted(pairs["start_month"].unique()):
        prior = history.filter(C("BD_END_DT") <= month - timedelta(days=21))
        current = pairs.filter(C("start_month") == month)
        for keys, level in [(SKU, "sku"), (CATEGORY, "category")]:
            means = prior.group_by(keys).agg(*[C(y).mean().alias(f"{level}_{y}") for y in OUTCOMES])
            current = current.join(means, on=keys, how="left", validate="m:1")
        parts.append(current.with_columns(
            *[(C(y) - pl.coalesce(f"sku_{y}", f"category_{y}")).alias(f"residual_{y}") for y in OUTCOMES],
            source=pl.when(C("sku_orders_net").is_not_null()).then(pl.lit("sku_channel"))
            .when(C("category_orders_net").is_not_null()).then(pl.lit("category_channel"))
            .otherwise(pl.lit("no_history")),
        ))
    return pl.concat(parts)


def estimate(frame, outcomes):
    # Both arms in a slot receive its number of coupon airings as target weight.
    cells = frame.group_by(SLOT_QUARTER).agg(
        C("trial").sum().alias("weight"),
        *[(C(y).filter(C("trial")).mean() - C(y).filter(~C("trial")).mean()).alias(y) for y in outcomes],
    )
    skus = cells.group_by("GOODS_CODE").agg(
        C("weight").sum(), *[(C(y) * C("weight")).sum().alias(y) for y in outcomes]
    ).sort("GOODS_CODE")
    counts = skus["weight"].to_numpy()
    totals = skus.select(outcomes).to_numpy()
    rng = np.random.default_rng(2873)
    draws = rng.multinomial(len(skus), np.full(len(skus), 1 / len(skus)), size=3000)
    mean = totals.sum(axis=0) / counts.sum()
    ci = np.quantile((draws @ totals) / (draws @ counts)[:, None], [0.025, 0.975], axis=0)
    return {
        "base_episodes": int((~frame["trial"]).sum()), "trial_episodes": int(frame["trial"].sum()),
        "cells": len(cells), "skus": len(skus),
        "outcomes": {y: {"difference": float(m), "ci95": bounds.tolist()}
                     for y, m, bounds in zip(outcomes, mean, ci.T, strict=True)},
    }


def run(panel):
    """Return JSON-ready results for the two observed arms with and without historical adjustment."""
    frame = panel.filter(C("EXPT_RUN_MTIME").is_in([40, 60])).with_columns(
        start_month=C("BD_START_DT").dt.truncate("1mo"), quarter=C("BD_START_DT").dt.truncate("1q"),
    )
    if frame["BD_PRGM_ID"].n_unique() != len(frame):
        raise ValueError("Expected one row per observed broadcast")
    mature = frame.filter(C("return_observed"))
    base = C("registered_benefit") == "none"
    trial = (C("registered_benefit") == "coupon") & (C("DC_SAVU_RATE") == 5)
    pairs = shared(mature.filter(base | trial).with_columns(trial=trial))
    if pairs.is_empty():
        raise ValueError("No observed 5% coupon and reference broadcasts share a comparison cell")
    if any(mature.select(OUTCOMES).null_count().row(0)):
        raise ValueError("Expected non-null final net orders and contribution profit")
    scored = score(pairs, mature.filter(base))
    complete = shared(scored.filter(C("source") != "no_history"))
    if complete.is_empty():
        raise ValueError("No matched cell has a historical score for both arms")
    excluded = scored.join(complete.select("BD_PRGM_ID"), on="BD_PRGM_ID", how="anti")
    first_month = frame["start_month"].min()
    return {
        "purpose": "실제 5% 쿠폰 등록 대 미등록 방송의 차이가 사전 실적을 보정하면 어떻게 변하는지 확인",
        "reference": "미등록 방송, 실현 카드할인 허용", "trial": "등록 5% 쿠폰 방송, 실현 카드할인 허용",
        "target_weight": "동일 상품·편성·연도분기 셀의 실제 쿠폰 방송 수",
        "score_definition": "방송월 1일 0시보다 21일 이상 앞서 끝난 40·60분 미등록 방송의 평균. "
                            "같은 SKU·채널, 이력이 없으면 같은 품목군·채널. 두 군에 같은 규칙 적용.",
        "comparison_dates": [pairs["BD_START_DT"].min().date().isoformat(),
                             pairs["BD_START_DT"].max().date().isoformat()],
        "panel_first_month": first_month.strftime("%Y-%m"),
        "excluded_episodes": len(excluded), "excluded_cells": pairs.select(SLOT_QUARTER).n_unique()
                                                               - complete.select(SLOT_QUARTER).n_unique(),
        "missing_score_episodes": scored.filter(C("source") == "no_history").height,
        "first_month_missing_score_episodes": scored.filter(
            (C("start_month") == first_month) & (C("source") == "no_history")
        ).height,
        "source_on_comparable_rows": complete.group_by("source").len().sort("source").to_dicts(),
        "all_observed": estimate(pairs, OUTCOMES),
        "scored_observed": estimate(complete, [*OUTCOMES, *[f"residual_{y}" for y in OUTCOMES]]),
        "bootstrap": "SKU 단위 3,000회 재표본, 백분위 95% 구간",
        "synthetic_episodes": 0,
        "interpretation": "실제 집행 방송의 관측 비교. 과거 평균 보정 후에도 혜택 배정 편향이 남을 수 있다.",
    }


if __name__ == "__main__":
    from build_homeshop_stage1_eda import DATA, SOURCE, load_panel

    broadcast_panel, _ = load_panel(DATA, SOURCE)
    print(json.dumps(run(broadcast_panel), indent=2, ensure_ascii=False))
