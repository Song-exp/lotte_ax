"""TV planning-target sensitivity and decision-time provenance audit."""

from pathlib import Path

import polars as pl

from homeshop_content_tv import eligible_airings
from homeshop_content_tv_forecast import HISTORY_KEYS, SLOT_KEYS
from homeshop_dose_regression import MATURITY


C = pl.col
GOAL_NUMERIC = ["goal_to_prior_net_sales"]
MIN_HISTORY = 3
LEVELS = {
    "sku_slot": [*HISTORY_KEYS, "start_hour"],
    "sku_format": HISTORY_KEYS,
    "category_slot": SLOT_KEYS,
}
PLAN_TABLES = ["broadcasts", "broadcast_products", "promotions"]


def add_history_net_sales(prepared, raw_panel):
    """Attach the historical denominator without requiring any planning target or current outcomes."""
    if prepared["BD_PRGM_ID"].n_unique() != prepared.height:
        raise ValueError("Goal difficulty expects one prepared row per broadcast.")
    history = eligible_airings(raw_panel).filter(C("return_observed") & C("NET_SALE_AMT").is_not_null())
    if history["BD_PRGM_ID"].n_unique() != history.height:
        raise ValueError("Duplicate broadcasts would reweight the historical reference.")
    if prepared.filter(C("history_cutoff").is_null() | (C("history_cutoff") > C("BD_START_DT"))).height:
        raise ValueError("Every broadcast needs a history cutoff at or before its start.")
    batches = []
    for cutoff in prepared["history_cutoff"].unique().sort():
        known = history.filter(C("BD_END_DT") <= cutoff - MATURITY)
        batch = prepared.filter(C("history_cutoff") == cutoff).select("BD_PRGM_ID", *set(
            key for keys in LEVELS.values() for key in keys
        ))
        for level, keys in LEVELS.items():
            reference = known.group_by(keys).agg(
                pl.len().alias(f"{level}_n"), C("NET_SALE_AMT").mean().alias(f"{level}_avg")
            )
            batch = batch.join(reference, on=keys, how="left", validate="m:1")
        eligible = {k: (C(f"{k}_n") >= MIN_HISTORY) & (C(f"{k}_avg") > 0) for k in LEVELS}
        batches.append(batch.select(
            "BD_PRGM_ID",
            goal_history_level=pl.coalesce(pl.when(good).then(pl.lit(k)) for k, good in eligible.items())
            .fill_null("missing"),
            goal_history_n=pl.coalesce(pl.when(good).then(C(f"{k}_n")) for k, good in eligible.items()),
            goal_history_net_sales=pl.coalesce(pl.when(good).then(C(f"{k}_avg")) for k, good in eligible.items()),
            goal_max_reference_n=pl.max_horizontal(
                pl.when(C(f"{k}_avg") > 0).then(C(f"{k}_n")).otherwise(0) for k in LEVELS
            ),
        ))
    return prepared.join(pl.concat(batches), on="BD_PRGM_ID", how="left", validate="1:1", maintain_order="left")


def add_goal_difficulty(prepared, raw_panel):
    """Attach a sensitivity-only ratio. Keep unmatched rows, missing values and input order."""
    return add_history_net_sales(prepared, raw_panel).with_columns(
        goal_to_prior_net_sales=pl.when(C("PSAL_GOAL_AMT") > 0)
        .then(C("PSAL_GOAL_AMT") / C("goal_history_net_sales"))
    )


def _source_audit(source):
    if source is None:
        raw_root = Path(__file__).resolve().parents[1] / "data" / "raw"
        candidates = list(raw_root.glob("*/data/broadcasts.parquet"))
        if len(candidates) != 1:
            raise ValueError("Specify the released dataset directory to audit planning versions.")
        folder = candidates[0].parent
    else:
        folder = Path(source)
        if (folder / "data").is_dir():
            folder = folder / "data"
    schemas = {t: pl.read_parquet_schema(folder / f"{t}.parquet").names() for t in PLAN_TABLES}
    rows = {}
    for table in ["broadcasts", "broadcast_products"]:
        rows[table] = pl.read_parquet(folder / f"{table}.parquet", columns=["BD_PRGM_ID", "PSAL_GOAL_AMT"])
    unique = all(df["BD_PRGM_ID"].n_unique() == df.height for df in rows.values())
    joined = rows["broadcasts"].join(rows["broadcast_products"], on="BD_PRGM_ID", how="inner") if unique else None
    return {
        "audited_columns": schemas,
        "table_rows": {t: df.height for t, df in rows.items()},
        "at_most_one_row_per_broadcast_in_each_table": unique,
        "linked_programs": joined.height if joined is not None else None,
        "identical_targets": joined.select((C("PSAL_GOAL_AMT") == C("PSAL_GOAL_AMT_right")).sum()).item()
        if joined is not None else None,
        "predecision_version_verified": False,
        "reason": "편성·상품·행사 원천에 목표 입력/수정시각, 승인 이력, 지원 결정시각, 결정 전 기본안의 혜택 전제가 기록되어 있지 않다. 방송/행사 시작·종료는 적용기간이다.",
    }


def _distribution(frame, name):
    values = frame[name].drop_nulls()
    return {f"p{q}": values.quantile(q / 100, interpolation="linear") for q in (10, 25, 50, 75, 90)}


def goal_eda(enriched, source=None):
    """Describe support and test synthetic dependencies; current outcomes are diagnostic only."""
    valid = enriched.filter(C("goal_to_prior_net_sales").is_not_null())
    qty, conversion, viewers = C("SALE_EXPT_CQTY"), C("EXPT_CONV_RATE"), C("VIEWER_CNT")
    plans = enriched.filter((qty > 0) & (conversion > 0) & (viewers > 0))
    implied_views = 100.0 * qty / conversion
    checks = plans.select(
        rounded_conversion_matches=((100.0 * qty / viewers).round(2) == conversion).sum(),
        implied_viewer_count_corr=pl.corr(implied_views, viewers),
        implied_viewer_median_abs_pct_error=(100 * (implied_views / viewers - 1).abs()).median(),
        implied_viewer_max_abs_pct_error=(100 * (implied_views / viewers - 1).abs()).max(),
    ).row(0, named=True)
    correlations = {}
    for a, b in [("PSAL_GOAL_AMT", "NET_SALE_AMT"), ("PSAL_GOAL_AMT", "ORD_AMT"),
                 ("SALE_EXPT_CQTY", "ORD_CQTY"), ("EXPT_CONV_RATE", "ORDER_COUNT")]:
        response = 100.0 * C(b) / viewers if a == "EXPT_CONV_RATE" else C(b)
        label = "realized_order_conversion_pct" if a == "EXPT_CONV_RATE" else b
        correlations[f"{a}_vs_{label}"] = enriched.select(pl.corr(C(a), response)).item()
    return {
        "n": enriched.height, "positive_goal_n": enriched.filter(C("PSAL_GOAL_AMT") > 0).height,
        "covered_n": valid.height, "missing_n": enriched.height - valid.height,
        "coverage_fraction": valid.height / enriched.height if enriched.height else None,
        "min_history": MIN_HISTORY, "maturity_days": MATURITY.days, "level_keys": LEVELS,
        "reference": "평균 확정 순매출(원), 행사 유무 전체와 0원 실적 포함. 같은 SKU·채널·길이·시작시→같은 SKU·채널·길이→같은 중분류·채널·길이·시작시 순으로 3건 이상이며 양의 평균인 첫 수준을 선택한다. 분모/목표 미확보는 결측이다.",
        "history_level_counts": dict(enriched.group_by("goal_history_level").len().rows()),
        "history_n_quantiles": _distribution(valid, "goal_history_n"),
        "candidate_support_n": {str(k): enriched.filter((C("PSAL_GOAL_AMT") > 0)
                                & (C("goal_max_reference_n") >= k)).height for k in (1, 3, 5, 10)},
        "ratio_quantiles": _distribution(valid, "goal_to_prior_net_sales"),
        "goal_over_history_n": valid.filter(C("goal_to_prior_net_sales") > 1).height,
        "planning_source": _source_audit(source),
        "planning_proxy": {"n": plans.height, **checks, **correlations},
    }
