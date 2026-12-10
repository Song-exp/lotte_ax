"""Measure support for descriptive comparisons in the Stage 2 broadcast panel."""

import argparse
import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
PAIR = ["GOODS_CODE", "CHANNEL"]
ARMS = ["gift", "coupon", "points"]
ARM = "registered_benefit"
c = pl.col


def prepare(path):
    columns = [
        "BD_PRGM_ID", *PAIR, ARM, "BD_START_DT", "BD_DATE", "LIVE_YN", "CATEGORY_NM",
        "BASE_PRICE", "duration_minutes", "start_hour", "previous_gap_days", "orders_net",
        "observed_airing_number", "previous_order_count", "previous_registered_benefit",
        "return_observed",
    ]
    panel = pl.read_parquet(path, columns=columns)
    if panel["BD_PRGM_ID"].n_unique() != panel.height or panel["BD_PRGM_ID"].null_count():
        raise ValueError("Expected one row per broadcast")
    if panel.select(pl.any_horizontal(c([*PAIR, ARM, "BD_START_DT"]).is_null()).any()).item():
        raise ValueError("Missing program stratum or registered benefit")
    if set(panel[ARM].unique()) != {"none", *ARMS}:
        raise ValueError("Registered benefits differ from the stage 2 contract")
    return panel.with_columns(
        c("BD_START_DT").dt.truncate("1w").dt.date().alias("week"),
        c("BD_START_DT").dt.strftime("%YQ").add(c("BD_START_DT").dt.quarter().cast(pl.String)).alias("quarter"),
        c("BD_START_DT").dt.month().alias("month_of_year"),
        (c("start_hour") // 6).replace_strict({0: "00~06", 1: "06~12", 2: "12~18", 3: "18~24"}).alias("daypart"),
        pl.when(c("BASE_PRICE") < 50000).then(pl.lit("5만원 미만"))
          .when(c("BASE_PRICE") < 100000).then(pl.lit("5만~10만원 미만"))
          .when(c("BASE_PRICE") < 200000).then(pl.lit("10만~20만원 미만"))
          .otherwise(pl.lit("20만원 이상")).alias("price_band"),
    )


def count_arms(frame, group):
    return frame.group_by(group).agg(*[(c(ARM) == arm).sum().alias(arm) for arm in ["none", *ARMS]])


def distribution(frame, column):
    grouped = frame.group_by(ARM, column).len("episodes").with_columns(
        (c("episodes") / c("episodes").sum().over(ARM)).alias("share_within_benefit")
    )
    return grouped.sort(ARM, column).to_dicts()


def support_row(frame, keys, counts, arm, threshold):
    # Rows in other arms help define the panel universe but never enter the two-arm sample.
    shared = counts.filter((c("none") >= threshold) & (c(arm) >= threshold))
    retained = frame.filter(c(ARM).is_in(["none", arm])).join(shared.select(keys), on=keys, how="semi")
    nr = int(shared[arm].sum())
    nb = int(shared["none"].sum())
    if retained.height != nr + nb:
        raise ValueError("Overlapping cells double-count episodes")
    return {
        "benefit": arm, "min_each": threshold, "cells": shared.height,
        "products": retained["GOODS_CODE"].n_unique(), "product_channels": retained.select(PAIR).n_unique(),
        "calendar_weeks": retained["week"].n_unique(), "benefit_episodes": nr,
        "reference_episodes": nb, "benefit_retention": nr / frame[ARM].eq(arm).sum(),
        "reference_retention": nb / frame[ARM].eq("none").sum(),
    }


def comparison_support(frame):
    designs = {
        "product_channel": PAIR,
        "product_channel_duration_live": [*PAIR, "duration_minutes", "LIVE_YN"],
        "product_channel_hour_duration_live": [*PAIR, "start_hour", "duration_minutes", "LIVE_YN"],
        "product_channel_hour_duration_live_quarter": [*PAIR, "start_hour", "duration_minutes", "LIVE_YN", "quarter"],
        "product_channel_week": [*PAIR, "week"],
    }
    support = []
    for design, keys in designs.items():
        counts = count_arms(frame, keys)
        thresholds = [1, 2, 3, 5, 10] if design == "product_channel" else [1, 3, 5]
        for arm in ARMS:
            for threshold in thresholds:
                support.append({"design": design, **support_row(frame, keys, counts, arm, threshold)})
    return support


def selection(frame, counts):
    """Rank categories on available comparison pairs, without using current sales."""
    group = ["CHANNEL", "CATEGORY_NM"]
    keys = [*PAIR, "start_hour", "duration_minutes", "LIVE_YN"]
    strict = count_arms(frame, keys)
    category_lookup = frame.select(*PAIR, "CATEGORY_NM").unique()
    if category_lookup.height != counts.height:
        raise ValueError("Product category is not stable within a product-channel pair")
    result = []
    examples = []
    for arm in ARMS:
        pairs = counts.join(category_lookup, on=PAIR)
        matched = strict.filter((c(arm) > 0) & (c("none") > 0)).group_by(PAIR).agg(
            c(arm).sum().alias("matched_exposed"), c("none").sum().alias("matched_reference")
        )
        pairs = pairs.join(matched, on=PAIR, how="left").with_columns(
            c("matched_exposed", "matched_reference").fill_null(0)
        )
        summary = pairs.group_by(group).agg(
            pl.len().alias("product_channels"),
            ((c(arm) > 0) & (c("none") > 0)).sum().alias("both"),
            ((c(arm) >= 5) & (c("none") >= 5)).sum().alias("five_each"),
            (c("matched_exposed") > 0).sum().alias("hour_duration_live_both"),
            c("matched_exposed", "matched_reference").sum(),
            c(arm).sum().alias("all_benefit_episodes"), c("none").sum().alias("all_reference_episodes"),
        ).sort(["hour_duration_live_both", "matched_exposed", *group], descending=[True, True, False, False])
        result.extend(summary.with_columns(pl.lit(arm).alias("benefit")).to_dicts())
        chosen = pairs.filter(c("matched_exposed") > 0).with_columns(
            pl.min_horizontal("matched_exposed", "matched_reference").alias("smaller_arm")
        ).sort(["smaller_arm", "matched_exposed", *PAIR], descending=[True, True, False, False]).head(3)
        examples.extend(chosen.select(*PAIR, "CATEGORY_NM", "matched_exposed", "matched_reference",
                                     pl.lit(arm).alias("benefit")).to_dicts())
    return result, examples


def assignment_balance(frame, counts):
    """Describe observed scheduling differences within repeatable product-channel pairs."""
    rows = []
    for arm in ARMS:
        shared = counts.filter((c(arm) > 0) & (c("none") > 0))
        sample = frame.join(shared.select(PAIR), on=PAIR, how="semi").filter(c(ARM).is_in(["none", arm]))
        for name in ["BASE_PRICE", "duration_minutes", "start_hour", "observed_airing_number",
                     "previous_gap_days", "previous_order_count"]:
            stats = sample.group_by(ARM).agg(c(name).mean().alias("mean"), c(name).median().alias("median"),
                                             c(name).var().alias("variance"), c(name).count().alias("valid"),
                                             pl.len().alias("episodes")).to_dicts()
            stats = {row[ARM]: row for row in stats}
            exposed, ref = stats[arm], stats["none"]
            scale = math.sqrt((exposed["variance"] + ref["variance"]) / 2)
            rows.append({
                "benefit": arm, "column": name,
                "exposed_mean": exposed["mean"], "reference_mean": ref["mean"],
                "exposed_median": exposed["median"], "reference_median": ref["median"],
                "exposed_valid": exposed["valid"], "reference_valid": ref["valid"],
                "exposed_missing": exposed["episodes"] - exposed["valid"],
                "reference_missing": ref["episodes"] - ref["valid"],
                "standardized_difference": (exposed["mean"] - ref["mean"]) / scale if scale else None,
            })
    return rows


def within_cell_noise(controls, keys):
    repeated = controls.with_columns(pl.len().over(keys).alias("n")).filter(c("n") >= 2)
    deviations = repeated.select(c("orders_net") - c("orders_net").mean().over(keys)).to_series()
    cells = repeated.select(keys).n_unique()
    df = repeated.height - cells
    return {
        "none_episodes": controls.height, "repeated_none_episodes": repeated.height,
        "repeated_cells": cells, "residual_df": df,
        "sd": math.sqrt(float(deviations.dot(deviations)) / df) if df else None,
    }


def pilot_precision(frame, support):
    """Planning scale for on-air registered-offer contrasts, independent of observed arm means."""
    start = frame["BD_DATE"].min()
    stop = start + timedelta(days=14)
    pilot = frame.filter((c("BD_DATE") >= start) & (c("BD_DATE") < stop) & c("return_observed"))
    controls = pilot.filter(c(ARM) == "none").with_columns(c("orders_net").cast(pl.Float64))
    base = within_cell_noise(controls, PAIR)
    sigma = base["sd"]
    critical = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)
    registered_durations = frame.filter(c(ARM) != "none")["duration_minutes"].unique().sort().to_list()
    format_controls = controls.filter(c("duration_minutes").is_in(registered_durations))
    format_noise = within_cell_noise(format_controls, [*PAIR, "duration_minutes", "LIVE_YN"])

    def mde(n_exposed, n_ref):
        return critical * sigma * math.sqrt(1 / n_exposed + 1 / n_ref) if sigma is not None and min(n_exposed, n_ref) > 0 else None

    return {
        "start": str(start), "end_exclusive": str(stop), "mature_pilot_episodes": pilot.height,
        "none_episodes": controls.height, "repeated_none_episodes": base["repeated_none_episodes"],
        "repeated_pairs": base["repeated_cells"], "residual_df": base["residual_df"],
        "pooled_within_pair_sd_net_orders": sigma,
        "registered_format_sensitivity": {
            "eligible_duration_minutes": registered_durations, **format_noise,
            "n50_each_mde": critical * format_noise["sd"] * math.sqrt(2 / 50) if format_noise["sd"] is not None else None,
            "note": "실제 등록 행사에 등장하는 길이로 첫 14일 대조 회차를 제한하고, 상품·채널·길이·생/재방송 내 변동성 사용. 반복 셀이 적으므로 불확실하다.",
        },
        "outcome": "방송 귀속 순주문 건수. 반품 관측창이 충족된 첫 14일 등록 행사 없는 회차.",
        "assumptions": "동일 상품·채널에 등록 행사 없는 회차가 2회 이상일 때 회차 순주문에서 상품·채널 평균을 뺀 잔차의 합동 표준편차. "
                       "양측 5%, 검정력 80%, 독립·등분산인 두 집단의 정규근사 MDE(건/회차). 상품·주 반복 상관, 선택 편향, 다중 비교를 반영하지 않은 설계 참고치.",
        "balanced_scenarios": [{"n_each": n, "mde_net_orders": mde(n, n)} for n in [20, 50, 100, 200]],
        "on_supported_episodes": [
            {"design": row["design"], "benefit": row["benefit"], "benefit_episodes": row["benefit_episodes"],
             "reference_episodes": row["reference_episodes"],
             "mde_net_orders": mde(row["benefit_episodes"], row["reference_episodes"])}
            for row in support if row["min_each"] == 1
            and row["design"] in {"product_channel", "product_channel_hour_duration_live"}
        ],
        "original_power_status": "사전 카드 제공·무혜택·7일 결과 미관측. 사전 주 비교의 효과 표준편차와 MDE를 계산할 수 없다.",
    }


def analyze(frame):
    counts = count_arms(frame, PAIR)
    support = comparison_support(frame)
    categories, examples = selection(frame, counts)
    single_arm = counts.with_columns(
        pl.sum_horizontal(*[(c(arm) > 0).cast(pl.UInt8) for arm in ["none", *ARMS]]).alias("n_distinct_arms")
    )
    return {
        "universe": {"broadcasts": frame.height, "products": frame["GOODS_CODE"].n_unique(), "product_channels": counts.height,
                     "calendar_weeks": frame["week"].n_unique(), "period": [str(frame["BD_DATE"].min()), str(frame["BD_DATE"].max())],
                     "note": "LIVE·ONETV 회차당 대표 상품 1개. 등록 행사 없음에는 실제 카드 청구할인 발생 회차 포함."},
        "by_benefit_channel": frame.group_by(ARM, "CHANNEL").agg(pl.len().alias("episodes"),
                               c("GOODS_CODE").n_unique().alias("products"), c("week").n_unique().alias("calendar_weeks"))
                               .sort(ARM, "CHANNEL").to_dicts(),
        "pair_coverage": {
            "by_number_of_types": single_arm.group_by("n_distinct_arms").len("pairs").sort("n_distinct_arms").to_dicts(),
            "pairs_only_observed_in": {arm: single_arm.filter((c("n_distinct_arms") == 1) & (c(arm) > 0)).height
                                       for arm in ["none", *ARMS]},
            "one_episode_pairs": counts.filter(pl.sum_horizontal("none", *ARMS) == 1).height,
        },
        "overlap": support,
        "selection_by_category_channel": categories,
        "example_product_channels": examples,
        "distributions": {name: distribution(frame, name) for name in [
            "CHANNEL", "CATEGORY_NM", "price_band", "month_of_year", "quarter", "daypart", "start_hour", "duration_minutes", "LIVE_YN"]},
        "assignment_balance": assignment_balance(frame, counts),
        "history_transitions": frame.group_by("previous_registered_benefit", ARM).len("episodes")
                                    .sort("previous_registered_benefit", ARM).to_dicts(),
        "precision": pilot_precision(frame, support),
        "interpretation": [
            "겹침 표에서 cells는 각 설계의 한 조합, min_each는 조합 내 각 비교군이 채울 최소 회차 수다. retention 분모는 해당 행사의 전체 회차 또는 등록 행사 없는 전체 회차다.",
            "시간대 표의 구간은 시작시각 기준, 시작 포함·종료 제외다. 더 엄격한 표에서는 시작 시(hour), 방송 길이(분), 생/재방송 여부, 달력 분기를 정확히 맞춘다.",
            "관측 배정 차이 표는 같은 상품·채널에 양쪽 이력이 있는 회차들의 회차 가중 기술통계다. 유효값만 사용하며 해당 회차의 결과는 넣지 않는다. 직전 주문 실적은 당시 공개·집계 지연을 추가 확인해야 한다.",
            "후보 상품·채널은 형식과 시작 시가 같은 비교 셀에서 양쪽 회차 수 중 작은 값이 큰 순서다. 상품 선택에 현재 회차의 실적을 사용하지 않았다.",
            "상품·주 반복, 편성 확정·혜택 결정 시점·배정 사유·쇼호스트·카드 사전 조건·분담 약정의 미관측으로 등록 행사별 비교는 탐색이다. 같은 상품을 반복 관측한 회차 수는 독립 상품 수와 다르다.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DATA / "stage2_broadcast_panel.parquet")
    parser.add_argument("--output", type=Path, default=DATA / "stage3_design_eda.json")
    args = parser.parse_args()
    frame = prepare(args.panel)
    report = analyze(frame)
    with args.panel.open("rb") as handle:
        report["panel_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Retain the actual candidate cells so a later comparison can recover its denominator.
    keys = [*PAIR, "CATEGORY_NM", "start_hour", "duration_minutes", "LIVE_YN"]
    cell_counts = count_arms(frame, keys)
    candidates = cell_counts.filter((c("none") > 0) & pl.any_horizontal(c(ARMS) > 0)).sort(keys)
    for arm in ARMS:
        ref = next(r for r in report["overlap"] if r["design"] == "product_channel_hour_duration_live"
                   and r["benefit"] == arm and r["min_each"] == 1)
        shared = candidates.filter(c(arm) > 0)
        if (shared.height, shared[arm].sum(), shared["none"].sum()) != (
            ref["cells"], ref["benefit_episodes"], ref["reference_episodes"]
        ):
            raise ValueError(f"Candidate list differs from the support report: {arm}")
    list_path = args.output.with_name(args.output.stem + "_cells.parquet")
    candidates.write_parquet(list_path)
    report["candidate_file"] = list_path.name
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{frame.height:,} broadcasts; {len(report['overlap'])} support checks")


if __name__ == "__main__":
    main()
