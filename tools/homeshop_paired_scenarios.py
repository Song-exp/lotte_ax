"""같은 방송의 고정 편성에 두 쿠폰·적립 조건을 대입하는 회고적 예측."""

import argparse
from datetime import datetime
import json
import math

import polars as pl
from threadpoolctl import threadpool_limits

from homeshop_benefit_depth import basket_benefit
from homeshop_dose_regression import (
    ZERO_METHOD, DEVELOPMENT, FINAL, MATURITY, DOSES, SLOT, C, DoseModels,
    add_history, evaluate_period, select_methods, split,
)


def bracket(rates, rate):
    """무제공은 별도 집단이며 양수 관측 요율 사이에서만 보간한다."""
    if rate == 0:
        return [0]
    left = [r for r in rates if r <= rate]
    right = [r for r in rates if r >= rate]
    return sorted({max(left), min(right)}) if left and right else []


def support_counts(pool, case, rates):
    if not rates:
        return None
    names = [f"r{r}" for r in rates]
    cells = pool.group_by([*SLOT, "quarter"]).agg([
        (C("scenario_rate") == r).sum().alias(name) for r, name in zip(rates, names)
    ]).filter(pl.all_horizontal([C(name) > 0 for name in names]))
    local = cells.join(case.select(SLOT), on=SLOT, how="semi")
    return {
        "rates_pct": rates,
        "historical_quarter_cells": cells.height,
        "historical_products": cells["GOODS_CODE"].n_unique(),
        "broadcasts_by_rate": {str(r): int(cells[name].sum()) for r, name in zip(rates, names)},
        "same_product_and_slot_historical_quarter_cells": local.height,
    }


def plan_row(case, division, cap):
    return case.with_columns(pl.lit(division).alias("coupon_class"), pl.lit(cap).alias("MAX_DC_SAVU_AMT"))


def values(array):
    return {"net_orders": float(array[0]), "contribution_profit_krw": float(array[1])}


def difference(a, b):
    return {key: b[key] - a[key] for key in a}


def score_pair(training, case, kind, baseline_rate, candidate_rate, selected, *,
               coupon_division="MD", offer_model=None, card_zero=False):
    """Score exactly one prepared broadcast with past-only training including unregistered rows.

    selected contains per-outcome methods for this kind. offer_model, if supplied,
    is a positive-dose model fitted on this training cutoff with all card outcomes.
    A zero-rate contrast requires separately fitted card-zero cohorts.
    """
    if case.height != 1 or kind not in DOSES:
        raise ValueError("한 회차와 coupon 또는 points를 지정하세요.")
    if not all(math.isfinite(r) and r >= 0 for r in (baseline_rate, candidate_rate)):
        raise ValueError("요율은 0 이상의 유한한 % 단위여야 합니다.")
    if kind == "coupon" and coupon_division not in {"MD", "PL", "MK"}:
        raise ValueError("쿠폰 구분은 MD, PL, MK 중 하나입니다.")
    if training.filter(C("registered_benefit") == "none").is_empty():
        raise ValueError("대조 회차를 포함한 학습 패널이 필요합니다.")
    start = case["BD_START_DT"][0]
    decision = datetime(start.year, start.month, 1)
    if training["BD_END_DT"].max() > decision - MATURITY:
        raise ValueError("사전 이력에 해당 방송 월초까지 21일 성숙하지 않은 실적이 섞였습니다.")

    strict = 0 in (baseline_rate, candidate_rate)
    zero_card_cohort = strict or card_zero
    division = coupon_division if kind == "coupon" else "none"
    positive = training.filter(C("registered_benefit") == kind)
    if zero_card_cohort:
        positive = positive.filter(C("CARD_RQT_DC_AMT") == 0)
    eligible = positive.filter(C("coupon_class") == division)
    controls = training.filter((C("registered_benefit") == "none") & (C("CARD_RQT_DC_AMT") == 0))
    rated = eligible.with_columns(C("DC_SAVU_RATE").cast(pl.Int32).alias("scenario_rate"))
    if strict:
        rated = pl.concat([rated, controls.with_columns(pl.lit(0).alias("scenario_rate"))], how="vertical_relaxed")
    rated = rated.with_columns(quarter=C("BD_START_DT").dt.truncate("1q"))
    rates = sorted(int(x) for x in eligible["DC_SAVU_RATE"].unique())
    model_rates = sorted(int(x) for x in positive["DC_SAVU_RATE"].unique())
    bounds = [bracket(model_rates, r) for r in (baseline_rate, candidate_rate)]
    levels = sorted(set(bounds[0] + bounds[1])) if all(bounds) else []
    caps = eligible["MAX_DC_SAVU_AMT"].drop_nulls().unique().to_list()
    out = {
        "broadcast_id": int(case["BD_PRGM_ID"][0]), "kind": kind, "coupon_division": division,
        "base_rate_pct": baseline_rate, "proposal_rate_pct": candidate_rate,
        "card_basis": ("양쪽 모두 청구할인 실현 0원" if zero_card_cohort else "등록 요율 비교, 양쪽 카드 실현 여부 전체"),
        "decision_inputs": case.select("GOODS_CODE", "CHANNEL", "start_hour", "EXPT_RUN_MTIME",
                                       "BASE_PRICE", "CATEGORY_NM").row(0, named=True),
        "latest_training_end": training["BD_END_DT"].max().isoformat(),
        "cohort_counts": {"strict_unregistered": controls.height, "positive_model": positive.height,
                          "positive_same_division": eligible.height},
        "support": support_counts(rated, case, levels),
        "supported_observed_rates_pct": rates, "cap_krw": caps[0] if len(caps) == 1 else None,
        "method": {"positive": selected, "zero": ZERO_METHOD if strict else None},
        "observed_strict_effect": None, "broad_cohort_forecast": None,
    }
    if strict:
        out["registration_support_by_rate"] = [support_counts(rated, case, [0, r]) for r in rates]
    if strict and controls.is_empty():
        out["status"] = "21일 성숙한 엄격 대조군 없음"
        return out
    if not levels or any(r != 0 and r not in rates for r in levels) or (any(r > 0 for r in levels) and len(caps) != 1):
        out["status"] = "요청 조건의 양쪽 등록 요율 또는 공통 상한을 과거 자료에서 확인할 수 없음"
        return out
    # Historical plans identify the registered component only. Missing card and
    # display terms cannot be inferred from the observed result of this airing.
    price = int(case["BASE_PRICE"][0])
    prefix = "coupon" if kind == "coupon" else "points"
    cap = caps[0] if len(caps) == 1 else None
    out["registered_offer_features"] = {
        "scope": "본품 1개 · BASE_PRICE 기준 · 등록 혜택만 반영. 전체 카드 제공 조건과 화면 표시율은 미확인.",
        "baseline": basket_benefit(price, **{prefix + "_pct": baseline_rate, prefix + "_cap_krw": cap}),
        "proposal": basket_benefit(price, **{prefix + "_pct": candidate_rate, prefix + "_cap_krw": cap}),
    }
    estimates = {}
    with threadpool_limits(limits=1):
        if strict:
            # One observed state, unregistered and card-zero. The constant 0 here
            # encodes absence for the common blind model, outside the dose curve.
            control_model = DoseModels(controls.with_columns(
                pl.lit(0).alias("DC_SAVU_RATE"), pl.lit(0).alias("MAX_DC_SAVU_AMT")), methods=[ZERO_METHOD])
            estimates[0] = values(control_model.predict(plan_row(case, "none", 0), 0)[ZERO_METHOD][0])
        positive_rates = sorted({r for r in (baseline_rate, candidate_rate, *levels) if r > 0})
        if positive_rates:
            model = (DoseModels(positive, methods=selected.values())
                     if zero_card_cohort or offer_model is None else offer_model)
            proposed = plan_row(case, division, caps[0])
            for rate in positive_rates:
                predicted = model.predict(proposed, rate)
                estimates[rate] = values([predicted[selected["net"]][0, 0],
                                          predicted[selected["profit"]][0, 1]])
    base, proposal = estimates[baseline_rate], estimates[candidate_rate]
    out["broad_cohort_forecast"] = {"baseline": base, "proposal": proposal, "delta": difference(base, proposal)}
    if baseline_rate == 0 and candidate_rate > 0:
        low = bounds[1][0]
        out["broad_cohort_forecast"]["decomposition"] = {
            "anchor_rate_pct": low, "anchor_forecast": estimates[low],
            "zero_to_offered_anchor": difference(base, estimates[low]),
            "offered_anchor_to_proposal": difference(estimates[low], proposal),
        }
    out["status"] = "model_only"
    out["interpretation"] = (
        "고정한 방송 조건에서 과거 집단별 모형이 예측한 순주문·실현 공헌이익입니다. "
        "모든 회차는 실제 집행안 한 가지의 실적만 제공합니다. 미관측 요율은 가정이 포함된 추정입니다. "
        + ("카드할인 실현 0원은 사후 판정입니다. 카드 사전 미제공을 확정할 수 없습니다. "
           "양수 요율 모형의 선택 규칙은 전체 등록 방송에서 정해 카드 0원 집단에 적용했습니다." if zero_card_cohort else
           "양쪽에 카드할인 실현 회차가 포함됩니다. 미등록 추가지원과 기존 쿠폰 증액은 다른 비교입니다.")
    )
    return out


def forecasts(panel, broadcast_id, kind, pairs, coupon_division="MD", *, card_zero=False):
    target = panel.filter(C("BD_PRGM_ID") == broadcast_id)
    if target.height != 1:
        raise ValueError("40·60분 LIVE·ONETV 방송 ID를 찾을 수 없습니다.")
    date = target["BD_START_DT"][0]
    month = datetime(date.year, date.month, 1)
    cutoff = min(month, FINAL)
    # Freeze the model and feature history at the published August evaluation cutoff.
    prepared = add_history(panel, cutoff, all_rows=True)
    train = prepared.filter(C("return_observed") & (C("BD_END_DT") <= cutoff - MATURITY))
    case = prepared.filter(C("BD_PRGM_ID") == broadcast_id)
    if train.filter(C("registered_benefit") == "none").is_empty():
        return [{"forecast_cutoff": cutoff.isoformat(), "broadcast_id": broadcast_id, "kind": kind,
                 "base_rate_pct": base, "proposal_rate_pct": proposal,
                 "broad_cohort_forecast": None, "status": "월초에 21일 성숙한 미등록 방송 이력 없음"}
                for base, proposal in pairs]
    if month >= FINAL:
        dev = add_history(panel, DEVELOPMENT)
        training, evaluation = split(dev, DEVELOPMENT, FINAL - MATURITY)
        selected = select_methods(evaluate_period(training, evaluation, "development"))[kind]
        selection = "5~7월 개발기간의 요율 숨김 검증에서 선정한 방법"
    else:
        selected = {"net": "continuous_ridge", "profit": "continuous_ridge"}
        selection = "개발 종료 전 방송은 사전 고정 연속 요율 릿지"
    results = []
    for base, proposal in pairs:
        result = score_pair(train, case, kind, base, proposal, selected, coupon_division=coupon_division, card_zero=card_zero)
        result.update(forecast_cutoff=cutoff.isoformat(), method_selection=selection)
        results.append(result)
    return results


if __name__ == "__main__":
    from build_homeshop_stage1_eda import DATA, SOURCE, load_panel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broadcast-id", type=int, default=199443)
    parser.add_argument("--kind", choices=DOSES, default="coupon")
    parser.add_argument("--base-rate", type=float, action="append", help="기준 요율(%), 여러 번 지정 가능")
    parser.add_argument("--proposal-rate", type=float, help="제안 요율(%)")
    parser.add_argument("--coupon-division", choices=["MD", "PL", "MK"], default="MD")
    parser.add_argument("--card-zero", action="store_true", help="양수 요율끼리 비교할 때도 청구할인 실현 0원 집단으로 제한")
    args = parser.parse_args()
    low, target = (7, 8) if args.kind == "coupon" else (3, 4)
    alternatives = [(base, target if args.proposal_rate is None else args.proposal_rate)
                    for base in (args.base_rate if args.base_rate is not None else [0, low])]
    panel, _ = load_panel(DATA, SOURCE)
    with threadpool_limits(limits=1):
        answer = forecasts(panel, args.broadcast_id, args.kind, alternatives, args.coupon_division, card_zero=args.card_zero)
    print(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False))
