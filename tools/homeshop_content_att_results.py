"""Treated-weighted, factual promotion contrasts for each home-shopping content type."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import polars as pl

from homeshop_candidate_study import save_json
from homeshop_content_models import RATES
from homeshop_content_online import build_panel, GRAIN, STRATUM
from homeshop_content_tv import eligible_airings, with_net_units
from homeshop_control_definition import classify_controls
from homeshop_control_overlap import SLOT_QUARTER


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
C = pl.col
OUTCOMES = ("net_units", "profit", "gross_units")
TV_KEYS = [*SLOT_QUARTER, "CATEGORY_NM"]
ONLINE_KEYS = [*STRATUM, "CATEGORY_NM"]
DRAW_COUNT = 3000


def contrasts(online):
    arm = C("registered_benefit")
    none = arm == "none"
    registered = ~none
    if online:
        yield "promo", "등록 행사 − 미등록", registered, none
    else:
        yield "promo", "운영상 프로모션 O − X", ~C("is_control"), C("is_control")
        yield "registered", "등록 행사 − 미등록 (양쪽 카드 허용)", registered, none
        yield "card_only", "미등록·청구할인 실현 − 미등록·청구할인 0원", none & (C("CARD_RQT_DC_AMT") > 0), C("is_control")
    for kind, rates in RATES.items():
        for rate in rates:
            name = "쿠폰" if kind == "coupon" else "구매 적립"
            offered = ((arm == kind) & (C("DC_SAVU_RATE") == rate)).fill_null(False)
            yield f"{kind}{rate}", f"{name} {rate}% 등록 − 미등록", offered, none
    yield "gift", "사은품 등록 − 미등록", arm == "gift", none


def effects(cells, cluster_key, online):
    terms = [f"{y}_{side}" for y in OUTCOMES for side in ("control", "treated")]
    grouped = cells.group_by(cluster_key).agg(
        C("n_treated").sum(), *[(C(k) * C("n_treated")).sum().alias(k) for k in terms]
    ).sort(cluster_key)
    weights = grouped["n_treated"].to_numpy()
    totals = grouped.select(terms).to_numpy()
    n = len(weights)
    # Single-quarter deletion preserves the correlations among its days, categories and campaigns.
    # Its range describes period sensitivity, with no confidence-level interpretation.
    omitted = None
    samples = None
    if n > 1:
        omitted = (totals.sum(axis=0) - totals) / (weights.sum() - weights)[:, None]
        if not online:
            draws = np.random.default_rng(2873).multinomial(n, np.full(n, 1 / n), size=DRAW_COUNT)
            samples = (draws @ totals) / (draws @ weights)[:, None]
    results = {}
    for i, outcome in enumerate(OUTCOMES):
        lo, hi = 2 * i, 2 * i + 1
        control, treated = (totals[:, [lo, hi]].sum(axis=0) / weights.sum()) if n else (None, None)
        diff = float(treated - control) if n else None
        ci = np.quantile(samples[:, hi] - samples[:, lo], [.025, .975]).tolist() if samples is not None else None
        limits = None
        if omitted is not None:
            without = omitted[:, hi] - omitted[:, lo]
            limits = [float(without.min()), float(without.max())]
        results[outcome] = dict(control=control, treated=treated, att=diff,
                                lift_pct=100 * diff / control if n and control > 0 else None,
                                ci95=ci, sensitivity=limits)
    return n, results


def estimate(channel, frame, code, name, treated, control, online):
    keys = ONLINE_KEYS if online else TV_KEYS
    cluster_key = "quarter" if online else "GOODS_CODE"
    pop = frame.filter(treated | control).with_columns(treated=treated)
    if any(pop.select(C(*keys, *OUTCOMES, "treated").null_count()).row(0)):
        raise ValueError(f"Incomplete matched variables: {channel} {code}")
    if frame.filter(treated & control).height:
        raise ValueError(f"Overlapping arms: {channel} {code}")
    treated = C("treated")
    n1 = int(pop["treated"].sum())
    n0 = len(pop) - n1
    cells = pop.group_by(keys).agg(
        treated.sum().alias("n_treated"), (~treated).sum().alias("n_control"),
        *[C(y).filter(side).mean().alias(f"{y}_{suffix}") for y in OUTCOMES
          for side, suffix in ((~treated, "control"), (treated, "treated"))]
    ).filter((C("n_control") > 0) & (C("n_treated") > 0))
    treated_n = int(cells["n_treated"].sum())
    control_n = int(cells["n_control"].sum())
    n_clusters, outcomes = effects(cells, cluster_key, online)
    matched = pop.join(cells.select(keys), on=keys, how="semi")
    if len(matched) != treated_n + control_n or treated_n > n1 or control_n > n0:
        raise ValueError(f"Matched arm counts failed: {channel} {code}")
    campaign_count = matched.filter(C("treated"))["ELIGIBLE_PROMO_CODE"].drop_nulls().n_unique()
    return dict(channel=channel, contrast=code, label=name, eligible_control=n0, eligible_treated=n1,
                n_control=control_n, n_treated=treated_n, coverage_pct=100 * treated_n / n1 if n1 else None,
                blocks=len(cells), clusters=n_clusters, cluster_unit="연도분기" if online else "SKU",
                matched_registered_campaigns=campaign_count, outcomes=outcomes)


def validate_reference(archive, estimates, tv_reference):
    for source, code in (("promo_contrasts", "promo"), ("contrasts", "coupon5")):
        aggregate = [tv_reference[code], *(r for r in estimates if r["channel"] in ("EC", "ETV") and r["contrast"] == code)]
        for row in aggregate:
            old = next(r for r in archive[source] if r["scope"] == row["channel"] and r["variant"] == "baseline")
            if any(row[key] != old[key] for key in ("blocks", "n_control", "n_treated")):
                raise ValueError(f"Support differs from archived {row['channel']} {code}")
            for y in ("net_units", "profit"):
                np.testing.assert_allclose(row["outcomes"][y]["att"], old[f"delta_{y}"], rtol=1e-12, atol=1e-8)
        tv = [r for r in estimates if r["contrast"] == code and r["channel"] in ("LIVE", "ONETV")]
        for field in ("blocks", "n_control", "n_treated"):
            assert sum(r[field] for r in tv) == tv_reference[code][field]
        for y in OUTCOMES:
            if tv_reference[code]["n_treated"]:
                att = sum(r["outcomes"][y]["att"] * r["n_treated"] for r in tv if r["n_treated"]) / tv_reference[code]["n_treated"]
                np.testing.assert_allclose(att, tv_reference[code]["outcomes"][y]["att"], rtol=1e-12, atol=1e-8)


def run(directory=DATA, source=SOURCE):
    broadcasts = pl.read_parquet(directory / "stage2_broadcast_panel.parquet")
    tv = classify_controls(with_net_units(eligible_airings(broadcasts))).filter(C("return_observed")).with_columns(
        quarter=C("BD_START_DT").dt.truncate("1q"), net_units=C("net_units_derived"),
        profit=C("CONTB_PRFT_AMT"), gross_units=C("ORD_CQTY"))
    web = build_panel(source).filter(C("return_observed")).with_columns(
        net_units=C("sample_net_units"), profit=C("sample_profit_krw"), gross_units=C("sample_units"))
    if tv["BD_PRGM_ID"].n_unique() != len(tv) or web.select(GRAIN).n_unique() != len(web):
        raise ValueError("One factual row is required per broadcast or channel/category/day")
    estimates = []
    for channel in ("LIVE", "ONETV", "EC", "ETV"):
        online = channel in ("EC", "ETV")
        panel = (web if online else tv).filter(C("CHANNEL") == channel)
        estimates.extend(estimate(channel, panel, *args, online) for args in contrasts(online))
    tv_reference = {args[0]: estimate("TV", tv, *args, False)
                    for args in contrasts(False) if args[0] in ("promo", "coupon5")}
    archive = json.loads((directory / "stage1_candidate_study.json").read_text(encoding="utf-8"))
    validate_reference(archive, estimates, tv_reference)
    dates = {"TV": tv["BD_START_DT"].dt.date(), "online": web["DATE"]}
    return dict(estimates=estimates, tv_reference=tv_reference,
                observations={k: [v.min().isoformat(), v.max().isoformat()] for k, v in dates.items()},
                method=dict(tv_keys=TV_KEYS, online_keys=ONLINE_KEYS, tv_bootstrap_draws=DRAW_COUNT,
                            tv_ci="SKU 전체 묶음 복원추출 3,000회, 백분위 95% 구간. SKU 간 독립을 가정.",
                            online_sensitivity="공통 지지에서 연도분기를 하나씩 제외한 ATT 최솟값·최댓값. 신뢰구간은 산출하지 않음.",
                            denominator="21일 추적한 적격 처치 행 중 같은 층에 대조가 있던 처치 행 비율."))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    result = run(args.data, args.source)
    path = args.data / "stage2_content_att.json"
    save_json(result, path)
    print(path)
