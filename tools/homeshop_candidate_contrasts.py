"""Sensitivity of factual promotion contrasts to tighter content-level matching."""

import polars as pl

from homeshop_content_online import GRAIN, STRATUM
from homeshop_content_tv import eligible_airings, with_net_units
from homeshop_control_definition import classify_controls
from homeshop_control_overlap import SLOT_QUARTER
from homeshop_relative_price import RATIO


C = pl.col
OUTCOMES = ["net_units", "profit"]


def _shared(data, keys):
    cells = data.group_by(keys).agg(
        C("treated").sum().alias("n_treated"), (~C("treated")).sum().alias("n_control"),
        *[(C(y).filter(C("treated")).mean() - C(y).filter(~C("treated")).mean()).alias(y)
          for y in OUTCOMES],
    )
    return cells.filter((C("n_treated") > 0) & (C("n_control") > 0))


def _att(cells):
    # Each treated content unit has equal weight across the shared strata.
    return cells.select(
        pl.len().alias("blocks"), C("n_control", "n_treated").sum(),
        *[pl.when(C("n_treated").sum() > 0)
          .then((C(y) * C("n_treated")).sum() / C("n_treated").sum())
          .alias("delta_" + y) for y in OUTCOMES],
    ).row(0, named=True)


def _variants(frame, scope, keys, variants):
    cohort = frame.filter(C("return_observed"))
    if any(cohort.select(C(*OUTCOMES, "treated").null_count()).row(0)):
        raise ValueError("Factual comparisons require observed assignments and both outcomes on every eligible row")
    results = []
    for variant, additional in variants.items():
        refined_keys = [*keys, *additional]
        pool = cohort.drop_nulls(refined_keys)
        shared = _shared(pool, refined_keys)
        matched = _att(shared)
        retained = pool.join(shared.select(refined_keys), on=refined_keys, how="semi")
        original = _att(_shared(retained, keys)) if additional else matched
        if matched["n_control"] != original["n_control"] or matched["n_treated"] != original["n_treated"]:
            raise ValueError("The baseline regrouping did not retain the same factual observations")
        results.append({
            "scope": scope, "variant": variant, **matched,
            "retained_baseline_blocks": original["blocks"],
            "retained_baseline_net_units": original["delta_net_units"],
            "retained_baseline_profit": original["delta_profit"],
        })
    return results


def run(tv_enriched, online_enriched, phase_col="festival_window", *, question="coupon5"):
    """Estimate matched-cell ATT and regroup retained observations using the original strata.

    "coupon5" contrasts 5% registered coupons vs. no registration, allowing
    realized card discounts on both sides. "promo" includes realized card-only
    benefits in TV treatment, while online assignment uses registration alone.
    """
    tv = with_net_units(eligible_airings(tv_enriched)).with_columns(
        quarter=C("BD_START_DT").dt.truncate("1q"), price_at_or_above_peer_median=C(RATIO) >= 1,
    ).with_columns(net_units=C("net_units_derived"), profit=C("CONTB_PRFT_AMT"))
    online = online_enriched.with_columns(net_units=C("sample_net_units"), profit=C("sample_profit_krw"))
    if tv["BD_PRGM_ID"].n_unique() != tv.height or online.select(pl.struct(GRAIN).n_unique()).item() != online.height:
        raise ValueError("Each observation must be a unique TV broadcast or online channel, category and day")
    registered = C("registered_benefit") != "none"
    if question == "promo":
        tv = classify_controls(tv).with_columns(treated=~C("is_control"))
        online = online.with_columns(treated=registered)
    elif question == "coupon5":
        coupon = ((C("registered_benefit") == "coupon") & (C("DC_SAVU_RATE") == 5)).fill_null(False)
        tv = tv.filter(~registered | coupon).with_columns(treated=coupon)
        online = online.filter(~registered | coupon).with_columns(treated=coupon)
    else:
        raise ValueError(f"Unknown promotion contrast {question!r}")
    price = ["price_at_or_above_peer_median"]
    tv_keys = list(dict.fromkeys(["CHANNEL", "EXPT_RUN_MTIME", "LIVE_YN", "CATEGORY_NM", *SLOT_QUARTER]))
    online_keys = list(dict.fromkeys(["CHANNEL", "CATEGORY_NM", *STRATUM]))
    records = _variants(tv, "TV", tv_keys, {
        "baseline": [], "price": price, "calendar": [phase_col], "price_calendar": [*price, phase_col],
    })
    for channel in ("EC", "ETV"):
        records.extend(_variants(online.filter(C("CHANNEL") == channel), channel, online_keys,
                                 {"baseline": [], "calendar": [phase_col]}))
    return records
