"""Chronological online forecast check and factual promotion contrasts by sales content."""

from datetime import date, timedelta
from math import cos, pi, sin

import numpy as np
import polars as pl
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from homeshop_content_online import FOLLOWUP_DAYS, STRATUM
from homeshop_content_tv import eligible_airings, with_net_units
from homeshop_control_overlap import SLOT_QUARTER


C = pl.col
FINAL = date(2026, 8, 1)
ONLINE_TARGETS = ["sample_net_units", "sample_profit_krw"]
RATES = {"coupon": [5, 7, 10, 12, 15], "points": [3, 5, 7]}
LABELS = {"coupon": "즉시할인", "points": "구매적립", "gift": "사은품", "card_only": "미등록·카드 실현"}


def online_design(frame, include_offer):
    columns = ["CHANNEL", "MGROUP", "weekday", "DATE", "registered_benefit", "DC_SAVU_RATE",
               "MAX_DC_SAVU_AMT", "COUPON_DIV_CODE", "OPRI"]
    result = []
    for channel, category, weekday, day, arm, rate, cap, coupon_class, gift_value in frame.select(columns).iter_rows():
        content = f"{channel}/{category}"
        season = 2 * pi * (day.timetuple().tm_yday - 1) / 365.25
        features = {"content": content, "weekday": str(weekday), "content_weekday": f"{content}/{weekday}",
                    "season_sin": sin(season), "season_cos": cos(season)}
        if include_offer:
            features.update(arm=arm, content_arm=f"{content}/{arm}")
            if arm in RATES:
                features[f"rate/{arm}"] = rate / 10
                features[f"rate/{content}/{arm}"] = rate / 10
                features[f"cap/{arm}"] = cap / 10_000
            if arm == "coupon":
                features["coupon_class"] = coupon_class or "unknown"
            if arm == "gift":
                features["gift_face_value"] = gift_value / 10_000
                features[f"gift_face_value/{content}"] = gift_value / 10_000
        result.append(features)
    return result


def online_forecast(panel):
    """Fit on observed days with a 21-day outcome window completed before the split."""
    mature = panel.filter(C("return_observed"))
    train = mature.filter(C("DATE") < FINAL - timedelta(days=FOLLOWUP_DAYS))
    test = mature.filter(C("DATE") >= FINAL)
    train_campaigns = train["ELIGIBLE_PROMO_CODE"].drop_nulls()
    if not set(train_campaigns).isdisjoint(test["ELIGIBLE_PROMO_CODE"].drop_nulls()):
        raise ValueError("Online forecast split contains a shared campaign")
    y = train.select(ONLINE_TARGETS).to_numpy()
    actual = test.select(ONLINE_TARGETS).to_numpy()
    metrics = []
    for include_offer in (False, True):
        encoder = DictVectorizer()
        x = encoder.fit_transform(online_design(train, include_offer))
        model = Ridge(alpha=5, solver="lsqr", tol=1e-7).fit(x, y)
        predicted = model.predict(encoder.transform(online_design(test, include_offer)))
        predicted[:, 0] = np.maximum(predicted[:, 0], 0)
        for channel in sorted(test["CHANNEL"].unique()):
            group = (test["CHANNEL"] == channel).to_numpy()
            units, profit = np.abs(predicted[group] - actual[group]).mean(axis=0)
            metrics.append({"channel": channel, "with_offer": include_offer, "training": (train["CHANNEL"] == channel).sum(),
                            "evaluation": int(group.sum()), "units_mae": units, "profit_mae": profit})
    return metrics


def group_differences(panel, online):
    """ATT-weighted factual differences within shared same-format, calendar and product strata."""
    if online:
        format_keys = ["CHANNEL", "CATEGORY_NM"]
        block_keys = list(dict.fromkeys([*format_keys, *STRATUM]))
        sales = ["sample_units", "sample_net_units", "sample_profit_krw"]
    else:
        format_keys = ["CHANNEL", "EXPT_RUN_MTIME", "LIVE_YN", "CATEGORY_NM"]
        block_keys = list(dict.fromkeys([*format_keys, *SLOT_QUARTER]))
        sales = ["ORD_CQTY", "net_units_derived", "CONTB_PRFT_AMT"]
        panel = with_net_units(eligible_airings(panel)).with_columns(quarter=C("BD_START_DT").dt.truncate("1q"))
    mature = panel.filter(C("return_observed"))
    arm, rate = C("registered_benefit"), C("DC_SAVU_RATE")
    offered = [(kind, value, (arm == kind) & (rate == value)) for kind, rates in RATES.items() for value in rates]
    offered.append(("gift", None, arm == "gift"))
    if not online:
        offered.append(("card_only", None, (arm == "none") & (C("CARD_RQT_DC_AMT") > 0)))

    # Retain each observed content group even when no comparable offer was ever assigned.
    groups = mature.select(format_keys).unique().sort(format_keys)
    records = []
    targets = ["delta_gross_units", "delta_net_units", "delta_profit"]
    for kind, value, treated in offered:
        base = arm == "none"
        if kind == "card_only":
            base = base & (C("CARD_RQT_DC_AMT") == 0)
        cells = mature.group_by(block_keys).agg(
            base.sum().alias("n_control"), treated.sum().alias("n_treated"),
            C("ELIGIBLE_PROMO_CODE").filter(treated).drop_nulls().unique().alias("campaigns"),
            *[(C(target).filter(treated).mean() - C(target).filter(base).mean()).alias(label)
              for target, label in zip(sales, targets, strict=True)],
        ).filter((C("n_control") > 0) & (C("n_treated") > 0))
        cluster_key = "quarter" if online else "GOODS_CODE"
        clusters = cells.group_by(*format_keys, cluster_key).agg(
            pl.len().alias("blocks"), C("n_control").sum(), C("n_treated").sum(),
            *[(C(target) * C("n_treated")).sum().alias(target) for target in targets],
        )
        remaining = C("n_treated").sum().over(format_keys) - C("n_treated")
        clusters = clusters.with_columns(
            *[pl.when(remaining > 0).then((C(target).sum().over(format_keys) - C(target)) / remaining)
              .alias("omit_" + target) for target in targets])
        effects = clusters.group_by(format_keys).agg(
            pl.len().alias("clusters"), C("blocks", "n_control", "n_treated").sum(),
            *[(C(target).sum() / C("n_treated").sum()).alias(target) for target in targets],
            *[C("omit_" + target).min().alias(target + "_low") for target in targets],
            *[C("omit_" + target).max().alias(target + "_high") for target in targets],
        )
        campaign_counts = cells.group_by(format_keys).agg(
            C("campaigns").explode().drop_nulls().n_unique().alias("distinct_promotions"))
        effects = effects.join(campaign_counts, on=format_keys, how="left", validate="1:1")
        output = groups.join(effects, on=format_keys, how="left", validate="1:1").with_columns(
            C("blocks", "clusters", "n_control", "n_treated").fill_null(0),
            distinct_promotions=pl.lit(None) if kind == "card_only" else C("distinct_promotions").fill_null(0),
            arm=pl.lit(kind), rate=pl.lit(value), online=pl.lit(online),
        )
        records.extend(output.to_dicts())
    return records
