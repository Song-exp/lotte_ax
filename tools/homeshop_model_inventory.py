"""Count broadcast and distinct SKU coverage using the dose model's actual time split."""

from pathlib import Path

import polars as pl

import homeshop_dose_regression as dose


C = pl.col
PANEL_PATH = Path(__file__).resolve().parents[1] / "data/processed/homeshop/stage2_broadcast_panel.parquet"


def counts(frame):
    return {"n": frame.height, "skus": frame["GOODS_CODE"].n_unique()}


def model1_counts(panel, source_panel=PANEL_PATH):
    """Return JSON-safe scope, period, factual cohort, validation-fold and storage counts."""
    long = panel.filter(C("EXPT_RUN_MTIME").is_in([40, 60]) & C("CHANNEL").is_in(["LIVE", "ONETV"]))
    if long["BD_PRGM_ID"].n_unique() != long.height:
        raise ValueError("One record per broadcast is required.")
    dev_train, dev_test = dose.split(long, dose.DEVELOPMENT, dose.FINAL - dose.MATURITY)
    final_train, final_test = dose.split(long, dose.FINAL, dose.END)
    periods = {"all_long": long, "mature": long.filter(C("return_observed")),
               "development_train": dev_train, "development_test": dev_test,
               "final_train": final_train, "final_test": final_test}
    registered, rate, card = C("registered_benefit"), C("DC_SAVU_RATE"), C("CARD_RQT_DC_AMT")
    spans, cohorts, rates = {}, [], []
    for period, frame in periods.items():
        spans[period] = {**counts(frame), "first_start": frame["BD_START_DT"].min().isoformat(),
                         "last_end": frame["BD_END_DT"].max().isoformat()}
        for arm in ("none", *dose.DOSES, "gift"):
            part = frame.filter(registered == arm)
            cohorts.append({"period": period, "arm": arm, **counts(part),
                            "card_zero": counts(part.filter(card == 0)),
                            "card_positive": counts(part.filter(card > 0))})
            if arm in dose.DOSES:
                rates.extend({"period": period, "arm": arm, **row} for row in part.group_by("DC_SAVU_RATE").agg(
                    pl.len().alias("n"), C("GOODS_CODE").n_unique().alias("skus"),
                    (card == 0).sum().alias("n_card_zero"),
                    C("GOODS_CODE").filter(card == 0).n_unique().alias("skus_card_zero"),
                ).sort("DC_SAVU_RATE").rename({"DC_SAVU_RATE": "rate"}).to_dicts())

    folds, pooled = [], []
    for period, training, evaluation in (("development", dev_train, dev_test), ("final", final_train, final_test)):
        for scope in ("all_cards", "card_zero"):
            for arm in (*dose.DOSES, "none"):
                if arm == "none" and scope != "card_zero":
                    continue
                eligible = (registered == arm) & ((card == 0) if scope == "card_zero" else pl.lit(True))
                held = dose.DOSES[arm][1:-1] if arm in dose.DOSES else (0,)
                all_train, all_test = training.filter(eligible), evaluation.filter(eligible)
                evaluation_pool = all_test.filter(rate.is_in(held)) if arm in dose.DOSES else all_test
                pooled.append({"period": period, "scope": scope, "arm": arm, "all_rate_train": counts(all_train),
                               "held_rate_test": counts(evaluation_pool)})
                for value in held:
                    train = all_train.filter(rate != value) if arm in dose.DOSES else all_train
                    test = all_test.filter(rate == value) if arm in dose.DOSES else all_test
                    folds.append({"period": period, "scope": scope, "arm": arm, "rate": value,
                                  "rate_hidden": arm in dose.DOSES,
                                  "used_in_dose_validation": scope == "all_cards" or period == "final",
                                  "train": counts(train), "test": counts(test)})

    storage = {"input_rows": panel.height, "input_columns": panel.width,
               "input_polars_estimated_bytes": panel.estimated_size()}
    if source_panel.is_file():
        raw = pl.scan_parquet(source_panel)
        storage["source_panel_parquet"] = {
            "file_bytes": source_panel.stat().st_size, "columns": len(raw.collect_schema()),
            **raw.select(pl.len().alias("n"), C("GOODS_CODE").n_unique().alias("skus"),
                         C("return_observed").sum().alias("mature_n")).collect().row(0, named=True),
        }
    return {"periods": spans, "cohorts": cohorts, "rates": rates, "folds": folds, "pooled": pooled,
            "storage": storage, "features": {"categorical": list(dose.CATEGORIES), "numeric": list(dose.NUMERIC),
            "history_keys": ["GOODS_CODE", "CHANNEL"], "raw_sku_as_predictor": "GOODS_CODE" in (*dose.CATEGORIES, *dose.NUMERIC),
            "days_until_label": dose.MATURITY.days, "fitted_offer_arms": list(dose.DOSES),
            "mature_unregistered_history_includes_realized_cards": True, "strict_zero_method": dose.ZERO_METHOD}}
