"""Boundary cases that can silently contaminate the causal sample."""
from datetime import date

import polars as pl

import numpy as np

from src.causal_eda import merge_blocks, pre_features


def test_blocks_merge_across_excluded_arms_and_adjacency():
    source = pl.DataFrame({
        "item": ["000001"] * 4,
        "start": [date(2025, 2, 1), date(2025, 2, 5), date(2025, 3, 1), date(2025, 4, 1)],
        "end": [date(2025, 2, 28), date(2025, 2, 10), date(2025, 3, 2), date(2025, 4, 30)],
        "arm": ["gift_1p1", None, "gift_1p1", "disc_uncond"],
    })
    blocks = merge_blocks(source)
    assert blocks.height == 2
    first, second = blocks.to_dicts()
    assert first["end"] == date(2025, 3, 2)
    assert not first["pure28"]  # Excluded interval may never disappear before purity checks.
    assert second["gap_before"] == 29  # Entire calendar days without ANY promotion.
    assert first["gap_after"] == 29


def test_arm_change_after_first_28_days_does_not_change_purity():
    source = pl.DataFrame({
        "item": ["000001", "000001", "000002"],
        "start": [date(2025, 2, 1), date(2025, 3, 1), date(2025, 1, 1)],
        "end": [date(2025, 2, 28), date(2025, 3, 31), date(2025, 12, 31)],
        "arm": ["gift_1p1", "gift_2p1", "disc_uncond"],
    })
    blocks = merge_blocks(source)
    first = blocks.filter(pl.col("item") == "000001").row(0, named=True)
    assert first["pure28"] and first["arm"] == "gift_1p1"
    assert first["duration"] == 59
    censored = blocks.filter(pl.col("item") == "000002").row(0, named=True)
    assert censored["left_censored"] and censored["right_censored"]
    assert censored["gap_before"] == 0


def test_features_ignore_future_prices_and_preserve_array_order():
    codes = ["000002", "000001"]
    ctx = {
        "codes": codes, "units": np.ones((2, 273)), "revenue": np.ones((2, 273)),
        "promo": np.ones((2, 273), dtype=bool),  # Force price fallback.
        "promos": pl.DataFrame({
            "item": ["000002", "000001"], "start": [date(2025, 1, 1), date(2025, 3, 1)],
            "price": [1000., 99999.], "promo_cost": [500., 99998.],
        }),
        "a7": pl.DataFrame({
            "item": ["000001", "000001"], "ST_YMD": ["20250115", "20250315"], "price": [1500., 99999.],
        }),
        # Deliberately reverse metadata order to catch positional-mask mistakes.
        "master": pl.DataFrame({"item": codes[::-1], "mddv": ["a", "b"], "lrdv": ["A", "B"]}),
        "activity": pl.DataFrame({"item": codes[::-1], "stable": [True, True]}),
    }
    features = pre_features(ctx, date(2025, 2, 1))
    assert features["item"].to_list() == codes
    assert features["normal_pre"].to_list() == [1000., 1500.]
    assert features["cost_ratio_pre"].to_list() == [.5, None]
