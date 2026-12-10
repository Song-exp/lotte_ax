"""Regression tests for per-outcome adoption and planning-time tree scoring."""

from datetime import date, timedelta
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import homeshop_forecast_improvement as forecast
import homeshop_tree_online as online
from homeshop_tree_models import design, predict


class SelectedForecastTests(unittest.TestCase):
    def test_default_tv_uses_only_adopted_quantity_feature_for_both_outputs(self):
        trained = pl.DataFrame({"SALE_EXPT_CQTY": [21]})
        plans = pl.DataFrame({"SALE_EXPT_CQTY": [19]})
        outputs = {"decomposition": np.array([[18.5, 1200.0]])}
        with patch.object(forecast.airings, "predict", return_value=outputs) as fit:
            result = forecast.predict_selected(trained, plans, "TV")
        fit.assert_called_once_with(trained, plans, extra_numeric=["SALE_EXPT_CQTY"], decomposition_only=True)
        np.testing.assert_array_equal(result, outputs["decomposition"])

    def test_prior_archive_and_rejected_tree_use_their_own_retained_method(self):
        plans = pl.DataFrame({"CHANNEL": ["ETV"]})
        prior = {"base": np.array([[1., 10.]]), "scaled_boost": np.array([[2., 20.]])}
        old = [dict(channel="ETV", target="units", method="scaled_boost", adopt=True),
               dict(channel="ETV", target="profit", method="other", adopt=False)]
        current = [dict(channel="ETV", target=r["target"], family="catboost", adopt=False,
                        incumbent=forecast.retained_method(r)) for r in old]
        with patch.object(forecast, "online_forecasts", return_value=prior), patch.object(
                forecast, "_tree_forecasts", side_effect=AssertionError("unadopted tree was fitted")):
            for result in (old, {"decisions": current}):
                np.testing.assert_array_equal(forecast.predict_selected(None, plans, "ETV", result), [[2., 10.]])

    def test_mixed_selection_predicts_raw_calendar_rows_in_plan_order(self):
        days = [date(2024, 1, 1) + timedelta(days=i) for i in range(160)]
        train = pl.DataFrame({"CHANNEL": ["ETV", "EC"] * 80, "MGROUP": ["FO"] * 160,
                              "DATE": days, "weekday": [d.isoweekday() for d in days],
                              "registered_benefit": ["coupon"] * 160, "COUPON_DIV_CODE": ["MK"] * 160,
                              "DC_SAVU_RATE": [5] * 160, "MAX_DC_SAVU_AMT": [10000] * 160,
                              "OPRI": [0] * 160, "sample_net_units": np.repeat(np.arange(1, 9), 20)})
        plans = train.filter(pl.col("CHANNEL") == "ETV").gather([65, 5, 45]).drop("sample_net_units")
        direct_train, direct_plans = online.with_seasonality(train), online.with_seasonality(plans)
        x, new = design(direct_train, direct_plans, online.fields(False))
        expected = predict(x, train["sample_net_units"].to_numpy(), new, "cart", "units")
        previous = np.array([[99., -2.], [99., 0.], [99., 9.]])
        decisions = [dict(channel="ETV", target="units", family="cart", features="basic", adopt=True),
                     dict(channel="ETV", target="profit", family="lightgbm", features="enriched", adopt=False,
                          incumbent="base")]
        with patch.object(forecast, "online_forecasts", return_value={"base": previous}):
            result = forecast.predict_selected(train.reverse(), plans, "ETV", decisions)
        np.testing.assert_allclose(result[:, 0], expected)
        np.testing.assert_equal(result[:, 1], previous[:, 1])
