"""Setup checks for notebook 07: arm relabelling and alternate outcome panels."""
import numpy as np
import polars as pl

from src.causal_experiment import DailyPanel
from src.proxy_experiments import category_total_panel, proxy_promos


def test_relabel_only_touches_excluded_mechanisms():
    promo = pl.DataFrame({
        "sub": ["combo_gift", "subscription", "bundle_gift", "bundle_gift", "single", "combo"],
        "group": ["gift", "other", "gift", "gift", "discount", "discount"],
        "nm": [None, None, "3+1", "1+1", None, None],
        "arm": [None, None, None, "gift_1p1", "disc_uncond", None],
    })
    assert proxy_promos(promo)["arm"].to_list() == [
        "gift_combo", "subscription", "gift_nm", "gift_1p1", "disc_uncond", None]


def test_error_parts_add_up_to_forecast_error():
    from src.proxy_estimates import error_decomposition
    base, full = np.array([[100., 1000.]]), np.array([[150., 1400.]])
    actual, cf = np.array([[130., 1300.]]), np.array([[90., 950.]])
    row = error_decomposition(base, full, actual, cf).row(0, named=True)
    assert row["baseline_bias"] == 10 and row["effect_bias"] == 10      # 150-130 = 10 + 10
    assert abs(row["total_wape_pct"] - 100 * 20 / 130) < 1e-9


def test_day_mask_zeroes_other_days_but_keeps_missing():
    from src.proxy_experiments import day_mask_panel
    values = np.array([[[1., 1.], [2., 2.], [np.nan, np.nan]]])
    out = day_mask_panel(DailyPanel(values, np.ones((1, 3)), np.ones(3, bool)), np.array([True, False, False]))
    assert out.values[0, 0, 0] == 1 and out.values[0, 1, 0] == 0 and np.isnan(out.values[0, 2, 0])


def test_category_total_excludes_own_sales_and_keeps_missing():
    values = np.array([[[1., 10.]], [[2., 20.]], [[4., 40.]]])
    values[2, 0, 0] = np.nan
    panel = DailyPanel(values, np.ones((3, 1)), np.ones(1, bool))
    out = category_total_panel(panel, np.array(["a", "a", "b"]))
    assert out.values[0, 0].tolist() == [2., 20.]
    assert out.values[1, 0].tolist() == [1., 10.]
    assert np.isnan(out.values[2, 0, 0]) and out.values[2, 0, 1] == 0


def test_combo_gift_side_and_payment_gifts_get_no_arm():
    # 629090 = "디아블로 구매시 꾸이맨 증정": 110465 is the gift, 190518 the purchased wine.
    promo = pl.DataFrame({
        "event_code": [629090, 629090, 1], "item": ["110465", "190518", "000001"],
        "sub": ["combo_gift", "combo_gift", "bundle_gift"], "group": ["gift", "gift", "gift"],
        "nm": [None, None, "2+2"], "arm": [None, None, None], "pay_gift": [False, False, True],
    }, schema_overrides={"nm": pl.String, "arm": pl.String})
    assert proxy_promos(promo)["arm"].to_list() == [None, "gift_combo", None]
