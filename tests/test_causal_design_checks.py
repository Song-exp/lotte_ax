"""Tests of missing history, carryover flags, and diagnostic weight populations."""
import numpy as np

from src.causal_design_checks import normalized_att_weights, pre_bins, pre_metrics, _smd


def test_partial_history_never_wraps_or_becomes_zero():
    units = np.ones((1, 273))
    units[:, -28:] = 99999  # A negative numpy slice must never wrap into these days.
    sales, logs, promo, observed = pre_bins(units, np.zeros_like(units, dtype=bool), [0], 31)
    assert np.isnan(sales[0, :7]).all()
    assert observed[0, 7] == 3 and np.isnan(sales[0, 7])
    assert np.array_equal(sales[0, -4:], [7, 7, 7, 7])
    metrics = pre_metrics(logs, promo, observed)
    assert not metrics['observed8'][0] and not metrics['clean12'][0]
    assert np.isnan(metrics['slope8'][0])


def test_prior_promo_and_negative_week_remain_visible():
    units = np.ones((2, 100))
    units[1, 28:35] = -1
    treatment = np.zeros_like(units, dtype=bool)
    treatment[0, 35] = True
    sales, logs, promo, observed = pre_bins(units, treatment, [0, 1], 84)
    m = pre_metrics(logs, promo, observed)
    assert m['observed12'].all()
    assert m['observed8'].all() and not m['clean8'].any()
    assert m['promo_days8'][0] == 1 and np.isfinite(m['slope8'][0])
    assert sales[1, 4] == -7 and np.isnan(logs[1, 4])
    assert np.isnan(m['slope8'][1]) and not m['valid12'][1]


def test_att_weights_preserve_stratum_mass_and_drop_both_unsupported_sides():
    y = np.array([True, False, False, True, False])
    strata = ['a', 'a', 'a', 'only_treated', 'only_control']
    scores = np.array([.5, .2, .8, .9, .1])
    w = normalized_att_weights(y, strata, scores)
    assert np.isclose(w[0], 1) and np.isclose(w[1:3].sum(), 1)
    assert np.isclose(w[2] / w[1], 16)
    assert w[3] == 0 and w[4] == 0
    exact = normalized_att_weights(y, strata)
    assert np.array_equal(exact, [1, .5, .5, 0, 0])


def test_constant_group_separation_is_not_hidden_as_missing():
    assert np.isinf(_smd(0., 1., 0.))
    assert _smd(1., 1., 0.) == 0
    assert _smd(1., 0., np.nan) is None  # Too little data to estimate variance.
