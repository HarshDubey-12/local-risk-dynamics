"""Synthetic regime-switching generator (lrd.synthetic)."""

import numpy as np
import pytest

from lrd.synthetic import SCENARIOS, Regime, Scenario, chi_mean, simulate


def test_shapes_and_determinism():
    a = simulate(SCENARIOS["full"], 300, seed=7)
    b = simulate(SCENARIOS["full"], 300, seed=7)
    assert a.X.shape == (300, 8) and a.y_return.shape == a.y_realized_vol.shape == (300,)
    np.testing.assert_array_equal(a.X, b.X)
    assert not np.array_equal(a.X, simulate(SCENARIOS["full"], 300, seed=8).X)
    assert len(a.dates) == 300 and set(np.unique(a.regimes)) <= {0, 1, 2}


def test_targets_are_next_month_values():
    d = simulate(SCENARIOS["vol_switching"], 200, seed=1)
    np.testing.assert_allclose(d.y_return[:-1], d.X[1:, 0])          # Mkt-RF_{t+1}
    np.testing.assert_allclose(d.y_realized_vol[:-1], d.X[1:, 5])    # RVOL_{t+1}


def test_oracle_is_best_and_calibrated():
    d = simulate(SCENARIOS["vol_switching"], 2500, seed=0)
    y, m, s = d.y_realized_vol, d.oracle_vol_mean, d.oracle_vol_std
    assert np.mean((y - m) ** 2) < 0.5 * np.var(y)                    # volatility regimes are predictable
    assert 0.92 < np.mean(np.abs(y - m) <= 1.96 * s) < 0.98


def test_regime_volatility_levels():
    d = simulate(SCENARIOS["vol_switching"], 2500, seed=2)
    rv = d.X[:, 5]
    means = [rv[d.regimes == k].mean() for k in range(3)]
    assert means[0] < means[1] < means[2]
    assert means[2] == pytest.approx(0.10 * chi_mean(21), rel=0.1)


def test_stationary_distribution():
    p = SCENARIOS["vol_switching"].stationary()
    np.testing.assert_allclose(p @ SCENARIOS["vol_switching"].transition, p)
    assert p.sum() == pytest.approx(1.0)


def test_invalid_specifications():
    with pytest.raises(ValueError):
        Regime("bad", market_vol=-0.01)
    with pytest.raises(ValueError):
        Regime("bad", market_vol=0.04, beta=(0.1, 0.2))
    with pytest.raises(ValueError):
        Scenario("bad", "", [Regime("a", 0.04), Regime("b", 0.05)], transition=np.array([[0.5, 0.4], [0.5, 0.5]]))
    with pytest.raises(ValueError):
        simulate(SCENARIOS["stable"], 1)
