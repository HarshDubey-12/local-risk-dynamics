"""Deterministic local ridge, column selection and the uncertainty decomposition."""

import numpy as np
import pytest

from lrd.improved.config import ImprovedExperimentConfig, ImprovedModelConfig
from lrd.improved.models import ImprovedMCLLR, LocalRidge, RegimeLocalRidge, RegimeMCLLR, RidgeRegression
from lrd.improved.pipeline import ImprovedPipeline
from lrd.improved.preprocessing import ColumnSelector, build_transformer


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = X @ np.array([0.5, -0.2, 0.1, 0.0, 0.3]) + 0.3 * rng.normal(size=300)
    return X, y


def test_local_ridge_with_huge_bandwidth_equals_global_ridge(data):
    X, y = data
    local = LocalRidge(bandwidth=1e6, alpha=0.5).fit(X[:250], y[:250])
    ridge = RidgeRegression(alpha=0.5).fit(X[:250], y[:250])
    np.testing.assert_allclose(local.predict(X[250:]), ridge.predict(X[250:]), rtol=1e-6, atol=1e-8)


def test_local_ridge_uncertainty_is_aleatoric_only(data):
    X, y = data
    model = LocalRidge(bandwidth=2.0, alpha=0.1).fit(X[:250], y[:250])
    mean, epi, ale = model.predict_components(X[250:])
    assert np.all(epi == 0) and np.all(ale > 0)
    _, std = model.predict_with_uncertainty(X[250:])
    np.testing.assert_allclose(std, np.sqrt(ale))
    assert 0.2 < std.mean() < 0.5  # close to the true noise sd 0.3


def test_regime_local_ridge_runs(data):
    X, y = data
    model = RegimeLocalRidge(bandwidth=1.0, alpha=1.0).fit(X[:250], y[:250])
    pred, std = model.predict_with_uncertainty(X[250:])
    assert pred.shape == std.shape == (50,) and np.isfinite(pred).all()
    assert model.hyperparameters == {"bandwidth": 1.0, "alpha": 1.0, "state_window": 12}


@pytest.mark.parametrize("cls", [ImprovedMCLLR, RegimeMCLLR])
def test_components_add_up_to_predictive_std(cls, data):
    X, y = data
    kwargs = dict(bandwidth=2.0, n_simulations=20, subsample_size=100, alpha=0.1, random_state=3)
    mean, epi, ale = cls(**kwargs).fit(X[:250], y[:250]).predict_components(X[250:])
    pred, std = cls(**kwargs).fit(X[:250], y[:250]).predict_with_uncertainty(X[250:])
    np.testing.assert_allclose(pred, mean)
    np.testing.assert_allclose(std, np.sqrt(epi + ale))
    no_ale = cls(**{**kwargs, "predictive_std": False}).fit(X[:250], y[:250])
    np.testing.assert_allclose(no_ale.predict_with_uncertainty(X[250:])[1], np.sqrt(epi))


def test_column_selector():
    X = np.arange(12.0).reshape(3, 4)
    sel = build_transformer({"select": [3, 0]})
    assert isinstance(sel, ColumnSelector)
    np.testing.assert_allclose(sel.fit_transform(X), X[:, [3, 0]])
    with pytest.raises(ValueError, match="out of range"):
        ColumnSelector([7]).fit(X)
    with pytest.raises(ValueError):
        ColumnSelector([])


def test_pipeline_evaluate_on_arrays(data):
    import pandas as pd
    X, y = data
    cfg = ImprovedExperimentConfig(
        dataset_path="in-memory", train_window=200, test_window=25,
        models=[ImprovedModelConfig("historical_mean", "historical_mean"),
                ImprovedModelConfig("lr", "local_ridge", preprocessing=[{"select": [0, 1]}, "standardize"],
                                    params={"bandwidth": 3.0, "alpha": 0.1})])
    res = ImprovedPipeline(cfg).evaluate(X, y, pd.date_range("2000-01-01", periods=300, freq="MS"))
    assert res.validation is None
    summary = res.summary.set_index("model")
    assert summary.loc["lr", "oos_r2_%"] > 10  # columns 0-1 carry most of the signal


def test_realized_vol_config_is_valid():
    cfg = ImprovedExperimentConfig.from_yaml("experiments/improved/config_realized_vol.yaml")
    assert cfg.target == "realized_vol" and cfg.features == "factors_rv"
    assert {m.name for m in cfg.models} >= {"har", "local_ridge_regime", "mcllr_regime_rv"}
    ImprovedExperimentConfig.from_yaml("experiments/synthetic/config_synthetic.yaml")
