"""Improved models. Each returns a predictive standard deviation."""

from lrd.improved.models.benchmark import HistoricalMean
from lrd.improved.models.local_ridge import LocalRidge, RegimeLocalRidge
from lrd.improved.models.mcllr import ImprovedMCLLR
from lrd.improved.models.regime import RegimeMCLLR
from lrd.improved.models.ridge import RidgeRegression

# model_type (as used in experiments/improved/*.yaml) -> class
MODEL_REGISTRY = {
    "historical_mean": HistoricalMean,
    "ridge": RidgeRegression,
    "mcllr_improved": ImprovedMCLLR,
    "mcllr_regime": RegimeMCLLR,
    "local_ridge": LocalRidge,
    "local_ridge_regime": RegimeLocalRidge,
}

# Model types whose constructor takes a random_state.
STOCHASTIC_MODELS = {"mcllr_improved", "mcllr_regime"}

__all__ = ["HistoricalMean", "ImprovedMCLLR", "LocalRidge", "RegimeLocalRidge", "RegimeMCLLR", "RidgeRegression",
           "MODEL_REGISTRY",
           "STOCHASTIC_MODELS"]
