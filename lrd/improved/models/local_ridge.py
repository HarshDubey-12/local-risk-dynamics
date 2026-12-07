"""
Deterministic local ridge regression: the deterministic counterpart of MCLLR.

The research question contrasts two ways of making a linear model *local*:

* **deterministic locality** - every training month enters one weighted fit,
  with Gaussian kernel weight w_i = exp(-d_i^2 / 2h^2) (locally weighted
  regression, here with a ridge penalty);
* **stochastic locality** - MCLLR samples K neighbourhoods with probability
  proportional to w_i and averages K unweighted local fits.

``LocalRidge`` and ``RegimeLocalRidge`` use exactly the same kernel, distance
space, ridge penalty and preprocessing as ``ImprovedMCLLR`` and
``RegimeMCLLR``; only the way locality is applied differs, so comparing them
isolates the effect of stochastic sampling.

Uncertainty: the weighted residual variance of the single local fit (with an
effective-sample-size degrees-of-freedom correction). A deterministic fit has
no spread across models, so it carries no epistemic term of its own.
"""

from __future__ import annotations

import numpy as np

from lrd.improved.models._linear import add_intercept, ridge_solve
from lrd.improved.models.mcllr import ImprovedMCLLR
from lrd.improved.models.regime import RegimeMCLLR


class _DeterministicLocality:
    """Replaces Monte Carlo neighbourhoods with one kernel-weighted ridge fit."""

    def _predict_one(self, x0: np.ndarray, sq_dist: np.ndarray) -> tuple[float, float, float]:
        w = np.exp(-(sq_dist - sq_dist.min()) / (2 * self.bandwidth**2))  # max weight 1
        sw = np.sqrt(w)
        D = add_intercept(self.X_train_)
        beta = ridge_solve(D * sw[:, None], self.y_train_ * sw, self.alpha * float(w.sum()))
        pred = float(add_intercept(x0[None, :])[0] @ beta)

        resid = self.y_train_ - D @ beta
        n_eff = float(w.sum() ** 2 / np.sum(w**2))  # Kish effective sample size
        dof_factor = n_eff / max(n_eff - D.shape[1], 1.0)
        aleatoric = float(np.sum(w * resid**2) / w.sum()) * dof_factor
        return pred, 0.0, aleatoric


class LocalRidge(_DeterministicLocality, ImprovedMCLLR):
    """Kernel-weighted ridge in (standardised) factor space: deterministic counterpart of ImprovedMCLLR."""

    def __init__(self, bandwidth: float = 2.0, alpha: float = 1.0, random_state: int | None = None) -> None:
        super().__init__(bandwidth=bandwidth, n_simulations=1, subsample_size=2, alpha=alpha,
                         predictive_std=True, random_state=random_state)

    @property
    def model_name(self) -> str:
        return "local_ridge"

    @property
    def hyperparameters(self) -> dict:
        return {"bandwidth": self.bandwidth, "alpha": self.alpha}


class RegimeLocalRidge(_DeterministicLocality, RegimeMCLLR):
    """Kernel-weighted ridge with regime-state distances: deterministic counterpart of RegimeMCLLR."""

    def __init__(self, bandwidth: float = 1.0, alpha: float = 1.0, random_state: int | None = None,
                 state_window: int = 12) -> None:
        super().__init__(bandwidth=bandwidth, n_simulations=1, subsample_size=2, alpha=alpha,
                         predictive_std=True, random_state=random_state, state_window=state_window)

    @property
    def model_name(self) -> str:
        return "local_ridge_regime"

    @property
    def hyperparameters(self) -> dict:
        return {"bandwidth": self.bandwidth, "alpha": self.alpha, "state_window": self.state_window}
