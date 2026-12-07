"""
Synthetic regime-switching factor data with a known data-generating process.

Purpose: the real sample has only 748 forecast months and no labelled regimes,
so it cannot tell us *why* a model wins or whether its uncertainty is right.
On synthetic data the true regime, the true conditional mean and the true
conditional volatility are known, so we can check

* whether local models recover regime-dependent relationships a global model averages away,
* whether regime-state locality finds volatility regimes,
* whether predictive intervals are calibrated,
* how results change with the training-window length.

Synthetic results are reported separately and are never mixed with the
historical Fama-French evidence.

Data-generating process (one row per month, decimal returns)
-------------------------------------------------------------
Regime        s_t follows a Markov chain with transition matrix P.
Market        daily excess returns in month t (D trading days):
                  r_{t,d} = (m_t + mu_{s_t}) / D + sigma_{s_t} / sqrt(D) * z_{t,d},   z ~ N(0, 1)
              with predictable part m_t = beta_{s_{t-1}}' X_{t-1} (regime-dependent factor loadings).
              Mkt-RF_t = sum_d r_{t,d};   RVOL_t = sqrt(sum_d r_{t,d}^2).
Factors       SMB, HML, RMW, CMA:  F_{t,j} = a_{s,j} + vol_{s,j} * (rho_{s,j} e_t + sqrt(1 - rho_{s,j}^2) u_{t,j}),
              e_t the standardised market shock of month t, u ~ N(0, 1).
Forecasting   features at t  = [Mkt-RF, SMB, HML, RMW, CMA]_t + [RVOL_t, RVOL_3m, RVOL_12m]
              targets at t+1 = Mkt-RF_{t+1} (return) and RVOL_{t+1} (risk), exactly as for the real data.
Oracle        the conditional mean/std given the TRUE regime s_t and X_t:
                  E[Mkt-RF_{t+1}] = beta_{s_t}' X_t + sum_j P[s_t, j] mu_j
                  E[RVOL_{t+1}]   ~ sum_j P[s_t, j] sigma_j c_D,   c_D = E[sqrt(chi2_D / D)]
              It is the best forecast any model could make, so it bounds achievable accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import lgamma, exp, sqrt
from typing import List, Sequence

import numpy as np
import pandas as pd

N_FACTORS = 5
BURN_IN = 12  # months simulated before the sample so RVOL_12m is always a full window


@dataclass
class Regime:
    """Parameters of one market regime (monthly decimal units)."""

    name: str
    market_vol: float                     # sigma_s: monthly market volatility
    market_mean: float = 0.005            # mu_s: monthly mean excess return
    beta: Sequence[float] = (0.0,) * N_FACTORS  # loadings of next month's return on this month's factors
    factor_mean: Sequence[float] = (0.0,) * (N_FACTORS - 1)  # a_s for SMB, HML, RMW, CMA
    factor_vol: Sequence[float] = (0.025, 0.025, 0.02, 0.02)
    factor_corr: Sequence[float] = (0.2, -0.2, -0.2, -0.3)   # correlation with the market shock

    def __post_init__(self) -> None:
        if self.market_vol <= 0:
            raise ValueError(f"{self.name}: market_vol must be positive.")
        if len(self.beta) != N_FACTORS:
            raise ValueError(f"{self.name}: beta needs {N_FACTORS} values.")
        for label, values in (("factor_mean", self.factor_mean), ("factor_vol", self.factor_vol),
                              ("factor_corr", self.factor_corr)):
            if len(values) != N_FACTORS - 1:
                raise ValueError(f"{self.name}: {label} needs {N_FACTORS - 1} values.")
        if any(v <= 0 for v in self.factor_vol):
            raise ValueError(f"{self.name}: factor_vol must be positive.")
        if any(abs(c) >= 1 for c in self.factor_corr):
            raise ValueError(f"{self.name}: factor_corr must be in (-1, 1).")


@dataclass
class Scenario:
    """A set of regimes and their transition matrix."""

    name: str
    description: str
    regimes: List[Regime]
    transition: np.ndarray = field(default=None)
    days_per_month: int = 21

    def __post_init__(self) -> None:
        k = len(self.regimes)
        if k == 0:
            raise ValueError("A scenario needs at least one regime.")
        self.transition = np.ones((1, 1)) if self.transition is None else np.asarray(self.transition, dtype=float)
        if self.transition.shape != (k, k):
            raise ValueError(f"{self.name}: transition must be {k}x{k}.")
        if (self.transition < 0).any() or not np.allclose(self.transition.sum(axis=1), 1.0):
            raise ValueError(f"{self.name}: transition rows must be probabilities summing to 1.")
        if self.days_per_month < 2:
            raise ValueError("days_per_month must be at least 2.")

    def stationary(self) -> np.ndarray:
        """Long-run share of months spent in each regime."""
        values, vectors = np.linalg.eig(self.transition.T)
        v = np.real(vectors[:, np.argmin(np.abs(values - 1))])
        return v / v.sum()


@dataclass
class SyntheticData:
    """One simulated sample, aligned like ``load_fama_french(..., features="factors_rv")``."""

    X: np.ndarray                 # (n, 8) factors at t + RVOL_t, RVOL_3m, RVOL_12m
    y_return: np.ndarray          # Mkt-RF_{t+1}
    y_realized_vol: np.ndarray    # RVOL_{t+1}
    oracle_return_mean: np.ndarray
    oracle_return_std: np.ndarray
    oracle_vol_mean: np.ndarray
    oracle_vol_std: np.ndarray
    regimes: np.ndarray           # true regime of month t
    dates: pd.DatetimeIndex
    scenario: str

    def target(self, name: str) -> np.ndarray:
        return {"return": self.y_return, "realized_vol": self.y_realized_vol}[name]

    def oracle(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name == "return":
            return self.oracle_return_mean, self.oracle_return_std
        return self.oracle_vol_mean, self.oracle_vol_std

    def to_frame(self) -> pd.DataFrame:
        cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RVOL_t", "RVOL_3m", "RVOL_12m"]
        frame = pd.DataFrame(self.X, columns=cols, index=self.dates)
        frame["regime"] = self.regimes
        frame["target_return"] = self.y_return
        frame["target_realized_vol"] = self.y_realized_vol
        frame["oracle_return_mean"] = self.oracle_return_mean
        frame["oracle_vol_mean"] = self.oracle_vol_mean
        return frame


def chi_mean(days: int) -> float:
    """c_D = E[sqrt(chi2_D / D)]: expected realised vol per unit of true vol."""
    return sqrt(2.0 / days) * exp(lgamma((days + 1) / 2) - lgamma(days / 2))


def simulate(scenario: Scenario, n_months: int, seed: int | None = None) -> SyntheticData:
    """Simulate ``n_months`` forecasting rows (features at t, targets at t+1)."""
    if not 2 <= n_months <= 3000:
        raise ValueError("n_months must be between 2 and 3000 (monthly dates start in 2000).")
    rng = np.random.default_rng(seed)
    regimes, P, D = scenario.regimes, scenario.transition, scenario.days_per_month
    total = n_months + 1 + BURN_IN  # +1: the last row needs month t+1

    # Regime path, started from the stationary distribution.
    states = np.empty(total, dtype=int)
    states[0] = rng.choice(len(regimes), p=scenario.stationary())
    for t in range(1, total):
        states[t] = rng.choice(len(regimes), p=P[states[t - 1]])

    sigma = np.array([r.market_vol for r in regimes])
    mu = np.array([r.market_mean for r in regimes])
    betas = np.array([r.beta for r in regimes], dtype=float)

    factors = np.zeros((total, N_FACTORS))
    rvol = np.zeros(total)
    for t in range(total):
        reg = regimes[states[t]]
        predictable = betas[states[t - 1]] @ factors[t - 1] if t > 0 else 0.0
        z = rng.standard_normal(D)
        daily = (predictable + reg.market_mean) / D + reg.market_vol / np.sqrt(D) * z
        factors[t, 0] = daily.sum()
        rvol[t] = np.sqrt(np.sum(daily**2))
        shock = z.sum() / np.sqrt(D)  # standardised market shock, N(0, 1)
        u = rng.standard_normal(N_FACTORS - 1)
        rho, vol = np.asarray(reg.factor_corr), np.asarray(reg.factor_vol)
        factors[t, 1:] = np.asarray(reg.factor_mean) + vol * (rho * shock + np.sqrt(1 - rho**2) * u)

    rv = pd.Series(rvol)
    rv_feats = np.column_stack([rv, rv.rolling(3, min_periods=1).mean(), rv.rolling(12, min_periods=1).mean()])
    X_all = np.column_stack([factors, rv_feats])

    rows = np.arange(BURN_IN, BURN_IN + n_months)  # month t of each row
    trans = P[states[rows]]                         # (n, k) probabilities of regime t+1
    cond_mean_ret = np.sum(betas[states[rows]] * factors[rows], axis=1) + trans @ mu
    second_ret = trans @ (sigma**2 + mu**2)
    cD = chi_mean(D)
    vol_mean = cD * (trans @ sigma)
    vol_second = trans @ sigma**2  # E[RVOL^2 | regime j] = sigma_j^2 (drift neglected)

    return SyntheticData(
        X=X_all[rows],
        y_return=factors[rows + 1, 0],
        y_realized_vol=rvol[rows + 1],
        oracle_return_mean=cond_mean_ret,
        oracle_return_std=np.sqrt(np.maximum(second_ret - (trans @ mu) ** 2, 1e-12)),
        oracle_vol_mean=vol_mean,
        oracle_vol_std=np.sqrt(np.maximum(vol_second - vol_mean**2, 1e-12)),
        regimes=states[rows],
        dates=pd.date_range("2000-01-01", periods=n_months, freq="MS"),
        scenario=scenario.name,
    )
