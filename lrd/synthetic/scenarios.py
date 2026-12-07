"""
The four synthetic scenarios. Each switches on one mechanism, so a model's
win or loss can be traced to that mechanism (see docs/SYNTHETIC_EXPERIMENTS.md).

Magnitudes are chosen to resemble the Fama-French data: monthly market
volatility 3-10%, factor volatility 2-2.5%, and weak return predictability.
"""

from __future__ import annotations

import numpy as np

from lrd.synthetic.generator import Regime, Scenario

# Three volatility regimes, persistence similar to US market history.
VOL_TRANSITION = np.array([
    [0.960, 0.035, 0.005],   # calm     -> calm / volatile / crisis
    [0.060, 0.900, 0.040],   # volatile
    [0.020, 0.180, 0.800],   # crisis
])

SCENARIOS = {
    "stable": Scenario(
        name="stable",
        description="Control. One regime, constant volatility and constant weak loadings: "
                    "a global linear model is correctly specified, so locality should not help.",
        regimes=[Regime("single", market_vol=0.045, beta=(0.05, 0.10, 0.10, 0.0, 0.0))],
    ),
    "beta_switching": Scenario(
        name="beta_switching",
        description="Two regimes with the SAME volatility but OPPOSITE factor loadings, visible through "
                    "different factor means. A global model averages the loadings to ~0; factor-space "
                    "locality can separate them. Volatility carries no regime information.",
        regimes=[
            Regime("A", market_vol=0.045, beta=(0.0, 0.40, 0.40, 0.0, 0.0), factor_mean=(0.02, 0.02, 0.0, 0.0)),
            Regime("B", market_vol=0.045, beta=(0.0, -0.40, -0.40, 0.0, 0.0), factor_mean=(-0.02, -0.02, 0.0, 0.0)),
        ],
        transition=np.array([[0.97, 0.03], [0.03, 0.97]]),
    ),
    "vol_switching": Scenario(
        name="vol_switching",
        description="Calm / volatile / crisis regimes with different volatility (3%, 5%, 10% a month) and "
                    "constant loadings. Risk is predictable from the regime; returns are not.",
        regimes=[
            Regime("calm", market_vol=0.03, market_mean=0.008, beta=(0.05, 0.1, 0.1, 0.0, 0.0)),
            Regime("volatile", market_vol=0.05, market_mean=0.004, beta=(0.05, 0.1, 0.1, 0.0, 0.0),
                   factor_vol=(0.03, 0.03, 0.025, 0.025)),
            Regime("crisis", market_vol=0.10, market_mean=-0.01, beta=(0.05, 0.1, 0.1, 0.0, 0.0),
                   factor_vol=(0.04, 0.04, 0.03, 0.03), factor_corr=(0.4, -0.4, -0.4, -0.5)),
        ],
        transition=VOL_TRANSITION,
    ),
    "full": Scenario(
        name="full",
        description="Volatility regimes AND regime-dependent loadings and factor correlations: "
                    "the closest synthetic analogue of the hypothesis about real markets.",
        regimes=[
            Regime("calm", market_vol=0.03, market_mean=0.008, beta=(0.0, 0.25, 0.25, 0.0, 0.0),
                   factor_mean=(0.005, 0.005, 0.0, 0.0)),
            Regime("volatile", market_vol=0.05, market_mean=0.004, beta=(0.0, 0.0, 0.0, 0.2, 0.2),
                   factor_vol=(0.03, 0.03, 0.025, 0.025)),
            Regime("crisis", market_vol=0.10, market_mean=-0.01, beta=(-0.3, -0.25, -0.25, 0.0, 0.0),
                   factor_mean=(-0.01, -0.01, 0.0, 0.0), factor_vol=(0.04, 0.04, 0.03, 0.03),
                   factor_corr=(0.4, -0.4, -0.4, -0.5)),
        ],
        transition=VOL_TRANSITION,
    ),
}
