"""Synthetic regime-switching data for controlled experiments (see docs/SYNTHETIC_EXPERIMENTS.md)."""

from lrd.synthetic.generator import Regime, Scenario, SyntheticData, chi_mean, simulate
from lrd.synthetic.scenarios import SCENARIOS

__all__ = ["Regime", "Scenario", "SyntheticData", "SCENARIOS", "chi_mean", "simulate"]
