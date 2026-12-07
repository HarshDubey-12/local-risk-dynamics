"""
Methodology diagrams for the dissertation (no data needed, a few seconds).

    reports/figures/fig0a_methodology.png        end-to-end research pipeline
    reports/figures/fig0b_mcllr_architecture.png  how (regime-state) MCLLR produces one forecast

    python scripts/make_diagrams.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIGURES = PROJECT_ROOT / "reports" / "figures"
INK, MUTED = "#1f2933", "#52606d"
FILL = {"data": "#e3f2fd", "prep": "#e8f5e9", "target": "#fff3e0", "eval": "#f3e5f5", "model": "#ede7f6",
        "unc": "#fce4ec", "out": "#eceff1", "syn": "#fffde7"}
EDGE = {"data": "#1565c0", "prep": "#2e7d32", "target": "#ef6c00", "eval": "#6a1b9a", "model": "#4527a0",
        "unc": "#ad1457", "out": "#455a64", "syn": "#f9a825"}


def box(ax, x, y, w, h, kind, title, body="", title_size=10.5, body_size=8.3, gap=0.03):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    ax.text(x + 0.015, y + h - 0.018, title, ha="left", va="top", fontsize=title_size, weight="bold", color=INK)
    if body:
        ax.text(x + 0.015, y + h - 0.018 - gap, body, ha="left", va="top", fontsize=body_size, color=MUTED,
                linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, label=""):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.3, color=INK))
    if label:
        ax.text((x0 + x1) / 2 + 0.008, (y0 + y1) / 2, label, fontsize=7.5, color=MUTED, va="center")


def methodology() -> None:
    fig = plt.figure(figsize=(11, 12.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.99, "Research methodology: from Fama-French data to a next-month risk forecast",
            ha="center", va="top", fontsize=14, weight="bold", color=INK)

    X, W = 0.04, 0.62
    stages = [
        (0.88, 0.08, "data", "1  Data acquisition",
         "Kenneth French Data Library, Fama-French 5 factors (2x3)\n"
         "monthly file: Mkt-RF, SMB, HML, RMW, CMA, RF   Jul 1963 - Nov 2025 (749 months)\n"
         "daily file (same factors): used only to measure realised volatility"),
        (0.78, 0.07, "prep", "2  Validation and alignment",
         "missing / non-numeric values, duplicated or missing months, outliers (> 5 sd)\n"
         "% -> decimals;  daily Mkt-RF compounded to months and checked against the monthly file"),
        (0.615, 0.135, "target", "3  Feature and target construction  (information at t -> outcome at t+1)",
         "features at month t:   X_t = [Mkt-RF, SMB, HML, RMW, CMA]_t\n"
         "                       (+ RVOL_t, mean RVOL of last 3 and 12 months: history only)\n"
         "regime state at t:     Z_t = [12-month trailing vol of Mkt-RF, 12-month momentum]\n"
         "RISK target (primary): RVOL_{t+1} = sqrt( sum over days d in t+1 of (Mkt-RF_d)^2 )\n"
         "   monthly proxies compared: |Mkt-RF_{t+1}|,  (Mkt-RF_{t+1})^2\n"
         "RETURN target (secondary): Mkt-RF_{t+1}"),
        (0.505, 0.08, "eval", "4  Walk-forward (out-of-sample) protocol",
         "train on 240 months -> forecast next 12 -> roll forward 12   (42 folds, 504 test months, 1983-2025)\n"
         "standardisation, winsorising and hyper-parameter tuning (nested walk-forward)\n"
         "are fitted on the training window only: no look-ahead"),
        (0.35, 0.125, "model", "5  Models (same folds, same features, same preprocessing)",
         "benchmarks:          historical mean;  HAR (realised-vol history)\n"
         "global linear:       OLS, ridge\n"
         "deterministic local: locally weighted (ridge) regression - one kernel-weighted fit\n"
         "stochastic local:    Monte Carlo linear;  MCLLR - K kernel-sampled neighbourhoods\n"
         "locality space:      factor space (X_t)  vs  regime-state space (Z_t)   <- proposed"),
        (0.245, 0.075, "unc", "6  Uncertainty quantification",
         "predictive variance = epistemic (spread of the K local forecasts)\n"
         "                     + aleatoric (residual variance of the local fits)\n"
         "-> Gaussian prediction intervals at 50 / 80 / 90 / 95 %"),
        (0.11, 0.105, "out", "7  Evaluation and interpretation",
         "accuracy: RMSE, MAE, OOS R2 vs historical mean;  tests: Diebold-Mariano, Clark-West\n"
         "calibration: coverage, interval score, NLL;  economic value (return target): CER, Sharpe\n"
         "robustness: 5 seeds, 120/240/360-month windows, 4 risk targets;  matched-pair DM tests\n"
         "-> dissertation tables/figures and the interactive dashboard"),
    ]
    for y, h, kind, title, body in stages:
        box(ax, X, y, W, h, kind, title, body, gap=0.02)
    for (y0, h0, *_), (y1, h1, *_) in zip(stages[:-1], stages[1:]):
        arrow(ax, X + W / 2, y0, X + W / 2, y1 + h1 + 0.002)

    # synthetic branch
    sx, sw = 0.71, 0.26
    box(ax, sx, 0.5, sw, 0.2, "syn", "Synthetic validation",
        "regime-switching simulator\n(calm / volatile / crisis)\nwith daily returns inside months\n\n"
        "known truth: regime, true\nconditional mean and vol\n(the 'oracle')\n\n"
        "4 scenarios x 5 seeds,\nsame models and protocol", body_size=8)
    arrow(ax, sx, 0.545, X + W + 0.003, 0.545, "")
    ax.text(sx + 0.005, 0.483, "reported separately,\nnever mixed with\nreal-data results", fontsize=7.5,
            color=EDGE["syn"], va="top")

    # research questions on the right
    box(ax, sx, 0.17, sw, 0.25, "out", "Questions answered",
        "RQ1 Risk vs return: does locality\n      help one and not the other?\n\n"
        "RQ2 Deterministic vs stochastic\n      locality (same kernel)\n\n"
        "RQ3 Factor-space vs regime-state\n      neighbourhoods\n\n"
        "RQ4 Are the predictive intervals\n      calibrated?", body_size=8)
    fig.savefig(FIGURES / "fig0a_methodology.png", dpi=200)
    plt.close(fig)


def architecture() -> None:
    fig = plt.figure(figsize=(14, 6.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.97, "Regime-state Monte Carlo Local Linear Regression (MCLLR): one forecast for month t+1",
            ha="center", va="top", fontsize=13.5, weight="bold", color=INK)

    y, h, w = 0.5, 0.36, 0.145
    xs = [0.015, 0.177, 0.339, 0.501, 0.663, 0.825]
    steps = [
        ("data", "1 Query + history",
         "query month t:\n  x_t (5 factors)\n  z_t (regime state)\n\ntraining window:\n  240 months of\n  (x_i, z_i, y_{i+1})"),
        ("prep", "2 Locality",
         "distance in regime\nspace:\n d_i = ||z_i - z_t||^2\n\nGaussian kernel:\n w_i = exp(-d_i/2h^2)\n\n p_i = w_i / sum w_j"),
        ("target", "3 Stochastic\n   neighbourhoods",
         "\ndraw K = 50 sets of\nm = 160 months,\nwithout replacement,\nwith probability p_i\n(Gumbel top-k)"),
        ("model", "4 Local models",
         "ridge fit on each set k\n(on the 5 factors):\n\n b_k = (X'X + aI)^-1 X'y\n\nforecast:\n yhat_k = x_t' b_k"),
        ("unc", "5 Aggregate",
         "forecast\n yhat = mean_k yhat_k\n\nepistemic\n  Var_k(yhat_k)\naleatoric\n  mean_k s_k^2 (resid.)"),
        ("out", "6 Predictive\n   distribution",
         "\nN(yhat, epi + ale)\n\n80 / 95 % intervals\nfor next-month\nrealised volatility"),
    ]
    for x, (kind, title, body) in zip(xs, steps):
        box(ax, x, y, w, h, kind, title, body, title_size=10, body_size=8.4, gap=0.075 if "\n" in title else 0.045)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(ax, x0 + w + 0.002, y + h / 2, x1 - 0.002, y + h / 2)

    # contrasts
    box(ax, 0.015, 0.12, 0.3, 0.27, "eval", "Deterministic counterpart (local ridge / LWLR)",
        "same kernel weights w_i, but ONE weighted fit\non all months:  b = (X'WX + aI)^-1 X'Wy\n"
        "no sampling -> no model spread\n(uncertainty = weighted residual variance)", body_size=8.4)
    box(ax, 0.345, 0.12, 0.3, 0.27, "eval", "Factor-space counterpart",
        "same algorithm, but distance on the factor\nreturns:  d_i = ||x_i - x_t||^2\n"
        "(similar returns, not necessarily a\nsimilar risk regime)", body_size=8.4)
    box(ax, 0.675, 0.12, 0.31, 0.27, "eval", "Where the novelty lies",
        "two feature spaces with distinct roles:\n  z (regime) decides WHICH months are relevant\n"
        "  x (factors) is WHAT is regressed\n+ stochastic neighbourhoods give an epistemic\n"
        "  term; residuals give the aleatoric term\n-> calibrated intervals, tested vs both\n"
        "   counterparts with the same kernel", body_size=8.4)
    fig.savefig(FIGURES / "fig0b_mcllr_architecture.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    methodology()
    architecture()
    print("wrote", FIGURES / "fig0a_methodology.png", "and", FIGURES / "fig0b_mcllr_architecture.png")
    sys.exit(0)
