# Research design: title, abstract, objectives, questions, novelty

This document is the reference for the dissertation's front matter. Its numbers come from
`reports/tables/` (regenerate them with the scripts listed in [METHODOLOGY.md](METHODOLOGY.md) §8).
How each supervisor remark was addressed is listed in [SUPERVISOR_RESPONSE.md](SUPERVISOR_RESPONSE.md).

## Title

**Local Risk Dynamics: Deterministic vs Stochastic Locality in Linear Models for Forecasting
Next-Month Market Volatility**

The title states the *variable* (next-month market volatility), the *method family*
(local linear models) and the *comparison* (deterministic vs stochastic locality). It keeps the
original project identity.

Alternatives:
* *Forecasting Next-Month Realised Volatility with Local Linear Models: Deterministic,
  Stochastic and Regime-Aware Locality on Fama-French Factors*
* *When Does Locality Help? Monte Carlo Local Linear Regression for Market Risk and Return
  Forecasting*

## Abstract

Financial markets move between calm and turbulent regimes, and the links between risk factors
and future market behaviour change with them. A single global linear model cannot adapt to
this. This dissertation asks whether *local* linear models, which learn from the historical
months most similar to the present, forecast next-month market risk better than global models.
It also asks whether locality works better when applied deterministically (one kernel-weighted
regression) or stochastically (Monte Carlo Local Linear Regression, MCLLR, which averages
regressions over kernel-sampled neighbourhoods).

Using the Fama-French five factors observed in month t (July 1963 to November 2025), the study
forecasts the market's realised volatility in month t+1. The target is constructed from the
daily version of the same Fama-French data as the square root of the sum of squared daily
market excess returns. Monthly proxies (absolute and squared returns) are shown to be much
noisier measures of risk. Locality is measured either on the factor returns or on a market
regime state (trailing volatility and momentum). Models are compared in matched pairs that
share the same kernel, features and nested tuning, under a 42-fold walk-forward design with
504 out-of-sample months. Accuracy is tested with Diebold-Mariano and Clark-West tests. MCLLR's
predictive variance is decomposed into epistemic (spread across sampled local models) and
aleatoric (local residual) parts, and interval calibration is evaluated. Controlled synthetic
regime-switching experiments with a known oracle show when locality can help.

Risk is highly predictable while returns are not. With the five factors alone, deterministic
locality roughly doubles the out-of-sample R² of a global ridge regression (17.9% vs 8.0%,
DM p < 0.001). Stochastic sampling is significantly *less* accurate than deterministic kernel
weighting with the same kernel (about 9% higher MSE, p ≤ 0.003). Regime-state and factor-space
neighbourhoods perform the same. Once past realised volatility is available, every linear model
reaches 38-41% OOS R², and neither the factors nor locality significantly improve on the HAR
benchmark. MCLLR's Monte Carlo spread alone gives badly under-covering intervals (5-14% at the
95% level). Adding the residual variance produces calibrated intervals (92-95%). The synthetic
experiments support these results. With known volatility regimes, persistence recovers about 84% of the
oracle's accuracy and five-factor locality 12–17%. Locality costs accuracy when no regimes exist, and its
gains grow with the length of the training window. The contribution is an evidence-based
map of where locality adds value in linear financial forecasting (risk, not returns) and of
which form of locality to use. It also includes a reusable methodology for building risk
targets and evaluating uncertainty from public factor data.

## Problem statement

Global linear factor models assume one fixed relationship between factors and the target. If
regimes exist, that relationship differs between calm and stressed markets, and the global fit
averages them away. Local models can adapt to this, but the literature gives no controlled
evidence on three questions: (i) whether locality helps *risk* forecasts, *return* forecasts,
or both; (ii) whether locality should be applied deterministically or stochastically; and
(iii) whether "similar months" should be defined by factor returns or by the market regime.

## Research questions and hypotheses

| | Question | Hypothesis | Evidence |
|---|---|---|---|
| RQ1 | Does locality improve next-month **risk** forecasts, and **return** forecasts, over global linear models? | H1: yes for risk (volatility clusters), not reliably for returns | `risk_realized_vol`, `main_results`, `window_sensitivity` |
| RQ2 | Is **stochastic** locality (MCLLR) more accurate or better calibrated than **deterministic** locality with the same kernel? | H2: stochastic sampling lowers variance and adds an epistemic uncertainty term | `risk_pairwise_dm`, `uncertainty_ablation` |
| RQ3 | Are **regime-state** neighbourhoods better than **factor-space** neighbourhoods? | H3: regime similarity is more relevant to risk than return similarity | `risk_pairwise_dm`, `synthetic_results` |
| RQ4 | Are the **predictive intervals** calibrated, and which uncertainty component matters? | H4: Monte Carlo spread alone is insufficient; adding residual variance calibrates | `uncertainty_ablation`, `synthetic_calibration` |
| RQ5 | Do the five factors add information **beyond past volatility** (HAR)? | H5: little, since volatility persistence dominates | `risk_pairwise_dm` |

Results: H1 is supported. H2 is rejected for accuracy and supported for calibration only
through the aleatoric term. H3 is not supported on real data (no significant difference). H4 is
supported. H5 is supported (no significant gain over HAR).

## Objectives

1. **Target construction.** Build a next-month realised-volatility target from daily
   Fama-French data. Show how it differs from monthly proxies, and document the temporal
   alignment (factors at t, outcome at t+1).
2. **Framework.** Implement global, deterministic-local and stochastic-local (MCLLR) linear
   models with identical kernels, preprocessing and nested walk-forward tuning, with locality in
   factor space or in a regime state.
3. **Comparative evaluation.** Compare the models on 504 out-of-sample months against the
   historical-mean and HAR benchmarks, using matched-pair Diebold-Mariano and Clark-West tests.
4. **Uncertainty.** Decompose the predictive variance into epistemic and aleatoric parts and
   evaluate interval coverage at 50/80/90/95%, interval score and NLL.
5. **Controlled validation.** Generate synthetic regime-switching data with a known oracle
   (four scenarios, five seeds, three training windows) to check when locality can help and
   whether the intervals are calibrated.
6. **Return contrast and robustness.** Repeat the comparison for next-month returns, across
   seeds, training windows and risk targets, and report negative results.

## Novelty and contribution

We do not claim that Monte Carlo sampling, kernel regression, ridge regression or volatility
forecasting are new. The contribution is the following:

1. **A controlled decomposition of locality.** Earlier comparisons of local and global models
   change several things at once: features, tuning, kernels and uncertainty. Here every model
   pair differs in exactly one design choice: global vs local, deterministic vs stochastic, or
   factor-space vs regime-state. They share the same kernel, the same 42 walk-forward folds and
   the same nested tuning. This makes it possible to attribute performance to that one choice.
2. **Regime-state locality with distinct roles for two feature spaces.** The regime state `Z`
   decides *which* months are relevant. The factors `X` are *what* is regressed. MCLLR as
   originally specified, and standard LWLR, use a single space for both.
3. **Uncertainty decomposition for MCLLR.** The predictive variance splits exactly into
   epistemic and aleatoric parts (`predict_components`). The ablation shows why the original
   MCLLR's intervals failed (36% coverage) and that the Monte Carlo spread is under 2% of the
   total variance.
4. **A reproducible risk-target methodology from public factor data.** The daily and monthly
   Fama-French files are combined with a consistency check. Four risk targets are compared,
   which shows that monthly proxies understate risk predictability by more than half
   (OOS R² of about 15% vs 38%).
5. **A synthetic benchmark with an oracle.** It shows the ceiling on achievable accuracy and
   when each form of locality can work. Real data cannot provide this.
6. **Negative findings, reported as evidence.** Stochastic sampling does not beat
   deterministic weighting. Locality does not reliably help returns. Neither the factors nor
   locality significantly beat HAR once volatility history is known.

## Scope and limitations

* US market, monthly horizon, linear local models only. GARCH-family and machine-learning
  benchmarks other than HAR are not included.
* Gaussian intervals for a positive target can have negative lower bounds. The
  `log_realized_vol` target avoids this.
* The regime state uses only the market factor's trailing volatility and momentum. Richer state
  definitions are future work.
* Synthetic scenarios are stylised. They test mechanisms, not real-world performance.
