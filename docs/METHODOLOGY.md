# Methodology

This document explains **what** is forecast, **from what**, and **how**, step by step.
The two diagrams are in `reports/figures/`:

* `fig0a_methodology.png`: the end-to-end research pipeline (seven stages)
* `fig0b_mcllr_architecture.png`: how regime-state MCLLR produces one forecast

Regenerate them with `python scripts/make_diagrams.py`.

```mermaid
flowchart TD
    A["1 Data<br/>Fama-French 5 factors, monthly + daily<br/>Jul 1963 - Nov 2025"] --> B["2 Validation and alignment<br/>missing, duplicates, gaps, outliers<br/>daily vs monthly consistency"]
    B --> C["3 Features at t, target at t+1<br/>X_t = 5 factors (+ RVOL history)<br/>Z_t = regime state<br/>y = RVOL_t+1 (risk) or Mkt-RF_t+1 (return)"]
    C --> D["4 Walk-forward protocol<br/>240-month train, 12-month test, 42 folds<br/>train-only preprocessing and nested tuning"]
    S["Synthetic regime-switching data<br/>known truth (oracle)"] --> D
    D --> E["5 Models<br/>benchmarks, global, deterministic local, stochastic local<br/>factor-space vs regime-space locality"]
    E --> F["6 Uncertainty<br/>epistemic + aleatoric variance<br/>prediction intervals"]
    F --> G["7 Evaluation<br/>OOS R2, DM / CW tests, calibration,<br/>economic value, robustness"]
```

---

## 1. Risk forecasting vs return forecasting

The project studies two forecasting problems that are easy to confuse:

| | Return forecasting | Risk forecasting |
|---|---|---|
| Question | Which way, and how far, will the market move next month? | How much will the market move next month, in either direction? |
| Target at t+1 | `Mkt-RF_{t+1}` (signed) | `RVOL_{t+1}`, realised volatility (unsigned) |
| Typical predictability | Very low: OOS R² of about ±1% is normal | High: volatility clusters, so OOS R² of 30-45% is normal |
| Natural benchmark | Historical mean (Welch and Goyal, 2008) | Historical mean, and HAR, which uses past volatility (Corsi, 2009) |
| Economic use | Market timing: CER gain, Sharpe ratio | Risk budgeting, VaR, position sizing |

A model can forecast one and not the other. A market can rise or fall in calm or turbulent
conditions, so knowing the size of the next move says nothing about its sign.
**Risk forecasting is the primary problem of this dissertation.** Return forecasting is kept
as a secondary experiment. Its negative result is evidence too: locality does not help
everywhere.

## 2. How the five factors are used for next-month forecasting

Every row of the dataset pairs information available at the **end of month t** with an
outcome in **month t+1**. This is one-step-ahead forecasting:

```
month t (known)                                      month t+1 (forecast)
--------------------------------------------         --------------------
X_t = [Mkt-RF_t, SMB_t, HML_t, RMW_t, CMA_t]   --->  RVOL_{t+1}   (risk)
      (+ RVOL_t, RVOL_3m, RVOL_12m)                  Mkt-RF_{t+1} (return)
Z_t = [trailing 12-m vol of Mkt-RF, 12-m momentum]
```

* **Factor returns `X_t`** are the regressors. They are *explanatory variables*, not five
  measurements of volatility. Size, value, profitability and investment spreads move
  differently in calm and stressed markets, so they carry information about the coming regime.
* **Regime state `Z_t`** is used only to measure *similarity between months*, which decides
  which historical months the local model learns from. It is built from months t-11 to t only.
* **Realised-volatility history** (`RVOL_t`, and its 3- and 12-month means) is added in the
  `factors_rv` feature set. It is needed to compare fairly with the HAR benchmark and to ask
  whether the factors add anything once past volatility is known.

Worked example: at the end of March, the model takes March's five factor returns (plus
March's realised volatility and the regime state from April of the previous year to March)
and forecasts April's realised volatility. April's data is never used for that forecast.
Training pairs are (Jan → Feb), (Feb → Mar), and so on, inside the 240-month training window.

Code: `lrd/core/data/loader.py` (`load_fama_french(path, target=..., features=...)`).

## 3. Constructing the volatility target from the Fama-French data

Source: Kenneth French Data Library, *Fama/French 5 Factors (2x3)*, in its **monthly** file
(`data/raw/F-F_Research_Data_5_Factors_2x3.csv`) and its **daily** file
(`data/raw/F-F_Research_Data_5_Factors_2x3_daily.csv`). The daily file has the same factors and
the same construction, at daily frequency. Code: `lrd/core/data/risk_targets.py`.

**Step 1.** Read daily `Mkt-RF` (percent → decimal). Reject duplicated or unsorted days.

**Step 2.** For each calendar month m, with daily excess returns r_d on its D_m trading days:

```
realised variance    RV_m   = Σ_{d ∈ m} r_d²
realised volatility  RVOL_m = √RV_m                     (monthly units, not annualised)
```

Months with fewer than 15 trading days are treated as incomplete. None occur: there are
15 to 23 days per month, with a median of 21.

**Step 3.** Align the months. The target of row t is `RVOL_{t+1}`, the realised volatility of
the following month. This is the same one-month shift as the return target, so every target
uses the same 748 forecast months and the same walk-forward folds.

**Step 4.** Check consistency. Daily `Mkt-RF` compounded to months matches the monthly file
(correlation 1.0000, mean absolute difference 0.018 percentage points). See
`reports/tables/daily_monthly_check.md`.

Why realised volatility and not a monthly proxy: a single monthly return is a very noisy
measurement of that month's volatility. The correlation between `|Mkt-RF_{t+1}|` and
`RVOL_{t+1}` is only 0.52 (`reports/figures/fig8_risk_target_construction.png`). Four targets
are compared (`reports/tables/risk_target_comparison.md`):

| Target key | Definition | Status |
|---|---|---|
| `realized_vol` | `RVOL_{t+1}` from daily data | **primary** |
| `log_realized_vol` | `log RVOL_{t+1}` | robustness: closer to Gaussian, so intervals stay positive |
| `abs_return` | `\|Mkt-RF_{t+1}\|` | monthly proxy (the earlier version of the project) |
| `sq_return` | `(Mkt-RF_{t+1})²` | monthly variance proxy |

Proxy targets give much lower OOS R² (about 15% at best, against 38-45% for realised
volatility). This is not because volatility is less predictable. The proxy adds measurement
noise that no model can forecast. This is why the methodology uses the daily data.

Vintage note: the monthly file uses the 202511 CRSP vintage and the daily file the 202609
vintage. The target and the RVOL features come only from the daily file, and the five factor
features come only from the monthly file. The consistency check above shows that the vintage
differences are negligible.

## 4. Walk-forward protocol (no look-ahead)

* 240-month training window, 12-month test window, rolled forward 12 months at a time:
  42 folds and 504 out-of-sample months (Jul 1983 - Jun 2025, target months Aug 1983 - Jul 2025).
* Standardisation, column selection and winsorising are fitted on the training window only
  (`lrd/improved/preprocessing.py`).
* Hyperparameters (bandwidth, ridge penalty) are chosen by a *nested* walk-forward inside each
  training window (180-month inner train, 12-month inner test; `lrd/improved/tuning.py`).
* The regime state for the first test month uses the end of the training window as history.
  It never uses test data.

## 5. Models

All models see the same folds, features and preprocessing. They are arranged as **matched
pairs** so that each comparison isolates one design choice
(`experiments/improved/config_realized_vol.yaml`).

| Family | Model | Locality |
|---|---|---|
| Benchmark | Historical mean | none |
| Benchmark | HAR: ridge on `RVOL_t`, `RVOL_3m`, `RVOL_12m` | none |
| Global linear | Ridge on 5 factors (and on 5 factors + RV) | none |
| Deterministic local | Local ridge (LWLR with a ridge penalty): **one** fit, kernel-weighted | factor space or regime space |
| Stochastic local | MCLLR: **K = 50** fits on neighbourhoods of m = 160 months, **sampled** with kernel probabilities | factor space or regime space |

**Kernel.** `w_i = exp(-d_i² / 2h²)`, where `d_i` is the Euclidean distance between month i and
the query month, measured on the standardised factors (factor space) or on the standardised
regime state `Z` (regime space).

**Deterministic vs stochastic.** Both use exactly the same weights `w_i`.
* Local ridge solves `β = (XᵀWX + αI)⁻¹XᵀWy` once.
* MCLLR draws K neighbourhoods without replacement with `P(i) ∝ w_i` (Gumbel top-k), fits
  `β_k = (X_kᵀX_k + αmI)⁻¹X_kᵀy_k` on each, and averages `ŷ = mean_k x_tᵀβ_k`.

Code: `lrd/improved/models/` (`mcllr.py`, `regime.py`, `local_ridge.py`, `ridge.py`,
`benchmark.py`).

## 6. Uncertainty estimation

MCLLR returns a predictive distribution `N(ŷ, σ²)` with

```
σ² =  Var_k( ŷ_k )                  epistemic: disagreement between the K local models
    + mean_k( RSS_k / (m - p) )      aleatoric: noise the local linear model cannot explain
```

* **Epistemic** uncertainty shrinks with more, or more relevant, data. It is large when the
  neighbourhoods disagree, for example for unusual market states.
* **Aleatoric** uncertainty is irreducible month-to-month noise.
* Deterministic local ridge has no model spread, so its interval uses the kernel-weighted
  residual variance, with a degrees-of-freedom correction based on the Kish effective sample size.
* Global ridge uses its residual standard deviation. The historical mean uses the training
  standard deviation.

**Ablation** (`reports/tables/uncertainty_ablation.md`, `predict_components` in `mcllr.py`): the
forecasts from the main run are decomposed exactly. Intervals built from epistemic variance
alone cover only 5-14% of outcomes at the 95% level. Aleatoric variance makes up more than 98%
of the total, and the combined intervals reach 92-95% coverage. So the spread across Monte
Carlo models alone is *not* a valid uncertainty measure. This corrects the original MCLLR,
whose 95% intervals covered 36% of return outcomes.

Limitation: Gaussian intervals on a positive quantity can have negative lower bounds (in 35-57%
of months for the 95% interval). The `log_realized_vol` target removes this. Intervals for
log-volatility, exponentiated, are always positive.

On synthetic data, the true conditional standard deviation is known, so coverage can be
compared with an oracle (`reports/tables/synthetic_calibration.md`).

## 7. Evaluation

| Aspect | Measure | Code |
|---|---|---|
| Accuracy | RMSE, MAE, OOS R² = 1 − SSE(model)/SSE(historical mean) | `lrd/core/evaluation/` |
| Significance | Diebold-Mariano (equal accuracy), Clark-West (nested vs historical mean) | `significance.py` |
| Matched pairs | DM test of each design choice against its counterpart | `scripts/run_risk_study.py` |
| Calibration | coverage at 50/80/90/95%, interval score, Gaussian NLL | `metrics.py` |
| Economic value | mean-variance investor, CER gain, Sharpe (return target only) | `backtesting.py` |
| Robustness | 5 seeds; 120/240/360-month windows; 4 risk targets; synthetic data | `scripts/make_report.py`, `run_*` |

## 8. Reproducing everything

```bash
python scripts/make_diagrams.py            # methodology diagrams (seconds)
python scripts/run_risk_study.py           # realised-volatility study, target comparison, ablation (~5 min)
python scripts/run_synthetic_experiments.py  # synthetic scenarios (~25 min)
python scripts/make_report.py              # return-forecasting tables, seeds, windows (~20 min)
```
