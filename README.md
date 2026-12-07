# Local Risk Dynamics

[![tests](https://github.com/HarshDubey-12/local-risk-dynamics/actions/workflows/tests.yml/badge.svg)](https://github.com/HarshDubey-12/local-risk-dynamics/actions/workflows/tests.yml)

**Deterministic vs stochastic locality in linear models for forecasting next-month market volatility.**

Financial markets move between calm and turbulent regimes, while a global linear regression assumes
one fixed relationship. This project asks:

> Where, and in what form, does *locality* help linear models forecast next-month market **risk**
> (realised volatility) and **return** from the five Fama–French factors?

Locality is applied **deterministically** (one kernel-weighted ridge fit) or **stochastically**
(Monte Carlo Local Linear Regression, MCLLR: ridge fits on kernel-sampled neighbourhoods, averaged),
with "similar months" measured on the **factor returns** or on a **market regime state**. Models are
compared in matched pairs that share kernel, features, folds and tuning, so each difference isolates one
design choice. Synthetic regime-switching data with a known oracle tests the mechanisms.

Start here: [`docs/RESEARCH_DESIGN.md`](docs/RESEARCH_DESIGN.md) (title, abstract, objectives, novelty),
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) (what is forecast, from what, and how, with diagrams),
[`docs/SUPERVISOR_RESPONSE.md`](docs/SUPERVISOR_RESPONSE.md) (review remarks → changes).

![Research methodology](reports/figures/fig0a_methodology.png)

## Key findings

**Risk (primary; target = next-month realised volatility from daily Fama–French data, 504 out-of-sample months):**

- Risk is highly predictable: every model beats the historical mean (DM p < 0.05); the best reach **38–41% OOS R²**.
- **Locality helps the factor model:** deterministic local ridge doubles global ridge on the five factors
  (17.9% vs 8.0% OOS R², DM p < 0.001).
- **Deterministic beats stochastic locality:** with the same kernel, MCLLR is about 9% less accurate than
  local ridge (DM p ≤ 0.003). Regime-state and factor-space neighbourhoods perform the same (p > 0.5).
- **Persistence dominates:** once past realised volatility is a feature, all linear models reach 38–41%
  and none significantly beats the HAR benchmark (MCLLR vs HAR p = 0.16).
- **Uncertainty:** the Monte Carlo spread is < 2% of predictive variance (5–14% coverage of 95% intervals on
  its own); adding local residual variance gives 92.5–95% coverage.
- **Target construction matters:** the monthly proxy |r| correlates only 0.52 with realised volatility and
  shows a third or less of its predictability.
- **Synthetic data with a known oracle** confirm the mechanisms. Locality costs 0.4–1.3 points when
  there are no regimes, and recovers only part of switching loadings (+1.4% vs an oracle +8.3%). With
  volatility regimes, HAR reaches about 84% of the oracle's accuracy and five-factor locality 12–17%.
  Locality gains grow with the training window (local ridge 5–6% → 13–19% from 120 to 480 months).
  [`docs/SYNTHETIC_EXPERIMENTS.md`](docs/SYNTHETIC_EXPERIMENTS.md)

**Returns (secondary):** as originally specified MCLLR is significantly worse than the historical mean
(−6.6% OOS R²; 95% intervals cover 36%). The improved MCLLR is the best return model (+0.36%, Clark–West
p = 0.055, +1.2%/yr for a market-timing investor), but the edge is not robust to the training window.

Tables and figures: [`reports/README.md`](reports/README.md) and `reports/tables/risk_*.md`, `synthetic_*.md`;
discussion: [`docs/MODEL_ASSESSMENT.md`](docs/MODEL_ASSESSMENT.md).

## Repository structure

```
local-risk-dynamics/
├── README.md                     this file
├── docs/
│   ├── RESEARCH_DESIGN.md        title, abstract, objectives, research questions, novelty
│   ├── METHODOLOGY.md            targets, five-factor usage, models, uncertainty, evaluation
│   ├── SYNTHETIC_EXPERIMENTS.md  simulator design and synthetic results
│   ├── SUPERVISOR_RESPONSE.md    review remarks and where each is addressed
│   ├── MODEL_ASSESSMENT.md       results, diagnosis, improvements, conclusions
│   ├── PIPELINE.md               how the standard and improved pipelines work
│   ├── APP.md                    dashboard screens and design decisions
│   └── DATA.md                   data source, processing and citations
├── data/raw/                     Fama–French 5-factor monthly and daily data (Kenneth R. French Data Library)
├── lrd/                          Python package
│   ├── core/                     shared: data loading + validation, splits, model interface,
│   │                             metrics, significance tests, economic evaluation, tracking
│   ├── standard/                 original system: 7 models, configs, runners
│   ├── improved/                 improved system: train-only preparation, nested tuning,
│   │                             improved and regime-state MCLLR, deterministic local ridge, pipeline
│   ├── synthetic/                regime-switching simulator with a known oracle
│   └── comparison.py             runs both systems on shared folds; summaries and tests
├── experiments/                  YAML configs (standard/, improved/, synthetic/)
├── main.py                       end-to-end CLI
├── app/dashboard.py              interactive Streamlit dashboard (screens in app/views/)
├── scripts/                      make_report.py, run_risk_study.py, run_synthetic_experiments.py,
│                                 make_diagrams.py, build_app_results.py, improvement_study.py
├── reports/                      generated tables and figures for the dissertation
├── notebooks/                    four notebooks, one per analysis chapter
└── tests/                        core/, standard/, improved/, CLI, comparison and dashboard tests
```

The original system is preserved exactly at git tag `v1-standard`.

## Installation

Python 3.11–3.13.

```bash
git clone https://github.com/HarshDubey-12/local-risk-dynamics.git
cd local-risk-dynamics
pip install -r requirements.txt          # pinned runtime dependencies
pip install -r requirements-dev.txt      # + pytest and Jupyter
```

## Reproducing the results

```bash
python -m pytest                          # test suite
python scripts/make_diagrams.py           # methodology diagrams (seconds)
python scripts/run_risk_study.py          # realised-volatility study, targets, uncertainty ablation (~5 min)
python scripts/run_synthetic_experiments.py  # synthetic scenarios, windows, calibration (~30 min)
python scripts/make_report.py             # return-forecasting tables and figures (~20 min)
python scripts/build_app_results.py       # precomputed results for the dashboard (~1 min)
python main.py --system both --rolling    # both systems end to end via the CLI
streamlit run app/dashboard.py            # interactive dashboard
```

`reports/README.md` records the commit and data hash each report was generated from.

## Models

| Model | System | Locality | Uncertainty |
|---|---|---|---|
| Global OLS | standard | none | none |
| Ridge (α = 1) | standard | none | none |
| LWLR | standard | Gaussian kernel weights (deterministic) | none |
| Monte Carlo Linear | standard | none (random subsamples) | spread across fits |
| **MCLLR** (proposed) | standard | kernel-weighted sampling | spread across neighbourhoods |
| MCLLR without geometry | standard (ablation) | uniform sampling | spread across subsamples |
| MCLLR without stochasticity | standard (ablation) | m nearest months, kernel-weighted | none |
| Historical mean | improved (benchmark) | — | training standard deviation |
| Ridge (tuned) | improved | none | residual standard deviation |
| **MCLLR (improved)** | improved | kernel-weighted sampling on standardised factors | predictive (spread + residual variance) |
| **MCLLR (regime state)** | improved | kernel on market regime: trailing volatility and momentum | predictive |
| Local ridge | improved | one kernel-weighted ridge fit (factor space or regime state) | weighted residual variance |
| HAR | improved (risk benchmark) | none; realised volatility of the last 1, 3 and 12 months | residual standard deviation |

### How MCLLR works

For each query month x₀:

1. **Kernel weights** to every training month, wᵢ = exp(−‖xᵢ − x₀‖² / 2τ²), computed relative
   to the nearest month so they never underflow.
2. **Sampling probabilities** pᵢ = wᵢ / Σⱼ wⱼ.
3. **K neighbourhoods** of m months drawn without replacement with probabilities p.
4. **A linear fit per neighbourhood** — plain OLS in the original model, ridge in the improved one —
   and a prediction at x₀.
5. **Aggregation:** the mean of the K predictions is the forecast; their spread (plus, in the improved
   model, the local residual variance) is the uncertainty.

Locality is enforced by *sampling*, not by weighting the regression. Limiting cases:

- **τ → ∞:** all months equally likely, so MCLLR becomes per-query subsampled OLS (the
  *no-geometry* ablation, equivalent in expectation to Monte Carlo Linear).
- **m = n:** every neighbourhood is the whole training window, so every fit is global OLS,
  whatever τ is.
- **τ → 0:** the m nearest months are almost always chosen, which approaches the
  *no-stochasticity* ablation (without its kernel weighting).

## Evaluation methodology

- **Walk-forward:** 240-month training window, 12-month test window, refit every year — the same
  folds for every model of both systems.
- **Benchmark:** the training-window historical mean; **OOS R²** = 1 − SSE(model)/SSE(benchmark).
- **Significance:** Clark–West (appropriate for the nested benchmark, one-sided) and
  Diebold–Mariano (two-sided).
- **Calibration:** coverage of 50–99% intervals, interval score, Gaussian log-likelihood.
- **Economic value:** a mean-variance investor (γ = 3, weights in [0, 1.5]) times the market with
  each forecast; certainty-equivalent return gain and Sharpe ratio versus the historical-mean investor.
- **Robustness:** five random seeds for stochastic models; 120/240/360-month training windows;
  sub-periods before and after 2005 and stress months.
- **No look-ahead:** preparation (standardisation) and hyperparameter tuning use each fold's training
  window only; tests verify that no test month reaches any fit.

## Data

Monthly Fama/French 5 Factors (2x3), Kenneth R. French Data Library, July 1963 – November 2025, and the
daily version of the same file (used only to measure realised volatility). Features: the five factors at
month *t* (optionally plus realised volatility of month *t* and its 3/12-month means); targets: realised
volatility of month *t + 1* (risk) or the market excess return of month *t + 1* (return). The file is validated before use; validation
found and removed a duplicated 68-month block in the originally committed copy. Source, processing
and citations: [`docs/DATA.md`](docs/DATA.md).

## Notebooks

| Notebook | Contents |
|---|---|
| `notebooks/01_data_analysis.ipynb` | validation, distributions, regimes, predictability |
| `notebooks/02_standard_system.ipynb` | standard models, ablations, calibration |
| `notebooks/03_improved_system.ipynb` | improved and regime-state models, tuning stability |
| `notebooks/04_robustness_and_economics.ipynb` | seeds, windows, economic value, risk target |

Notebooks read the precomputed results (`app/data/default_run/`) and the report tables
(`reports/tables/`); run the reproduction commands above first.

## Dashboard

`streamlit run app/dashboard.py` opens four screens: project overview, data analysis, each model
(with live settings) and a comparison of any models from both systems. See [`docs/APP.md`](docs/APP.md).
To publish it, deploy the repository on [Streamlit Community Cloud](https://share.streamlit.io) with
main file `app/dashboard.py`.

## Licence and citation

Code: MIT licence (`LICENSE`). The Fama–French data is not covered by the licence; cite it as
described in [`docs/DATA.md`](docs/DATA.md).
