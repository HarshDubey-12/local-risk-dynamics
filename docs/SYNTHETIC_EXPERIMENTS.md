# Synthetic experiments

The synthetic experiments check whether the real-data results reflect the mechanisms they are
attributed to. Where regimes exist and are known, locality on the five factors recovers about
12–17% of the best achievable risk accuracy and volatility persistence recovers about 84%. Where
there is no structure, locality costs 0.4–1.3 percentage points of OOS R². Gains from locality grow
with the training window. All three findings match the real data.

* Code: `lrd/synthetic/` (generator and scenarios), `experiments/synthetic/config_synthetic.yaml` (models)
* Run: `python scripts/run_synthetic_experiments.py` (about 30 minutes)
* Output: `reports/tables/synthetic_*.md`, `reports/figures/fig11_synthetic_example.png`,
  `fig12_synthetic_r2.png`, `reports/synthetic/raw_runs.csv`

Synthetic results are reported separately and are never combined with the Fama–French evidence.

## Why synthetic data

The real sample has 748 forecast months, no labelled regimes and no known "true" forecast. It can
show that one model beats another. It cannot show *why*, how far either is from the best possible
forecast, or whether an interval is correctly sized. A simulator with a known data-generating process
can answer all three.

## Data-generating process

* **Regimes.** A Markov chain s_t. The three-regime scenarios (calm / volatile / crisis) have monthly
  market volatility of 3%, 5% and 10% and persistence 0.96 / 0.90 / 0.80. They spend roughly
  57% / 35% / 8% of months in each regime.
* **Daily returns inside each month.** There are 21 trading days per month. Daily excess return:
  `r_{t,d} = (β_{s_{t-1}}ᵀ X_{t-1} + μ_{s_t}) / 21 + σ_{s_t}/√21 · z`. Mkt-RF_t is the monthly sum and
  RVOL_t = √Σ r²: exactly the construction used on the real data.
* **The other four factors** have regime-dependent means, volatilities and correlations with the market shock.
* **Features and targets** are aligned exactly as for the real data. Features are the 5 factors at t
  plus RVOL_t, RVOL_3m and RVOL_12m. Targets are Mkt-RF_{t+1} and RVOL_{t+1}.
* **Oracle.** The true conditional mean and standard deviation, given the true regime s_t and the
  factors X_t. No model can beat it in expectation, so it marks the ceiling on accuracy. Its own 95%
  intervals cover 96%.

## Scenarios

Each scenario switches on one mechanism:

| Scenario | Regimes | What changes | What should win |
|---|---|---|---|
| `stable` (control) | 1 | nothing | the global model; locality should only add noise |
| `beta_switching` | 2 | factor loadings flip sign; volatility is the same in both regimes | factor-space locality, for returns |
| `vol_switching` | 3 | volatility (3% / 5% / 10%); loadings are constant | volatility persistence and regime-state locality, for risk |
| `full` | 3 | volatility, loadings and factor correlations | the closest analogue of the real-market hypothesis |

## Protocol

The protocol is the same as for the real data: 750 months, 240-month training window, 12-month test
window, 42 folds and 504 test months, nested tuning of the ridge penalty, and the historical-mean
benchmark. Each configuration is run with 5 seeds, so there are 4 scenarios × 2 targets × 5 seeds =
40 runs of 8 models plus the oracle. A further 30 runs vary the training window (120, 240 and 480
months) on the `full` scenario.

## Results

OOS R² (%) against the historical mean, mean (standard deviation) over 5 seeds
(`reports/tables/synthetic_results.md`):

| Model | stable / return | stable / RV | beta_switching / return | vol_switching / RV | full / return | full / RV |
|---|---|---|---|---|---|---|
| Oracle (ceiling) | +1.5 (0.5) | +0.3 (0.3) | +8.3 (3.7) | +63.5 (8.8) | +4.2 (3.0) | +63.8 (8.6) |
| HAR | −0.7 (0.1) | −0.3 (0.3) | −0.7 (0.3) | +53.3 (10.3) | −0.6 (0.7) | +53.4 (10.4) |
| Ridge, 5 factors (global) | −0.1 (0.3) | −0.5 (0.3) | +0.3 (1.1) | −1.4 (0.6) | −0.8 (1.0) | +0.3 (1.5) |
| Local ridge, factor space (det.) | −0.6 (0.4) | −1.1 (0.3) | **+1.4 (1.4)** | +7.5 (5.2) | −1.7 (1.7) | +9.0 (6.0) |
| MCLLR, factor space (stoch.) | −0.4 (0.3) | −0.8 (0.3) | +1.2 (1.2) | +6.6 (4.4) | −1.1 (1.3) | +8.1 (4.9) |
| Local ridge, regime state (det.) | −1.2 (0.9) | −1.3 (0.8) | −0.4 (1.6) | +10.5 (9.1) | −8.4 (14.9) | +7.8 (12.8) |
| MCLLR, regime state (stoch.) | −0.6 (0.8) | −1.3 (0.3) | +0.3 (1.3) | +8.8 (4.1) | +0.1 (2.0) | +9.2 (4.2) |
| MCLLR, regime state, + RV (stoch.) | −1.0 (0.6) | −1.3 (0.3) | −0.2 (1.3) | +51.1 (11.2) | +0.6 (2.4) | +51.3 (10.9) |

![Synthetic OOS R² by scenario and target](../reports/figures/fig12_synthetic_r2.png)

### What the scenarios show

1. **Control: locality has a cost.** In `stable`, no model beats the historical mean, and the local
   models lose 0.4–1.3 percentage points. This is the variance of fitting on neighbourhoods when there
   is no regime to find. It matches the return results on real data.
2. **Factor-space locality finds switching loadings, but only partly.** In `beta_switching`, the
   global model averages opposite loadings to nearly nothing (+0.3%). Factor-space locality recovers
   +1.2% to +1.4%, against an oracle ceiling of +8.3%. Regime-state locality cannot see this regime,
   because volatility does not change, and gains nothing (as designed). With 240 months and a weak
   signal, local models recover only about a sixth of what is available.
3. **Risk regimes are mostly captured by persistence.** In `vol_switching` and `full`, HAR reaches
   53% against an oracle of 64%, about 84% of the ceiling. Locality on the five factors reaches 7–10%
   (12–17% of the ceiling), while the global five-factor model reaches about 0%. Adding RV features to
   MCLLR brings it to 51%, close to HAR. This is the real-data pattern: locality helps the factor
   model substantially, but persistence carries most of the predictable risk.
4. **Deterministic vs stochastic.** In factor space, local ridge is slightly more accurate than MCLLR
   (+9.0 vs +8.1, +7.5 vs +6.6), as on real data. In regime space the deterministic fit is much less
   *stable*: its seed-to-seed standard deviation is 9–15 points, against 2–4 for MCLLR. For `full` returns it
   collapses in some seeds (mean −8.4%, sd 14.9). Averaging over sampled neighbourhoods protects
   against a kernel that concentrates on a few similar months. This is the one setting where
   stochastic sampling shows a measurable benefit.
5. **Where each locality helps** (`full` scenario, MSE relative to the benchmark within each true
   regime; `synthetic_by_regime.md`):

   | Model (RV target) | calm | volatile | crisis |
   |---|---|---|---|
   | Oracle | 0.29 | 0.68 | 0.27 |
   | HAR | 0.38 | 0.84 | 0.37 |
   | Local ridge, factor space | 0.88 | 1.06 | 0.87 |
   | MCLLR, regime state | 0.74 | 1.05 | 0.98 |

   Regime-state neighbourhoods help most in calm months, and factor-space neighbourhoods help most in
   crisis months, when this month's large factor moves carry the signal. Both lose slightly in the
   transitional "volatile" regime. This explains why the two spaces tie on real data: each wins in
   different months.

### Sample size: training-window sensitivity (`full` scenario, `synthetic_windows.md`)

| Model (RV target) | 120 months | 240 months | 480 months |
|---|---|---|---|
| Oracle | +64.3 | +66.4 | +66.0 |
| HAR | +52.2 | +56.3 | +58.7 |
| Ridge, 5 factors (global) | +0.5 | +1.7 | +2.2 |
| Local ridge, factor space | +6.3 | +11.0 | +13.4 |
| Local ridge, regime state | +5.0 | +16.6 | +18.5 |
| MCLLR, regime state | +6.4 | +11.3 | +10.4 |
| MCLLR, regime state, + RV | +46.3 | +54.2 | +57.5 |

Locality is data-hungry. The deterministic local models gain 7–14 points between 120 and 480 months,
while the global models change little. This confirms the supervisor's concern that the real sample
limits what local models can show. A 240-month window is a compromise: shorter windows starve the
neighbourhoods, and longer ones leave fewer folds.

### Calibration (`synthetic_calibration.md`)

Averaged over all scenarios, the 95% intervals of every model cover 94.7–95.6% (oracle: 96.0%). At
the 50% level, the coverage of realised volatility rises to 51–59%, because the target is skewed.
Both match the real-data calibration. The combined epistemic and aleatoric variance gives calibrated
intervals when the noise model is right.

![One simulated path of the full scenario with regimes and forecasts](../reports/figures/fig11_synthetic_example.png)

## Limitations

* The scenarios are stylised: Gaussian daily shocks, a three-state chain, and no volatility clustering
  within a regime. They test mechanisms, not real-world performance.
* The oracle knows the true regime. Real models must infer it, so the oracle bound is optimistic.
* Hyperparameter grids are smaller than in the real experiments, to keep 70 runs affordable.
