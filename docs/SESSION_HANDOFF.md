# Session handoff: Local Risk Dynamics

A summary of the work done in the previous Claude Code session (23 Oct – 27 Oct 2026),
so a new session can continue without re-reading that conversation. Written 7 Dec 2026.

Repository: https://github.com/HarshDubey-12/local-risk-dynamics (branch `main`).
Owner: HarshDubey-12. Purpose: a college (BITS Pilani WILP) master's dissertation.

---

## 1. What the project is

**Research question:** can regime-dependent financial behaviour be approximated by many small,
local linear models instead of one global model, with locality defined deterministically
(kernel distance) or stochastically (kernel-weighted sampling)?

**Proposed model:** Monte Carlo Local Linear Regression (MCLLR). For each query month it computes
Gaussian kernel weights to the training months, turns them into sampling probabilities, draws K
neighbourhoods of m months without replacement, fits a linear model to each, and reports the mean
forecast and the spread as uncertainty.

**Data:** Fama–French five monthly factors (Kenneth R. French Data Library, CRSP vintage 202511),
Jul 1963 – Nov 2025. Features = factors at month t; target = market excess return (Mkt-RF) at t+1
(or its absolute value for the risk experiment). 748 forecasting months.

**Evaluation protocol (shared by every model):** walk-forward, 240-month train window, 12-month
test window → 42 folds, 504 test months (Jul 1983 – Jun 2025). Benchmark = training-window
historical mean. OOS R² = 1 − SSE(model)/SSE(benchmark). Clark–West (one-sided, nested benchmark)
and Diebold–Mariano tests; calibration (coverage 50–99%, interval score, Gaussian NLL); economic
value (mean-variance investor, γ = 3, weights clipped to [0, 1.5], trailing 60-month variance,
CER gain and Sharpe); robustness over 5 seeds and 120/240/360-month windows.

---

## 2. Headline results (all reproducible with `python scripts/make_report.py`)

| Finding | Numbers |
|---|---|
| Original MCLLR fails for returns | OOS R² −6.58%, significantly worse than benchmark (DM p = 0.011), 95% intervals cover 36% |
| Improved MCLLR is the best return forecaster | +0.36% OOS R², CW p = 0.055, 94.2% coverage, CER gain +1.22%/yr, Sharpe 0.54 vs 0.46 |
| …robust across seeds | +0.16% to +0.34% over 5 seeds |
| …but NOT robust to training window | −0.51% (120 months), −0.13% (360 months) |
| **Locality wins for risk forecasting** | Regime-state MCLLR on \|next-month return\|: **+4.65% OOS R², DM p = 0.001, CW p < 0.001**; improved MCLLR +3.45%; tuned ridge +2.66% |

Narrative: stochastic locality captures regime-dependent **risk** dynamics, not return predictability.
Full discussion: `docs/MODEL_ASSESSMENT.md`; all tables/figures: `reports/README.md`.

---

## 3. Repository layout (current)

```
lrd/                          Python package
  core/                       shared by both systems
    base.py                   LocalRiskModel interface
    data/loader.py            load_fama_french(path, target="return"|"abs_return"); rejects duplicate/unsorted months
    data/validation.py        validate_fama_french() → ValidationReport (missing/garbage/duplicates/gaps/outliers, markdown report)
    data/preprocessing.py     time_series_split
    data/pipeline.py          DataPipeline/Dataset (hash)
    evaluation/metrics.py     rmse, mae, r2, coverage, interval score, NLL …
    evaluation/evaluator.py   Evaluator.evaluate (accuracy + calibration only)
    evaluation/rolling.py     walk_forward_splits, evaluate_walk_forward
    evaluation/significance.py  oos_r2, diebold_mariano, clark_west
    evaluation/backtesting.py   √12 portfolio stats, trailing_variance, timing_weights, certainty_equivalent, economic_value
    tracking.py               ExperimentTracker (experiments/logs/, gitignored)
    utils/                    kernels, sampling, plotting
  standard/                   ORIGINAL system
    config.py                 ModelConfig, ExperimentConfig (YAML)
    models/                   global_linear, ridge_linear, lwlr, mc_linear, mcllr, mcllr_ablations, factory (ModelFactory)
    experiments/              runner, rolling_runner, sweep, tuning
  improved/                   IMPROVED system
    preprocessing.py          Standardizer, Winsorizer, PreparedModel (train-only prep)
    models/                   HistoricalMean, RidgeRegression, ImprovedMCLLR (local ridge, Gumbel top-k, batched fits,
                              predictive std), RegimeMCLLR (kernel on trailing 12-m market vol + momentum)
    tuning.py                 TunedModel (nested walk-forward inside each fold)
    config.py                 ImprovedModelConfig, ImprovedExperimentConfig (target, inner windows, grid/params)
    pipeline.py               ImprovedPipeline → ImprovedResults (summary/folds/predictions/tuning/validation report)
  comparison.py               runs any model of either system on shared folds; summarize (OOS R², DM, CW, coverage,
                              CER gain, Sharpe, sub-periods, folds won), pairwise_dm, seed/window overrides, save/load
experiments/standard/*.yaml   standard configs (config_comparison.yaml is the default; bandwidth 0.08)
experiments/improved/config_improved.yaml   4 models: historical_mean, ridge, mcllr_improved, mcllr_regime
experiments/improved/config_risk.yaml       same models, target: abs_return
main.py                       CLI: --system standard|improved|both, --rolling, --models, --output-dir, --no-track
app/dashboard.py              Streamlit dashboard entry (screens in app/views/: overview, data_analysis, models, comparison)
app/catalog.py, engine.py, charts.py        content (11 models), cached runs, Altair helpers
app/data/default_run/         precomputed results for the dashboard (11 runs; hash-checked vs data + model keys)
scripts/make_report.py        regenerates reports/ (main results, 5 seeds, 3 windows, risk target, 7 figures) ~20 min
scripts/build_app_results.py  rebuilds app/data/default_run (~3.5 min)
scripts/improvement_study.py  the experiment that motivated the improvements (MODEL_ASSESSMENT §4)
reports/                      README.md (index with all tables), tables/*.md|csv, figures/fig1..fig7.png
notebooks/                    01_data_analysis, 02_standard_system, 03_improved_system, 04_robustness_and_economics (executed)
docs/                         MODEL_ASSESSMENT.md, PIPELINE.md, APP.md, DATA.md (source + citations), SESSION_HANDOFF.md
tests/                        core/, standard/, improved/, test_main.py, test_comparison.py, test_dashboard.py (207 tests)
data/raw/F-F_Research_Data_5_Factors_2x3.csv
requirements.txt (pinned runtime), requirements-dev.txt (+pytest, notebook, nbconvert, ipykernel<8), pyproject.toml
.github/workflows/tests.yml   CI on Python 3.11 and 3.13 (passing on fd5d379)
LICENSE                       MIT, holder "HarshDubey-12" (user may want their full name)
```

Git tag `v1-standard` (= commit 2ab1391) preserves the original system before restructuring,
including the corrupted data file.

---

## 4. Chronology of work (previous session)

1. **Assessment** of the original codebase (functionality, scalability, fault tolerance, breaking points).
2. **Critical fixes** (d3d76df): MCLLR probability normalisation crash for small bandwidths; bandwidth 1.0 → 0.08
   (1.0 gave no locality on decimal returns); no-stochasticity ablation made bandwidth-dependent; config
   validation; tracker and sweep bugs; `Data/` → `data/`.
3. **`main.py` CLI** (793af35), first Streamlit app (f76f598).
4. **Model assessment + improvement study** (2ab1391): original MCLLR significantly worse than ridge; local ridge +
   predictive variance made it best.
5. **Restructure** into `lrd/{core,standard,improved}` (8ca3d42); tag `v1-standard`.
6. **Improved system** (2296b03): data validation (found a **duplicated 68-month block** at the top of the raw CSV —
   removed; loader now rejects duplicates), train-only preprocessing, ImprovedMCLLR, nested tuning, pipeline,
   `main.py --system`.
7. **Dashboard rebuilt from scratch** (d853a6f, c666b25): `app/dashboard.py`, 4 screens (Project overview, Data
   analysis, Models with custom runs, Comparison), precomputed results, browser-tested fixes.
8. **Dissertation readiness** (fd5d379): Clark–West; backtesting rewritten (√12, economic value); RegimeMCLLR;
   abs-return risk target; seed/window robustness + `make_report.py`; pinned deps; CI; LICENSE; docs/DATA.md;
   renames `ModelCofig`→`ModelConfig`, `Modelfactory`→`ModelFactory`; LWLR silent-zero fix; stale notebooks,
   `print_bundle/`, `# Code Citations.txt`, `scripts/peek_csv.py`, `lrd/standard/models/utils.py` removed; 4 new
   executed notebooks; README rewritten; MODEL_ASSESSMENT updated with all new results.

---

## 5. Documents produced outside the code

- **Claude Doc (dissertation draft):** "Local Risk Dynamics: Deterministic vs Stochastic Locality in Linear Models
  for Financial Risk", https://claude.ai/artifact/SR4VPLubA1P4j5wTDAdT5Z — abstract, 8 sections, 4 figures,
  references, reproducibility appendix. The user has edited it since (rev 43+). References are from memory:
  volumes/pages should be verified. A Word export of it sits untracked in the repo root:
  `Local Risk Dynamics Deterministic vs Stochastic Locality in Linear Models for Financial Risk.docx`.
- **Abstract-submission outline (BITS WILP template):** `docs/submission/Dissertation_Outline_Local_Risk_Dynamics.docx`,
  built by text-replacing the user's sample template (`C:\Users\lovey\Downloads\Dissertation.docx`) so the format is
  identical. Contents page numbers set to 2,3,3,4,4,5,6,6 (verified with Word). Plan of Work: 7 phases,
  18 Oct 2026 – 16 Feb 2027 (abstract window 22–28 Oct 2026; submission before 31 Jan 2027; viva 1–16 Feb 2027).
  Placeholders left for: student name, BITS ID, course no., degree, organisation, supervisor/examiner table.
  Semester line set to "FIRST SEMESTER OF ACADEMIC YEAR 2026-2027" (user to confirm). No PDF was produced
  (Word automation failed mid-session); user can Save As PDF in Word.
- **Supervisor remarks draft** (given in chat, NOT yet inserted into the outline): supervisor is Avnish Kumar,
  Wipro, Pune, Kumar.avnish@wipro.com. Draft text:
  > The study and project seem very promising. The student has covered the relevant literature on financial risk
  > modelling and forecasting, and the topic is in line with current research in machine learning and finance. The
  > project is suitable in scope and depth for a dissertation at the master's level. The planned work is well
  > structured, with a clear method for building the models and comparing them fairly with standard approaches. It
  > also includes a working prototype with an interactive dashboard to present the results, which adds practical
  > value to the study. The project has the potential to lead to a publication in future. From my initial
  > discussions with the student, I found the student to be sincere, hard-working and capable of carrying out the
  > work in a systematic research manner. I approve the above project as the supervisor.

---

## 6. Uncommitted state and open items

Uncommitted on `main` (as of 7 Dec 2026):
- `notebooks/*.ipynb` (re-executed outputs) and `reports/README.md` (commit line corrected to
  "c666b25 + uncommitted changes") — should be committed.
- Untracked: `docs/submission/` (outline .docx) and the root-level dissertation .docx export — the user has not
  decided whether to commit these (they will contain personal details); `.claude/` (local launch config, never commit).

Open items:
1. Decide on committing the two Word files; then commit and push (a commit was requested once and interrupted).
2. Insert the supervisor remarks and supervisor details into the outline .docx if the user wants (offered, not done).
3. Verify reference details (volumes/pages) in the Claude Doc and the outline.
4. LICENSE holder name ("HarshDubey-12") — user may want their full name.
5. Optional further work (MODEL_ASSESSMENT §9): forecast combination / Campbell–Thompson restrictions;
   realised volatility from daily data with GARCH/HAR benchmarks; richer regime states; other markets.
6. Streamlit Cloud: if deployed, the main file path must be `app/dashboard.py`.

---

## 7. How to run

```bash
pip install -r requirements-dev.txt
python -m pytest                          # 207 tests
python -m streamlit run app/dashboard.py  # dashboard
python main.py --system both --rolling    # CLI, both systems
python scripts/make_report.py             # all dissertation tables/figures (~20 min)
python scripts/build_app_results.py       # rebuild dashboard results after data/config changes
```

Notes for the next session: Python 3.13 locally with numpy 2.3.0 / pandas 2.3.0 / streamlit 1.45.1; pandoc and
LibreOffice are not installed, Microsoft Word is (COM automation worked, then failed with CO_E_SERVER_EXEC_FAILURE);
`gh` CLI is not installed (check CI via the GitHub Actions page).
