# Response to supervisor observations

Each observation, what changed, and where to find it. Front-matter wording (title, abstract,
objectives, novelty) is in [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md). The full method is in
[METHODOLOGY.md](METHODOLOGY.md).

| # | Observation | What was done | Where |
|---|---|---|---|
| 1 | Clarity in title, abstract, objectives | Title now names the variable (next-month market volatility), the method family and the comparison. The abstract states the problem, data, target, method, evaluation and actual results, including negative ones. Six objectives, each linked to an experiment, and five research questions with hypotheses and outcomes. | `docs/RESEARCH_DESIGN.md` |
| 2 | Methodology diagram; explain *what* and *how* | Two diagrams: (a) the seven-stage research pipeline from raw data to evaluation, with the synthetic branch and the research questions; (b) how regime-state MCLLR produces one forecast, with its deterministic and factor-space counterparts. A Mermaid version renders on GitHub. | `reports/figures/fig0a_methodology.png`, `fig0b_mcllr_architecture.png`, `docs/METHODOLOGY.md` |
| 3 | Highlight risk forecasting vs return forecasting | Side-by-side comparison (question, target, predictability, benchmark, economic use). Risk is now the primary problem and return the secondary contrast. Results show that risk is predictable (38-45% OOS R²) and returns are not (under 0.5%, not robust). | `docs/METHODOLOGY.md` §1, `reports/tables/risk_realized_vol.md`, `reports/tables/main_results.md` |
| 4 | Proper methodology for the volatility target from the F-F 5 data | The target is now **realised volatility** from the daily Fama-French 5-factor file: `RVOL_{t+1} = sqrt(Σ_d Mkt-RF_d²)` over the trading days of month t+1. Step-by-step construction, alignment, a check against the monthly file (corr 1.0000), and a comparison of four targets showing that the old proxy \|r\| correlates only 0.52 with true realised volatility. | `lrd/core/data/risk_targets.py`, `docs/METHODOLOGY.md` §3, `reports/tables/risk_target_comparison.md`, `daily_monthly_check.md`, `fig8_risk_target_construction.png` |
| 5 | Missing novelty | Six contributions stated precisely, without claiming any single technique as new. The core contribution is a matched-pair design that isolates global vs local, deterministic vs stochastic and factor-space vs regime-state locality under identical kernels and tuning, plus the MCLLR uncertainty decomposition. A new **deterministic local ridge** model was added so that the "deterministic vs stochastic" question in the title is actually tested. | `docs/RESEARCH_DESIGN.md` (Novelty), `lrd/improved/models/local_ridge.py`, `reports/tables/risk_pairwise_dm.md`, `fig10_locality_comparison.png` |
| 6 | How the 5-factor data is used for next-month forecasting | Explicit alignment diagram and worked example: features at the end of month t (5 factors, optional realised-vol history), regime state from months t-11 to t only, target in month t+1. Same rows and folds for every target. | `docs/METHODOLOGY.md` §2, `lrd/core/data/loader.py` |
| 7 | Uncertainty estimation component | Predictive variance = epistemic (spread of the K local models) + aleatoric (local residual variance), exposed through `predict_components`. An ablation shows that epistemic-only intervals cover 5-14% at the 95% level, while the total covers 92-95%. Coverage is reported at 50/80/90/95%, with interval score and NLL. On synthetic data, coverage is compared with an oracle. | `lrd/improved/models/mcllr.py`, `docs/METHODOLOGY.md` §6, `reports/tables/uncertainty_ablation.md`, `synthetic_calibration.md` |
| 8 | Synthetic data, because the present data is not sufficient | Markov regime-switching simulator (calm / volatile / crisis) with daily returns inside months, producing the same 8 features and targets as the real data plus the **true** conditional mean and volatility (oracle). Four scenarios each switch on one mechanism. Five seeds, and 120/240/480-month windows for the sample-size question. Reported separately from real results. | `lrd/synthetic/`, `experiments/synthetic/config_synthetic.yaml`, `docs/SYNTHETIC_EXPERIMENTS.md`, `reports/tables/synthetic_*.md`, `fig11`, `fig12` |

## Points to raise in the next meeting

1. **Results changed the story.** Locality clearly helps risk forecasts that use only the five
   factors. But deterministic kernel weighting beats MCLLR's stochastic sampling, and once
   volatility history is included, nothing significantly beats HAR. The dissertation reports
   this honestly. Its contribution is the controlled evidence, not a winning model.
2. **The proposed title.** Agree on the title in `RESEARCH_DESIGN.md` or one of the alternatives.
3. **Daily data.** The daily file comes from the same Kenneth French library as the monthly one.
   Confirm that using it is acceptable under "F-F 5 dataset".
