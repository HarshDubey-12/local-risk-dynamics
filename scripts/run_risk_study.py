"""
Risk-forecasting study: next-month realised volatility from Fama-French data.

Writes to reports/:
    tables/risk_realized_vol.{md,csv}     primary experiment (experiments/improved/config_realized_vol.yaml)
    tables/risk_pairwise_dm.{md,csv}      matched-pair Diebold-Mariano tests (locality questions)
    tables/risk_target_comparison.{md,csv}  the same models on four risk targets
    tables/uncertainty_ablation.{md,csv}  epistemic vs aleatoric vs total predictive uncertainty
    tables/daily_monthly_check.md         daily file vs monthly file consistency
    figures/fig8_risk_target_construction.png
    figures/fig9_realized_vol_forecasts.png
    figures/fig10_locality_comparison.png
    risk_study/                           raw predictions, tuning choices, summaries

Run (about 30-40 minutes):
    python scripts/run_risk_study.py
    python scripts/run_risk_study.py --skip-targets   # primary experiment + ablation only
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lrd.core.data.loader import load_fama_french  # noqa: E402
from lrd.core.data.risk_targets import default_daily_path, load_daily_market, monthly_realized  # noqa: E402
from lrd.core.evaluation.rolling import walk_forward_splits  # noqa: E402
from lrd.core.evaluation.significance import diebold_mariano  # noqa: E402
from lrd.improved.config import ImprovedExperimentConfig  # noqa: E402
from lrd.improved.pipeline import ImprovedPipeline  # noqa: E402
from lrd.improved.preprocessing import PreparedModel  # noqa: E402

CONFIG = "experiments/improved/config_realized_vol.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"
TABLES, FIGURES, RAW = REPORT_DIR / "tables", REPORT_DIR / "figures", REPORT_DIR / "risk_study"
LEVELS = (0.5, 0.8, 0.9, 0.95)

LABELS = {
    "historical_mean": "Historical mean",
    "har": "HAR (realised-vol history)",
    "ridge_factors": "Ridge, 5 factors (global)",
    "local_ridge_factors": "Local ridge, factor space (deterministic)",
    "mcllr_factors": "MCLLR, factor space (stochastic)",
    "local_ridge_regime": "Local ridge, regime space (deterministic)",
    "mcllr_regime": "MCLLR, regime space (stochastic)",
    "ridge_factors_rv": "Ridge, 5 factors + RV (global)",
    "local_ridge_regime_rv": "Local ridge, regime space, + RV (deterministic)",
    "mcllr_regime_rv": "MCLLR, regime space, + RV (stochastic)",
}

# (model A, model B, question). DM statistic < 0 means A has the smaller squared error.
PAIRS = [
    ("local_ridge_factors", "ridge_factors", "Deterministic locality vs global (factors)"),
    ("mcllr_factors", "local_ridge_factors", "Stochastic vs deterministic locality (factor space)"),
    ("mcllr_regime", "local_ridge_regime", "Stochastic vs deterministic locality (regime space)"),
    ("mcllr_regime", "mcllr_factors", "Regime-state vs factor-space locality (MCLLR)"),
    ("local_ridge_regime", "local_ridge_factors", "Regime-state vs factor-space locality (local ridge)"),
    ("mcllr_regime", "ridge_factors", "Proposed (factors only) vs global ridge"),
    ("ridge_factors_rv", "har", "Do the five factors add to HAR?"),
    ("mcllr_regime_rv", "ridge_factors_rv", "Stochastic regime locality vs global (+ RV)"),
    ("mcllr_regime_rv", "local_ridge_regime_rv", "Stochastic vs deterministic locality (+ RV)"),
    ("mcllr_regime_rv", "har", "Proposed full model vs HAR"),
]

TARGET_MODELS = ["historical_mean", "har", "ridge_factors", "mcllr_regime", "ridge_factors_rv", "mcllr_regime_rv"]
TARGET_LABELS = {
    "abs_return": "|r(t+1)| (monthly proxy)",
    "sq_return": "r(t+1)² (monthly proxy)",
    "realized_vol": "RVOL(t+1) (daily, primary)",
    "log_realized_vol": "log RVOL(t+1) (daily)",
}


def markdown_table(frame: pd.DataFrame, formats: dict) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float) and np.isnan(v):
                cells.append("–")
            else:
                cells.append(formats[c].format(v) if c in formats else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(name: str, frame: pd.DataFrame, formats: dict) -> None:
    frame.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(markdown_table(frame, formats) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Interval metrics at several levels
# ---------------------------------------------------------------------------

def interval_metrics(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> dict:
    std = np.maximum(std, 1e-12)
    out = {}
    for level in LEVELS:
        z = NormalDist().inv_cdf(0.5 + level / 2)
        out[f"cov_{int(level * 100)}"] = float(np.mean(np.abs(y - mean) <= z * std))
    z95 = NormalDist().inv_cdf(0.975)
    lo, hi = mean - z95 * std, mean + z95 * std
    alpha = 0.05
    score = (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    out["width_95"] = float(np.mean(hi - lo))
    out["interval_score_95"] = float(np.mean(score))
    out["nll"] = float(np.mean(0.5 * np.log(2 * np.pi * std**2) + (y - mean) ** 2 / (2 * std**2)))
    out["lower_below_0_%"] = float(100 * np.mean(lo < 0))
    return out


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def primary(cfg: ImprovedExperimentConfig, log):
    results = ImprovedPipeline(cfg).run(log=lambda m: log("  " + m.strip()))
    RAW.mkdir(parents=True, exist_ok=True)
    results.save(RAW / "realized_vol")
    s = results.summary.copy()
    table = pd.DataFrame({
        "Model": s["model"].map(LABELS),
        "RMSE": s["rmse"], "MAE": s["mae"], "OOS R² (%)": s["oos_r2_%"],
        "DM p": s["dm_p_vs_historical_mean"], "CW p": s["cw_p_vs_historical_mean"],
        "95% cov.": s["coverage_95"], "Int. score": s["interval_score_95"],
    })
    save_table("risk_realized_vol", table, {"RMSE": "{:.4f}", "MAE": "{:.4f}", "OOS R² (%)": "{:+.2f}",
                                            "DM p": "{:.3f}", "CW p": "{:.3f}", "95% cov.": "{:.1%}",
                                            "Int. score": "{:.4f}"})
    return results


def pairwise(results) -> pd.DataFrame:
    p = results.predictions
    y = p["y_true"].to_numpy()
    rows = []
    for a, b, question in PAIRS:
        ea, eb = y - p[f"{a}_pred"].to_numpy(), y - p[f"{b}_pred"].to_numpy()
        t, pval = diebold_mariano(ea, eb)
        rows.append({"Question": question, "A": LABELS[a], "B": LABELS[b],
                     "MSE A / MSE B": float(np.mean(ea**2) / np.mean(eb**2)), "DM t": t, "DM p": pval,
                     "Better": LABELS[a] if np.mean(ea**2) < np.mean(eb**2) else LABELS[b]})
    frame = pd.DataFrame(rows)
    save_table("risk_pairwise_dm", frame, {"MSE A / MSE B": "{:.3f}", "DM t": "{:+.2f}", "DM p": "{:.3f}"})
    return frame


def target_comparison(cfg: ImprovedExperimentConfig, primary_results, log) -> pd.DataFrame:
    """The same models forecasting each risk target; all forecasts are also scored against RVOL(t+1)."""
    _, rvol_next, dates = load_fama_french(cfg.dataset_path, target="realized_vol")
    rvol_by_date = pd.Series(rvol_next, index=dates)
    rows = []
    for target in TARGET_LABELS:
        if target == "realized_vol":
            res = primary_results
        else:
            log(f"  target {target}")
            sub = replace(cfg, target=target, models=[m for m in cfg.models if m.name in TARGET_MODELS])
            res = ImprovedPipeline(sub).run(log=lambda m: log("    " + m.strip()))
            res.save(RAW / target)
        p = res.predictions
        truth_rv = rvol_by_date.reindex(p["date"]).to_numpy()
        summary = res.summary.set_index("model")
        for name in TARGET_MODELS:
            pred = p[f"{name}_pred"].to_numpy()
            as_vol = {"abs_return": pred, "sq_return": np.sqrt(np.clip(pred, 0, None)),
                      "realized_vol": pred, "log_realized_vol": np.exp(pred)}[target]
            corr = np.corrcoef(as_vol, truth_rv)[0, 1] if np.std(as_vol) > 0 else np.nan
            rows.append({"Target": TARGET_LABELS[target], "Model": LABELS[name],
                         "OOS R² on own target (%)": summary.loc[name, "oos_r2_%"],
                         "DM p": summary.loc[name, "dm_p_vs_historical_mean"],
                         "Corr. with realised vol": corr})
    frame = pd.DataFrame(rows)
    save_table("risk_target_comparison", frame, {"OOS R² on own target (%)": "{:+.2f}", "DM p": "{:.3f}",
                                                 "Corr. with realised vol": "{:.3f}"})
    return frame


def uncertainty_ablation(cfg: ImprovedExperimentConfig, results, log) -> pd.DataFrame:
    """Refit the stochastic models with the hyperparameters chosen in each fold and split the
    predictive variance into its epistemic and aleatoric parts (identical forecasts to the main run)."""
    X, y, _ = load_fama_french(cfg.dataset_path, target=cfg.target, features=cfg.features)
    folds = walk_forward_splits(len(y), cfg.train_window, cfg.test_window)
    tuning = results.tuning
    rows = []
    for name in ["mcllr_factors", "mcllr_regime", "mcllr_regime_rv"]:
        log(f"  decomposing {name}")
        model_cfg = next(m for m in cfg.models if m.name == name)
        chosen = tuning[tuning["model"] == name].set_index("fold_id")
        means, epi, ale, ys = [], [], [], []
        for fold_id, (tr_s, tr_e, te_s, te_e) in enumerate(folds):
            best = {k: chosen.loc[fold_id, k] for k in model_cfg.grid}
            params = {**model_cfg.params, **{k: float(v) for k, v in best.items()}}
            fixed = replace(model_cfg, params=params, grid={})
            model = cfg.build_model(fixed)
            assert isinstance(model, PreparedModel)
            model.fit(X[tr_s:tr_e], y[tr_s:tr_e])
            m, e, a = model.model.predict_components(model._transform(X[te_s:te_e]))
            means.append(m), epi.append(e), ale.append(a), ys.append(y[te_s:te_e])
        m, e, a, yt = map(np.concatenate, (means, epi, ale, ys))
        reported = results.predictions[f"{name}_pred"].to_numpy()
        if not np.allclose(m, reported):
            log(f"  WARNING: {name} refit differs from the main run (max diff {np.max(np.abs(m - reported)):.2e})")
        for variant, var in [("Epistemic only (spread of K local models)", e),
                             ("Aleatoric only (local residual variance)", a),
                             ("Total = epistemic + aleatoric (used)", e + a)]:
            rows.append({"Model": LABELS[name], "Uncertainty": variant,
                         "Epistemic share (%)": float(100 * np.mean(e / (e + a))),
                         **interval_metrics(yt, m, np.sqrt(var))})
    frame = pd.DataFrame(rows)
    frame = frame.rename(columns={"cov_50": "50% cov.", "cov_80": "80% cov.", "cov_90": "90% cov.",
                                  "cov_95": "95% cov.", "width_95": "95% width", "interval_score_95": "Int. score",
                                  "nll": "NLL", "lower_below_0_%": "Lower bound < 0 (%)"})
    pct = "{:.1%}"
    save_table("uncertainty_ablation", frame, {"Epistemic share (%)": "{:.1f}", "50% cov.": pct, "80% cov.": pct,
                                               "90% cov.": pct, "95% cov.": pct, "95% width": "{:.4f}",
                                               "Int. score": "{:.4f}", "NLL": "{:.3f}",
                                               "Lower bound < 0 (%)": "{:.1f}"})
    return frame


def daily_monthly_check(cfg: ImprovedExperimentConfig) -> str:
    """Compound daily Mkt-RF to months and compare with the monthly file."""
    daily = load_daily_market(default_daily_path(cfg.dataset_path))
    compounded = (1 + daily).groupby(daily.index.to_period("M").to_timestamp()).prod() - 1
    X, _, dates = load_fama_french(cfg.dataset_path)
    monthly = pd.Series(X[:, 0], index=dates)
    both = pd.concat([monthly, compounded], axis=1, keys=["monthly", "daily"]).dropna()
    diff = (both["monthly"] - both["daily"]).abs()
    realized = monthly_realized(daily)
    text = "\n".join([
        "| Check | Value |", "|---|---|",
        f"| Overlapping months | {len(both)} ({both.index[0]:%Y-%m} to {both.index[-1]:%Y-%m}) |",
        f"| Corr(monthly Mkt-RF, compounded daily Mkt-RF) | {both.corr().iloc[0, 1]:.4f} |",
        f"| Mean absolute difference | {100 * diff.mean():.3f} percentage points |",
        f"| Months with fewer than 15 trading days | {int((realized['n_days'] < 15).sum())} |",
        f"| Trading days per month (min / median / max) | {realized['n_days'].min()} / "
        f"{int(realized['n_days'].median())} / {realized['n_days'].max()} |",
    ])
    (TABLES / "daily_monthly_check.md").write_text(
        "Daily vs monthly Fama-French market factor (the two files are separate CRSP vintages; "
        "small differences come from compounding and vintage revisions).\n\n" + text + "\n", encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)


def fig_target_construction(cfg) -> None:
    _, abs_r, dates = load_fama_french(cfg.dataset_path, target="abs_return")
    _, rv, _ = load_fama_french(cfg.dataset_path, target="realized_vol")
    target_month = dates + pd.offsets.MonthBegin(1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    a.plot(target_month, abs_r, color="#bab0ac", lw=0.8, label="|Mkt-RF| of the month (monthly proxy)")
    a.plot(target_month, rv, color="#e45756", lw=1.2, label="Realised volatility (from daily returns)")
    a.set_ylabel("monthly, decimal")
    a.set_title("Risk target for month t+1: noisy proxy vs realised volatility")
    a.legend(loc="upper left", fontsize=8)
    b.scatter(rv, abs_r, s=6, alpha=0.5, color="#4c78a8")
    lim = max(rv.max(), abs_r.max())
    b.plot([0, lim], [0, lim], color="grey", lw=0.8, ls="--")
    b.set_xlabel("realised volatility")
    b.set_ylabel("|monthly return|")
    b.set_title(f"corr = {np.corrcoef(rv, abs_r)[0, 1]:.2f}")
    save(fig, "fig8_risk_target_construction.png")


def fig_forecasts(results) -> None:
    p = results.predictions
    target_month = pd.DatetimeIndex(p["date"]) + pd.offsets.MonthBegin(1)
    z80 = NormalDist().inv_cdf(0.9)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(target_month, p["y_true"], color="black", lw=0.8, label="realised volatility")
    ax.plot(target_month, p["har_pred"], color="#f58518", lw=1, label=LABELS["har"])
    m, s = p["mcllr_regime_rv_pred"], p["mcllr_regime_rv_std"]
    ax.plot(target_month, m, color="#4c78a8", lw=1.2, label=LABELS["mcllr_regime_rv"])
    ax.fill_between(target_month, np.clip(m - z80 * s, 0, None), m + z80 * s, color="#4c78a8", alpha=0.2,
                    label="80% prediction interval")
    ax.set_ylabel("monthly volatility")
    ax.set_title("Out-of-sample forecasts of next-month realised volatility (walk-forward, 1983-2025)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig9_realized_vol_forecasts.png")


def fig_locality(results) -> None:
    s = results.summary.set_index("model")
    order = list(LABELS)
    colors = ["#bab0ac", "#f58518", "#9d755d", "#72b7b2", "#4c78a8", "#72b7b2", "#4c78a8", "#9d755d", "#72b7b2",
              "#4c78a8"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    vals = [s.loc[k, "oos_r2_%"] for k in order]
    ax.barh(range(len(order)), vals, color=colors)
    ax.set_yticks(range(len(order)), [LABELS[k] for k in order], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(min(0, min(vals)), max(vals) * 1.12)
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, f"{v:+.1f}%", va="center", fontsize=8)
    ax.set_xlabel("OOS R² vs historical mean (%)")
    ax.set_title("Realised-volatility forecasts\nglobal (brown) · deterministic local (teal) · stochastic local (blue)", fontsize=10)
    save(fig, "fig10_locality_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-targets", action="store_true", help="skip the four-target comparison")
    args = parser.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    start = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)

    cfg = ImprovedExperimentConfig.from_yaml(CONFIG)
    log("daily vs monthly data check")
    log("\n" + daily_monthly_check(cfg))
    fig_target_construction(cfg)
    log("primary experiment: realised volatility")
    results = primary(cfg, log)
    log("\n" + results.summary[["model", "oos_r2_%", "dm_p_vs_historical_mean", "coverage_95"]].to_string())
    log("\n" + pairwise(results).to_string())
    fig_forecasts(results)
    fig_locality(results)
    log("uncertainty ablation")
    log("\n" + uncertainty_ablation(cfg, results, log).to_string())
    if not args.skip_targets:
        log("target comparison")
        log("\n" + target_comparison(cfg, results, log).to_string())
    log("done")


if __name__ == "__main__":
    main()
