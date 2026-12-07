"""
Synthetic experiments: the same models and protocol as the real data, on
regime-switching data whose true conditional mean and volatility are known.

Writes to reports/:
    tables/synthetic_results.{md,csv}       4 scenarios x 2 targets, mean (sd) over seeds, with the oracle
    tables/synthetic_by_regime.{md,csv}     MSE ratio to the benchmark inside each true regime ("full" scenario)
    tables/synthetic_windows.{md,csv}       training-window (sample-size) sensitivity ("full" scenario)
    tables/synthetic_calibration.{md,csv}   interval coverage at 50/80/90/95% (oracle = ideal)
    figures/fig11_synthetic_example.png     one simulated path with regimes and forecasts
    figures/fig12_synthetic_r2.png          OOS R² by scenario and target vs the oracle
    synthetic/raw_runs.csv                  every run (scenario, target, seed, model)

Run (about 20-30 minutes; --quick: 2 seeds, no window study):
    python scripts/run_synthetic_experiments.py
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

from lrd.core.evaluation.significance import oos_r2  # noqa: E402
from lrd.improved.config import ImprovedExperimentConfig  # noqa: E402
from lrd.improved.pipeline import ImprovedPipeline  # noqa: E402
from lrd.synthetic import SCENARIOS, simulate  # noqa: E402

CONFIG = "experiments/synthetic/config_synthetic.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"
TABLES, FIGURES, RAW = REPORT_DIR / "tables", REPORT_DIR / "figures", REPORT_DIR / "synthetic"
N_MONTHS = 750          # same as the real sample (748 forecast months)
SEEDS = [0, 1, 2, 3, 4]
TARGETS = ["return", "realized_vol"]
WINDOWS = [120, 240, 480]
LEVELS = (0.5, 0.8, 0.9, 0.95)

LABELS = {
    "oracle": "Oracle (true conditional mean)",
    "historical_mean": "Historical mean",
    "har": "HAR (realised-vol history)",
    "ridge_factors": "Ridge, 5 factors (global)",
    "local_ridge_factors": "Local ridge, factor space (det.)",
    "mcllr_factors": "MCLLR, factor space (stoch.)",
    "local_ridge_regime": "Local ridge, regime space (det.)",
    "mcllr_regime": "MCLLR, regime space (stoch.)",
    "mcllr_regime_rv": "MCLLR, regime space, + RV (stoch.)",
}


def markdown_table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def save_table(name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(markdown_table(frame) + "\n", encoding="utf-8")


def coverage(y, mean, std, level) -> float:
    z = NormalDist().inv_cdf(0.5 + level / 2)
    return float(np.mean(np.abs(y - mean) <= z * np.maximum(std, 1e-12)))


def scaled(cfg: ImprovedExperimentConfig, window: int) -> ImprovedExperimentConfig:
    """Config for another training window: inner window and neighbourhood size scale with it."""
    ratio = window / cfg.train_window
    inner = round(cfg.inner_train_window * ratio)
    models = []
    for m in cfg.models:
        params = dict(m.params)
        if "subsample_size" in params:
            params["subsample_size"] = min(round(params["subsample_size"] * ratio), inner)
        models.append(replace(m, params=params))
    return replace(cfg, models=models, train_window=window, inner_train_window=inner)


def run_one(cfg, data, target: str, extra: dict, log) -> tuple[list[dict], pd.DataFrame]:
    """All models + the oracle on one simulated sample; returns per-model rows and predictions."""
    y = data.target(target)
    res = ImprovedPipeline(replace(cfg, target=target)).evaluate(data.X, y, data.dates, log=lambda m: None)
    p = res.predictions.copy()
    idx = data.dates.get_indexer(pd.DatetimeIndex(p["date"]))
    om, os_ = data.oracle(target)
    p["oracle_pred"], p["oracle_std"], p["regime"] = om[idx], os_[idx], data.regimes[idx]
    yt = p["y_true"].to_numpy()
    bench_err = yt - p["historical_mean_pred"].to_numpy()
    rows = []
    for name in ["oracle"] + [m.name for m in cfg.models]:
        pred, std = p[f"{name}_pred"].to_numpy(), p[f"{name}_std"].to_numpy()
        row = {**extra, "target": target, "model": name, "oos_r2_%": 100 * oos_r2(yt - pred, bench_err)}
        row.update({f"cov_{int(l * 100)}": coverage(yt, pred, std, l) for l in LEVELS})
        for r in np.unique(p["regime"]):
            mask = p["regime"].to_numpy() == r
            row[f"mse_ratio_regime_{r}"] = float(np.mean((yt - pred)[mask] ** 2) / np.mean(bench_err[mask] ** 2))
        rows.append(row)
    return rows, p


def fmt_mean_sd(frame: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    g = frame.groupby(by, sort=False)[value]
    return pd.DataFrame({"mean": g.mean(), "sd": g.std()}).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="2 seeds, no window study")
    args = parser.parse_args()
    seeds = SEEDS[:2] if args.quick else SEEDS
    for d in (TABLES, FIGURES, RAW):
        d.mkdir(parents=True, exist_ok=True)
    start = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)

    cfg = ImprovedExperimentConfig.from_yaml(CONFIG)
    order = ["oracle"] + [m.name for m in cfg.models]

    # 1. Main grid: scenario x target x seed --------------------------------------
    rows, example = [], None
    for scenario_name, scenario in SCENARIOS.items():
        for seed in seeds:
            data = simulate(scenario, N_MONTHS, seed=seed)
            for target in TARGETS:
                r, p = run_one(cfg, data, target, {"scenario": scenario_name, "seed": seed, "window": 240}, log)
                rows += r
                if scenario_name == "full" and seed == seeds[0] and target == "realized_vol":
                    example = p
                log(f"{scenario_name:15s} seed {seed} {target:12s} "
                    + " ".join(f"{x['model'][:10]}={x['oos_r2_%']:+.1f}" for x in r))
    raw = pd.DataFrame(rows)

    # 2. Training-window sensitivity on the "full" scenario -------------------------
    if not args.quick:
        for window in WINDOWS:
            wcfg = scaled(cfg, window)
            for seed in seeds:
                data = simulate(SCENARIOS["full"], window + 504, seed=100 + seed)  # always 504 test months
                for target in TARGETS:
                    r, _ = run_one(wcfg, data, target, {"scenario": "full_windows", "seed": seed, "window": window},
                                   log)
                    rows += r
                    log(f"window {window} seed {seed} {target}")
        raw = pd.DataFrame(rows)
    raw.to_csv(RAW / "raw_runs.csv", index=False)

    main_runs = raw[raw["scenario"] != "full_windows"]

    # Table: OOS R² mean (sd) by scenario x target ----------------------------------
    stats = fmt_mean_sd(main_runs, "oos_r2_%", ["scenario", "target", "model"])
    stats["cell"] = stats.apply(lambda r: f"{r['mean']:+.1f} ({r['sd']:.1f})", axis=1)
    table = stats.pivot_table(index="model", columns=["scenario", "target"], values="cell", aggfunc="first")
    table = table.reindex(order)
    table.columns = [f"{s} / {t}" for s, t in table.columns]
    table.insert(0, "Model", [LABELS[k] for k in table.index])
    save_table("synthetic_results", table.reset_index(drop=True))

    # Table: by regime ("full" scenario) --------------------------------------------
    full = main_runs[main_runs["scenario"] == "full"]
    regime_names = [r.name for r in SCENARIOS["full"].regimes]
    reg_rows = []
    for (target, model), g in full.groupby(["target", "model"], sort=False):
        row = {"Target": target, "Model": LABELS[model]}
        for i, rn in enumerate(regime_names):
            row[f"MSE / benchmark, {rn}"] = f"{g[f'mse_ratio_regime_{i}'].mean():.3f}"
        reg_rows.append(row)
    save_table("synthetic_by_regime", pd.DataFrame(reg_rows))

    # Table: calibration ---------------------------------------------------------------
    cal = main_runs.groupby(["target", "model"], sort=False)[[f"cov_{int(l * 100)}" for l in LEVELS]].mean()
    cal = cal.reset_index()
    cal["model"] = cal["model"].map(LABELS)
    for c in cal.columns[2:]:
        cal[c] = cal[c].map(lambda v: f"{v:.1%}")
    cal.columns = ["Target", "Model", "50% cov.", "80% cov.", "90% cov.", "95% cov."]
    save_table("synthetic_calibration", cal)

    # Table: windows ------------------------------------------------------------------
    if not args.quick:
        win = raw[raw["scenario"] == "full_windows"]
        ws = fmt_mean_sd(win, "oos_r2_%", ["target", "model", "window"])
        ws["cell"] = ws.apply(lambda r: f"{r['mean']:+.1f} ({r['sd']:.1f})", axis=1)
        wt = ws.pivot_table(index=["target", "model"], columns="window", values="cell", aggfunc="first")
        wt.columns = [f"train = {w} months" for w in wt.columns]
        wt = wt.reset_index()
        wt["model"] = wt["model"].map(LABELS)
        save_table("synthetic_windows", wt.rename(columns={"target": "Target", "model": "Model"}))

    # Figures ---------------------------------------------------------------------------
    fig_example(example)
    fig_r2(stats, order)
    log("done")
    print(table.to_string())


def fig_example(p: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    dates = pd.DatetimeIndex(p["date"])
    colors = {0: "#ffffff", 1: "#fde0c5", 2: "#f4a582"}
    regime = p["regime"].to_numpy()
    for i in range(len(dates)):
        if regime[i] > 0:
            ax.axvspan(dates[i], dates[i] + pd.offsets.MonthBegin(1), color=colors[int(regime[i])], lw=0)
    ax.plot(dates, p["y_true"], color="black", lw=0.7, label="realised volatility (t+1)")
    ax.plot(dates, p["oracle_pred"], color="#54a24b", lw=1.5, label=LABELS["oracle"])
    ax.plot(dates, p["ridge_factors_pred"], color="#9d755d", lw=1, label=LABELS["ridge_factors"])
    ax.plot(dates, p["local_ridge_regime_pred"], color="#72b7b2", lw=1, label=LABELS["local_ridge_regime"])
    ax.plot(dates, p["mcllr_regime_pred"], color="#4c78a8", lw=1, label=LABELS["mcllr_regime"])
    ax.set_title("Synthetic 'full' scenario: volatile (light) and crisis (dark) regimes, and forecasts of next-month RV")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_synthetic_example.png", dpi=200)
    plt.close(fig)


def fig_r2(stats: pd.DataFrame, order: list[str]) -> None:
    scenarios = list(SCENARIOS)
    fig, axes = plt.subplots(2, len(scenarios), figsize=(15, 6.5), sharey="row")
    for row, target in enumerate(TARGETS):
        for col, sc in enumerate(scenarios):
            ax = axes[row, col]
            s = stats[(stats["scenario"] == sc) & (stats["target"] == target)].set_index("model").reindex(order)
            colors = ["#54a24b", "#bab0ac", "#f58518", "#9d755d", "#72b7b2", "#4c78a8", "#72b7b2", "#4c78a8",
                      "#4c78a8"]
            ax.bar(range(len(order)), s["mean"], yerr=s["sd"], color=colors, capsize=2)
            ax.axhline(0, color="black", lw=0.6)
            ax.set_xticks(range(len(order)), [LABELS[k].split(" (")[0] for k in order], rotation=75, fontsize=6)
            ax.set_title(f"{sc} / {target}", fontsize=9)
            if col == 0:
                ax.set_ylabel("OOS R² vs historical mean (%)")
    fig.suptitle("Synthetic experiments (mean ± sd over seeds). Green = oracle (best achievable)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_synthetic_r2.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
