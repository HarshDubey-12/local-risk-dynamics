"""
Fama-French five-factor data loader.

Reads the monthly table of the Kenneth French Data Library file
"F-F_Research_Data_5_Factors_2x3.csv" and builds a forecasting dataset:
features are the five factor returns at month t, the target is a quantity
of the market excess return at month t+1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from lrd.core.data.risk_targets import (
    RISK_TARGETS,
    RV_FEATURE_COLUMNS,
    build_risk_target,
    default_daily_path,
    load_daily_market,
    monthly_realized,
    rv_features,
)

FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
ALL_RETURN_COLUMNS = FACTOR_COLUMNS + ["RF"]

# Forecast targets, all describing the market excess return at t+1.
# "return" is the return-forecasting target; the others are risk targets
# (see lrd.core.data.risk_targets and docs/TARGET_CONSTRUCTION.md).
TARGETS = {"return": "next-month market excess return", **RISK_TARGETS}
DAILY_TARGETS = {"realized_vol", "log_realized_vol"}

# Feature sets: what the model sees at month t.
FEATURE_SETS = {
    "factors": "the five factor returns at month t",
    "factors_rv": "the five factors plus realised volatility of month t and its 3/12-month means",
}


def load_fama_french(
    csv_path: str | Path,
    target: str = "return",
    features: str = "factors",
    daily_path: str | Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Load and preprocess the Fama-French five-factor dataset.

    Parameters
    ----------
    csv_path : str or Path
        Path to the raw Fama-French CSV file.
    target : str, default="return"
        ``"return"``: next-month market excess return (return forecasting).
        Risk forecasting: ``"realized_vol"`` (from daily data, the primary
        risk target), ``"log_realized_vol"``, or the monthly proxies
        ``"abs_return"`` and ``"sq_return"``. See ``TARGETS``.
    features : {"factors", "factors_rv"}, default="factors"
        ``"factors_rv"`` appends RVOL_t, RVOL_3m and RVOL_12m (daily data,
        months <= t only) after the five factors, which stay in columns 0-4.
    daily_path : str or Path, optional
        Daily Fama-French file; defaults to ``<monthly stem>_daily.csv`` next
        to ``csv_path``. Only read when the target or features need it.

    Returns
    -------
    X : np.ndarray of shape (n_samples, 5)
        Factor returns at month t (decimals).
    y : np.ndarray of shape (n_samples,)
        Target at month t+1.
    dates : pd.DatetimeIndex
        Month t of each row.

    Notes
    -----
    - Returns are converted from percentages to decimals.
    - The target is shifted by one month, so every row is a true forecast.
    - The final month is dropped because it has no next-month target.
    - Files with duplicated or out-of-order months are rejected.
    """
    if target not in TARGETS:
        raise ValueError(f"Unknown target '{target}'. Expected one of: {sorted(TARGETS)}")
    if features not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{features}'. Expected one of: {sorted(FEATURE_SETS)}")

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Fama-French file not found: {csv_path}")

    # The header is on line 4 (after three note lines and a blank line);
    # skipinitialspace trims the padding in numeric columns.
    df = pd.read_csv(csv_path, skiprows=4, skipinitialspace=True)
    if "Date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Date"})

    # Keep only the monthly table (YYYYMM); this drops the annual section and notes.
    df = df[df["Date"].astype(str).str.match(r"^\d{6}$")]
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m")

    # A duplicated or out-of-order month would silently corrupt the t -> t+1
    # target alignment, so refuse to load such a file.
    if df["Date"].duplicated().any() or not df["Date"].is_monotonic_increasing:
        raise ValueError(
            f"{csv_path} has duplicated or out-of-order months; "
            "run lrd.core.data.validation.validate_fama_french for details."
        )

    # Percentage returns -> decimals
    df[ALL_RETURN_COLUMNS] = df[ALL_RETURN_COLUMNS].apply(pd.to_numeric, errors="coerce") / 100.0

    X = df[FACTOR_COLUMNS].to_numpy(dtype=float)
    next_month = df["Mkt-RF"].shift(-1).to_numpy(dtype=float)

    rvol = None
    if target in DAILY_TARGETS or features == "factors_rv":
        daily = load_daily_market(daily_path or default_daily_path(csv_path))
        # Realised volatility of each monthly row's month (NaN where daily data is missing).
        rvol = monthly_realized(daily)["rvol"].reindex(pd.DatetimeIndex(df["Date"]))
        rvol.index = df.index

    if target == "return":
        y = next_month
    else:
        next_rvol = None if rvol is None else rvol.shift(-1).to_numpy(dtype=float)
        y = build_risk_target(next_month, next_rvol, target)

    if features == "factors_rv":
        extra = rv_features(rvol)[RV_FEATURE_COLUMNS].to_numpy(dtype=float)
        X = np.column_stack([X, extra])

    valid = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    return X[valid], y[valid], pd.DatetimeIndex(df.loc[valid, "Date"])
