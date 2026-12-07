"""
Risk-target construction from the Fama-French five-factor data.

Risk forecasting needs a measure of how much the market *moves* in a month,
not which way. A single monthly return is a very noisy measure of that, so the
primary target is built from the **daily** version of the same Fama-French
file (``F-F_Research_Data_5_Factors_2x3_daily.csv``, Kenneth French Data
Library), aggregated to months:

    RV_m   = sum over trading days d in month m of (Mkt-RF_d)^2     realised variance
    RVOL_m = sqrt(RV_m)                                              realised volatility

Both are measured in monthly (not annualised) decimal units, so RVOL_m is
directly comparable with |Mkt-RF_m|. ``log(RVOL_m)`` is also offered because
its distribution is close to Gaussian, which suits linear models and Gaussian
prediction intervals.

Forecasting set-up (one step ahead, no look-ahead):

    features at month t   five monthly factor returns (+ optionally RVOL_t and its
                          3- and 12-month averages, which use months <= t only)
    target at month t+1   RVOL_{t+1}  (or a monthly proxy: |r_{t+1}|, r_{t+1}^2)

All four targets are listed in ``RISK_TARGETS``; see docs/TARGET_CONSTRUCTION.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MIN_TRADING_DAYS = 15  # a month with fewer daily observations is treated as incomplete

# target key -> (description, built from)
RISK_TARGETS = {
    "abs_return": "|Mkt-RF_{t+1}|: absolute next-month excess return (monthly proxy)",
    "sq_return": "(Mkt-RF_{t+1})^2: squared next-month excess return (monthly variance proxy)",
    "realized_vol": "sqrt(sum_d r_d^2) over the trading days of month t+1 (daily data)",
    "log_realized_vol": "log of next-month realised volatility (daily data)",
}

# Columns added by the "factors_rv" feature set, in this order, after the five factors.
RV_FEATURE_COLUMNS = ["RVOL_t", "RVOL_3m", "RVOL_12m"]


def default_daily_path(monthly_path: str | Path) -> Path:
    """The daily file expected next to the monthly one (``<stem>_daily.csv``)."""
    monthly_path = Path(monthly_path)
    return monthly_path.with_name(f"{monthly_path.stem}_daily{monthly_path.suffix}")


def load_daily_market(csv_path: str | Path) -> pd.Series:
    """Daily Mkt-RF (decimal) indexed by date, from the French daily CSV.

    Rejects duplicated or out-of-order days, which would corrupt the monthly sums.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Daily Fama-French file not found: {csv_path}. Download "
            "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip from the Kenneth French Data Library "
            "and unzip it into data/raw/ (see docs/DATA.md)."
        )
    # Skip the note lines: the header is the first line that starts with a comma.
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    header = next(i for i, line in enumerate(lines) if line.lstrip().startswith(",Mkt-RF"))
    df = pd.read_csv(csv_path, skiprows=header, skipinitialspace=True)
    df = df.rename(columns={df.columns[0]: "Date"})
    df = df[df["Date"].astype(str).str.match(r"^\d{8}$")]
    dates = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"{csv_path} has duplicated or out-of-order days.")
    market = pd.to_numeric(df["Mkt-RF"], errors="coerce").to_numpy() / 100.0
    series = pd.Series(market, index=pd.DatetimeIndex(dates), name="Mkt-RF")
    if series.isna().any():
        raise ValueError(f"{csv_path} has {int(series.isna().sum())} non-numeric daily Mkt-RF values.")
    return series


def monthly_realized(daily_market: pd.Series) -> pd.DataFrame:
    """Per-month realised measures from daily excess returns.

    Index: first day of each month. Columns: ``rv`` (realised variance),
    ``rvol`` (realised volatility), ``n_days`` (trading days). Months with
    fewer than ``MIN_TRADING_DAYS`` days get NaN measures.
    """
    month = daily_market.index.to_period("M").to_timestamp()
    grouped = daily_market.groupby(month)
    out = pd.DataFrame({"rv": grouped.apply(lambda r: float(np.sum(r.to_numpy() ** 2))),
                        "n_days": grouped.size()})
    out.loc[out["n_days"] < MIN_TRADING_DAYS, "rv"] = np.nan
    out["rvol"] = np.sqrt(out["rv"])
    return out


def rv_features(rvol: pd.Series) -> pd.DataFrame:
    """HAR-style volatility features known at the end of month t.

    RVOL_t, and the means of RVOL over months t-2..t and t-11..t. The first
    rows use the months available so far (never future months).
    """
    return pd.DataFrame({
        "RVOL_t": rvol,
        "RVOL_3m": rvol.rolling(3, min_periods=1).mean(),
        "RVOL_12m": rvol.rolling(12, min_periods=1).mean(),
    }, index=rvol.index)


def build_risk_target(next_market: np.ndarray, next_rvol: np.ndarray | None, target: str) -> np.ndarray:
    """The month-(t+1) risk target from the next-month monthly return or realised volatility."""
    if target == "abs_return":
        return np.abs(next_market)
    if target == "sq_return":
        return np.asarray(next_market) ** 2
    if target in ("realized_vol", "log_realized_vol"):
        if next_rvol is None:
            raise ValueError(f"Target '{target}' needs daily data.")
        return next_rvol if target == "realized_vol" else np.log(next_rvol)
    raise ValueError(f"Unknown risk target '{target}'. Expected one of: {sorted(RISK_TARGETS)}")
