"""Realised-volatility target construction (lrd.core.data.risk_targets) and the new loader options."""

import numpy as np
import pandas as pd
import pytest

from lrd.core.data.loader import FEATURE_SETS, load_fama_french
from lrd.core.data.risk_targets import (
    build_risk_target,
    default_daily_path,
    load_daily_market,
    monthly_realized,
    rv_features,
)

DATA_PATH = "data/raw/F-F_Research_Data_5_Factors_2x3.csv"


def test_monthly_realized_sums_squared_daily_returns():
    days = pd.bdate_range("2020-01-01", "2020-02-29")
    r = pd.Series(np.linspace(-0.02, 0.02, len(days)), index=days)
    out = monthly_realized(r)
    jan = r[r.index.month == 1]
    assert out.loc["2020-01-01", "n_days"] == len(jan)
    assert out.loc["2020-01-01", "rv"] == pytest.approx(np.sum(jan.to_numpy() ** 2))
    assert out.loc["2020-01-01", "rvol"] == pytest.approx(np.sqrt(np.sum(jan.to_numpy() ** 2)))


def test_short_month_is_incomplete():
    days = pd.bdate_range("2020-01-01", "2020-01-10")  # 8 trading days
    out = monthly_realized(pd.Series(0.01, index=days))
    assert np.isnan(out["rvol"].iloc[0])


def test_rv_features_use_only_past_months():
    rvol = pd.Series([1.0, 2.0, 3.0, 4.0])
    f = rv_features(rvol)
    assert f["RVOL_t"].tolist() == [1, 2, 3, 4]
    assert f["RVOL_3m"].iloc[3] == pytest.approx(3.0)       # mean of months 1..3 (0-based)
    assert f["RVOL_12m"].iloc[1] == pytest.approx(1.5)      # only the months seen so far


def test_build_risk_target_variants():
    r, v = np.array([-0.03, 0.02]), np.array([0.04, 0.01])
    np.testing.assert_allclose(build_risk_target(r, None, "abs_return"), [0.03, 0.02])
    np.testing.assert_allclose(build_risk_target(r, None, "sq_return"), [0.0009, 0.0004])
    np.testing.assert_allclose(build_risk_target(r, v, "realized_vol"), v)
    np.testing.assert_allclose(build_risk_target(r, v, "log_realized_vol"), np.log(v))
    with pytest.raises(ValueError, match="daily data"):
        build_risk_target(r, None, "realized_vol")
    with pytest.raises(ValueError, match="Unknown risk target"):
        build_risk_target(r, v, "range")


def test_missing_daily_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kenneth French"):
        load_daily_market(tmp_path / "nope.csv")


def test_realized_vol_target_is_next_month():
    X, y, dates = load_fama_french(DATA_PATH, target="realized_vol", features="factors_rv")
    daily = load_daily_market(default_daily_path(DATA_PATH))
    rvol = monthly_realized(daily)["rvol"]
    # target of month t = realised vol of month t+1; feature column 5 = realised vol of month t
    for i in [0, 100, len(y) - 1]:
        nxt = dates[i] + pd.offsets.MonthBegin(1)
        assert y[i] == pytest.approx(rvol.loc[nxt])
        assert X[i, 5] == pytest.approx(rvol.loc[dates[i]])


def test_all_targets_share_rows_and_factor_columns():
    X0, _, d0 = load_fama_french(DATA_PATH)
    for target in ["sq_return", "realized_vol", "log_realized_vol"]:
        X, y, d = load_fama_french(DATA_PATH, target=target, features="factors_rv")
        assert (d == d0).all() and X.shape == (len(X0), 8)
        np.testing.assert_allclose(X[:, :5], X0)
        assert np.isfinite(y).all()
    assert set(FEATURE_SETS) == {"factors", "factors_rv"}


def test_unknown_feature_set():
    with pytest.raises(ValueError, match="feature set"):
        load_fama_french(DATA_PATH, features="everything")
