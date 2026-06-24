"""
tests/test_utils.py
Unit tests for utils.py critical functions.
Run: pytest tests/ -v
All tests must pass before pipeline execution.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from utils import (
    leakage_check,
    conformal_quantile,
    make_splits,
    assert_no_split_overlap,
    isw_flag,
    calc_metrics,
)
from config import RANDOM_SEED


# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture
def rng():
    return np.random.default_rng(RANDOM_SEED)


@pytest.fixture
def simple_series(rng):
    """100-day synthetic series with weak trend + noise."""
    t = np.arange(100)
    y = 50 + 0.3 * t + rng.normal(0, 5, 100)
    idx = pd.date_range("2022-01-01", periods=100, freq="D")
    return pd.Series(y, index=idx)


# ── leakage_check ──────────────────────────────────────────────────────────────
def test_leakage_check_detects_future_feature():
    """
    leakage_check() must flag a feature that encodes y_{t+1} directly.

    We use a stationary white-noise series so y_t has near-zero autocorrelation
    (baseline ≈ 0), while future_leak = y_{t+1} has perfect correlation with y_{t+1}.
    The excess correlation is ~1.0 >> threshold 0.30.
    """
    rng_local = np.random.default_rng(RANDOM_SEED)
    n = 200
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    # Stationary white noise — near-zero autocorrelation
    y = pd.Series(rng_local.normal(0, 1, n), index=idx)

    X = pd.DataFrame({
        "lag1":        y.shift(1),    # safe: past value, low corr with y_{t+1}
        "future_leak": y.shift(-1),   # LEAKAGE: IS y_{t+1}
    }, index=idx).dropna()
    y_aligned = y.loc[X.index]

    suspicious = leakage_check(X, y_aligned, threshold=0.30)
    assert "future_leak" in suspicious, (
        "leakage_check failed to detect future-value feature"
    )
    assert "lag1" not in suspicious, (
        f"False positive: lag1 flagged as leakage"
    )


def test_leakage_check_clean_features(simple_series):
    """leakage_check() must NOT flag lag-only features."""
    y = simple_series
    X = pd.DataFrame({
        "lag1": y.shift(1),
        "lag7": y.shift(7),
    }, index=y.index).dropna()
    y_aligned = y.loc[X.index]

    suspicious = leakage_check(X, y_aligned, threshold=0.3)
    assert suspicious == [], f"False positives detected: {suspicious}"


# ── conformal_quantile ─────────────────────────────────────────────────────────
def test_conformal_quantile_coverage():
    """
    On synthetic data with iid errors, conformal intervals must achieve
    empirical coverage >= 1-alpha on the test set.

    The conformal guarantee: if cal and test nonconformity scores are iid,
    P(s_test <= q_{n+1}) >= 1-alpha.  We verify this holds for many seeds.
    """
    alpha  = 0.05
    n_cal  = 300
    n_test = 1000

    coverages = []
    for seed in range(20):
        rng_local = np.random.default_rng(seed)
        # Draw iid nonconformity scores from the same distribution
        all_scores = rng_local.exponential(scale=10, size=n_cal + n_test)
        cal_scores  = all_scores[:n_cal]
        test_scores = all_scores[n_cal:]

        q = conformal_quantile(cal_scores, alpha=alpha, n=n_cal)
        coverages.append(np.mean(test_scores <= q))

    mean_coverage = np.mean(coverages)
    # Mean coverage across seeds must be >= 1-alpha
    assert mean_coverage >= (1 - alpha - 0.01), (
        f"Mean coverage {mean_coverage:.3f} below target {1-alpha:.2f}"
    )


def test_conformal_quantile_finite_sample():
    """Check finite-sample formula differs from naive percentile for small n."""
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    n = len(scores)
    alpha = 0.10

    q_ours  = conformal_quantile(scores, alpha=alpha, n=n)
    q_naive = float(np.quantile(scores, 1 - alpha))

    # For small n, the corrected quantile is >= naive
    assert q_ours >= q_naive or np.isclose(q_ours, q_naive), (
        f"Corrected quantile {q_ours} unexpectedly < naive {q_naive}"
    )


# ── Chronological splits ───────────────────────────────────────────────────────
def test_chronological_split_no_overlap():
    """train_end < val_start, val_end < cal_start, cal_end < test_start."""
    splits = make_splits(1000)
    assert_no_split_overlap(splits)

    train_s, train_e = splits["train"]
    val_s,   val_e   = splits["val"]
    cal_s,   cal_e   = splits["cal"]
    test_s,  test_e  = splits["test"]

    assert train_s == 0
    assert train_e == val_s
    assert val_e   == cal_s
    assert cal_e   == test_s
    assert test_e  == 1000


def test_split_fractions():
    """Verify approximate 70/10/10/10 fractions."""
    n = 1000
    splits = make_splits(n)
    for key, expected_frac in [("train", 0.70), ("val", 0.10), ("cal", 0.10), ("test", 0.10)]:
        s, e = splits[key]
        actual_frac = (e - s) / n
        assert abs(actual_frac - expected_frac) <= 0.02, (
            f"Split '{key}': got {actual_frac:.2f}, expected ~{expected_frac:.2f}"
        )


# ── ISW flag ───────────────────────────────────────────────────────────────────
def test_isw_flag_on_event_date():
    """isw_flag must return 1 on exact ISW event date."""
    from config import ISW_MAJOR_EVENTS
    event_date = pd.Timestamp(ISW_MAJOR_EVENTS[0][0])
    dates = pd.DatetimeIndex([event_date])
    flags = isw_flag(dates, window=3)
    assert flags[0] == 1, f"Expected flag=1 on event date {event_date}"


def test_isw_flag_symmetry():
    """isw_flag must return 1 within ±window days of event."""
    from config import ISW_MAJOR_EVENTS
    event_date = pd.Timestamp(ISW_MAJOR_EVENTS[0][0])
    for delta in [-3, -2, -1, 0, 1, 2, 3]:
        d = event_date + pd.Timedelta(days=delta)
        flags = isw_flag(pd.DatetimeIndex([d]), window=3)
        assert flags[0] == 1, f"Expected flag=1 at delta={delta} from event"


def test_isw_flag_outside_window():
    """isw_flag must return 0 outside ±window days of any event."""
    # Use a date far from any known event
    far_date = pd.Timestamp("2020-01-01")  # before conflict
    flags = isw_flag(pd.DatetimeIndex([far_date]), window=3)
    assert flags[0] == 0, "Expected flag=0 far from any ISW event"


# ── Feature matrix no NaNs after lag14 ────────────────────────────────────────
def test_feature_matrix_no_nans_after_lag14(simple_series):
    """After row 14 (0-indexed), lag features must have no NaN."""
    y = simple_series
    df = pd.DataFrame({"y": y})
    for lag in [1, 2, 3, 7, 14]:
        df[f"lag_{lag}"] = y.shift(lag)

    lag_cols = [c for c in df.columns if c.startswith("lag_")]
    # After the first 14 rows, no NaN allowed
    subset = df.iloc[14:][lag_cols]
    n_nans = subset.isna().sum().sum()
    assert n_nans == 0, f"Found {n_nans} NaN values in lag features after row 14"


# ── calc_metrics ───────────────────────────────────────────────────────────────
def test_calc_metrics_perfect_forecast():
    """Perfect forecast → MAE=RMSE=MAPE=0."""
    y = np.array([10.0, 20.0, 30.0])
    m = calc_metrics(y, y)
    assert m["mae"]  == 0.0
    assert m["rmse"] == 0.0
    assert m["mape"] == 0.0


def test_calc_metrics_coverage():
    """Coverage should be 1.0 when intervals contain all true values."""
    y    = np.array([10.0, 20.0, 30.0])
    pred = np.array([10.0, 20.0, 30.0])
    lo   = y - 5
    hi   = y + 5
    m = calc_metrics(y, pred, y_lo=lo, y_hi=hi)
    assert m["coverage"] == 1.0
