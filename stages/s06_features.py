"""
Stage 06 — Feature Engineering (leakage-free)
Builds feature_matrix.csv. All rolling/lag windows use only past data.
Oblast encodings computed on TRAIN SET ONLY, applied to val/cal/test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DATA_DIR, RESULTS_DIR, PATH_DAILY, PATH_FEATURES,
    ISW_MAJOR_EVENTS, RANDOM_SEED,
)
from utils import (
    get_logger, isw_flag, days_since_last_isw, leakage_check,
    make_splits, assert_no_split_overlap,
)

logger = get_logger("s06_features")


def build_feature_matrix(daily: pd.DataFrame, splits: Dict) -> pd.DataFrame:
    """
    Build leakage-free feature matrix from daily alerts_count series.
    No information about t is used when computing features for row t.
    """
    df = daily.sort_values("date").reset_index(drop=True).copy()
    y  = df["alerts_count"].values.astype(float)
    n  = len(df)

    train_s, train_e = splits["train"]

    feat = pd.DataFrame({"date": df["date"], "y": y})

    # ── Lag features (purely historical) ──────────────────────────────────────
    for lag in [1, 2, 3, 7, 14]:
        feat[f"lag_{lag}"] = pd.Series(y).shift(lag).values

    # ── Rolling stats (end at t-1, never include t) ───────────────────────────
    s = pd.Series(y)
    feat["roll_mean_7d"]  = s.shift(1).rolling(7,  min_periods=4).mean().values
    feat["roll_std_7d"]   = s.shift(1).rolling(7,  min_periods=4).std().values
    feat["roll_mean_30d"] = s.shift(1).rolling(30, min_periods=15).mean().values
    feat["roll_max_7d"]   = s.shift(1).rolling(7,  min_periods=4).max().values

    # ── Temporal features (deterministic, zero leakage) ───────────────────────
    dates = pd.to_datetime(df["date"])
    feat["dow"]         = dates.dt.dayofweek
    feat["month"]       = dates.dt.month
    feat["year"]        = dates.dt.year
    feat["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    feat["quarter"]     = dates.dt.quarter
    feat["is_weekend"]  = (feat["dow"] >= 5).astype(int)
    feat["days_since_start"] = (dates - dates.min()).dt.days

    # Cyclic encoding
    feat["sin_dow"]   = np.sin(2 * np.pi * feat["dow"]   / 7)
    feat["cos_dow"]   = np.cos(2 * np.pi * feat["dow"]   / 7)
    feat["sin_month"] = np.sin(2 * np.pi * feat["month"] / 12)
    feat["cos_month"] = np.cos(2 * np.pi * feat["month"] / 12)

    # ── Astronomical ──────────────────────────────────────────────────────────
    try:
        import ephem
        def _phase(d: pd.Timestamp) -> float:
            m = ephem.Moon(); m.compute(d.date().isoformat()); return float(m.phase) / 100.0
        feat["moon_phase"] = dates.apply(_phase)
    except ImportError:
        known_new = pd.Timestamp("2022-01-02")
        feat["moon_phase"] = ((dates - known_new).dt.days % 29.53) / 29.53

    feat["is_dark_moon"]  = (feat["moon_phase"] < 0.1).astype(int)
    feat["is_new_moon"]   = (feat["moon_phase"] < 0.05).astype(int)
    feat["is_full_moon"]  = ((feat["moon_phase"] > 0.45) & (feat["moon_phase"] < 0.55)).astype(int)

    # ── ISW conflict flags (a priori list, no lookahead bias) ─────────────────
    feat["isw_flag_3d"]  = isw_flag(pd.DatetimeIndex(dates), window=3)
    feat["isw_flag_7d"]  = isw_flag(pd.DatetimeIndex(dates), window=7)
    feat["days_since_last_isw"] = days_since_last_isw(pd.DatetimeIndex(dates))
    _anchor = pd.Timestamp("2022-02-24")
    feat["campaign_week"] = (dates.dt.tz_localize(None) - _anchor).dt.days // 7

    # ── Cluster ID (from Stage 05 if available) ───────────────────────────────
    cluster_file = RESULTS_DIR / "h06_clusters.json"
    if cluster_file.exists():
        with open(cluster_file) as f:
            h06 = json.load(f)
        # Daily series has no direct oblast → use a summary cluster encoding
        # Assign cluster_id=0 for the national series (placeholder)
        feat["cluster_id"] = 0  # overridable per-oblast in extended pipeline
        logger.info("Cluster info loaded (cluster_id=0 for national series)")
    else:
        feat["cluster_id"] = 0
        logger.warning("h06_clusters.json not found — cluster_id=0")

    # ── Oblast mean alert rate (train-only encoding) ──────────────────────────
    # For the national daily series, this is the global mean (computed on train)
    train_mean = float(y[train_s:train_e].mean())
    feat["train_mean_rate"] = train_mean  # constant feature; captures baseline level

    return feat


def run_vif_analysis(X: pd.DataFrame, numeric_cols: List[str]) -> Dict:
    """Compute VIF for all numeric features. Flag VIF > 10."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    results = {}
    data = X[numeric_cols].dropna()
    if len(data) < 30:
        return {"error": "insufficient data for VIF"}
    for i, col in enumerate(numeric_cols):
        try:
            vif = variance_inflation_factor(data.values, i)
            results[col] = round(float(vif), 3)
        except Exception:
            results[col] = None
    return results


def run(force: bool = False) -> pd.DataFrame:
    """Run stage 06. Returns feature_matrix DataFrame."""
    if PATH_FEATURES.exists() and not force:
        logger.info("Stage 06 already complete — loading %s", PATH_FEATURES)
        return pd.read_csv(PATH_FEATURES, parse_dates=["date"])

    daily  = pd.read_csv(PATH_DAILY, parse_dates=["date"])
    daily  = daily.sort_values("date").reset_index(drop=True)
    if hasattr(daily["date"].dtype, "tz") and daily["date"].dtype.tz is not None:
        daily["date"] = daily["date"].dt.tz_localize(None)
    splits = make_splits(len(daily))
    assert_no_split_overlap(splits)

    feat = build_feature_matrix(daily, splits)

    # ── Leakage check ──────────────────────────────────────────────────────────
    _, train_e = splits["train"]
    X_train = feat.iloc[:train_e].drop(columns=["date", "y"])
    y_train = feat.iloc[:train_e]["y"]
    # Remove rows with NaN (lag14 requires 14+ rows)
    valid   = X_train.dropna()
    y_valid = y_train.loc[valid.index]

    suspicious = leakage_check(valid, y_valid, threshold=0.30)
    if suspicious:
        logger.error("⚠ Leakage detected in: %s — removing these features!", suspicious)
        feat = feat.drop(columns=suspicious, errors="ignore")

    # ── VIF analysis ──────────────────────────────────────────────────────────
    numeric_cols = [c for c in feat.columns if c not in ("date", "y") and feat[c].dtype in [np.float64, np.int64]]
    vif_results  = run_vif_analysis(feat.dropna(), numeric_cols)

    high_vif = [col for col, v in vif_results.items() if v and v > 10]
    if high_vif:
        logger.warning("High VIF features (>10): %s", high_vif)
        # Don't auto-drop: document for interpretation; analyst decides

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "vif_analysis.json", "w") as f:
        json.dump(vif_results, f, indent=2)
    logger.info("VIF analysis saved → results/vif_analysis.json")

    # Save
    feat.to_csv(PATH_FEATURES, index=False)
    logger.info("Feature matrix saved → %s  (%d rows, %d cols)",
                PATH_FEATURES, len(feat), len(feat.columns))
    return feat


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
