"""
utils.py — Ukraine Air-Raid Alerts Pipeline v2
Shared utility functions used across all stages.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    DARK_BG, CARD_BG, GRID_COL, TEXT_COL, MUTED, ACCENT,
    FIG_DPI, ISW_MAJOR_EVENTS, RANDOM_SEED,
)


# ── Logging ────────────────────────────────────────────────────────────────────
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a named logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ── Metrics ────────────────────────────────────────────────────────────────────
def calc_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lo: Optional[np.ndarray] = None,
    y_hi: Optional[np.ndarray] = None,
    label: str = "",
) -> Dict[str, float]:
    """
    Compute MAE, RMSE, MAPE, and optionally coverage + interval width.

    Parameters
    ----------
    y_true : array of actual values
    y_pred : array of point forecasts
    y_lo   : lower bound of prediction interval (optional)
    y_hi   : upper bound of prediction interval (optional)
    label  : model name for logging

    Returns
    -------
    dict with keys: mae, rmse, mape, [coverage, interval_width, efficiency_ratio]
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    err  = y_true - y_pred
    mae  = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    nonzero = y_true != 0
    mape = float(np.mean(np.abs(err[nonzero] / y_true[nonzero]))) * 100 if nonzero.any() else np.nan

    result: Dict[str, float] = {"mae": mae, "rmse": rmse, "mape": mape}

    if y_lo is not None and y_hi is not None:
        y_lo = np.asarray(y_lo, dtype=float)
        y_hi = np.asarray(y_hi, dtype=float)
        coverage = float(np.mean((y_true >= y_lo) & (y_true <= y_hi)))
        width    = float(np.mean(y_hi - y_lo))
        mean_y   = float(np.mean(y_true))
        efficiency = width / mean_y if mean_y != 0 else np.nan
        result.update({
            "coverage": coverage,
            "interval_width": width,
            "efficiency_ratio": efficiency,
        })

    if label:
        log = get_logger("metrics")
        log.info("%s → MAE=%.3f  RMSE=%.3f  MAPE=%.2f%%", label, mae, rmse, mape)

    return result


# ── Leakage check ──────────────────────────────────────────────────────────────
def leakage_check(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.30,
) -> List[str]:
    """
    Detect potential data leakage in feature matrix.

    Strategy: a feature has LEAKAGE if it encodes information unavailable at
    prediction time. The key signal is corr(feature_t, y_{t+1}) significantly
    EXCEEDS corr(y_t, y_{t+1}), i.e. the feature predicts the future better
    than simply knowing the current target value.

    For autocorrelated series, lag features naturally correlate with y_{t+1}
    because y_t does too — that is NOT leakage. Leakage occurs when a feature
    has incremental predictive power for y_{t+1} beyond what y_t provides.

    Implementation: flag feature if
        |corr(feature, y_{t+1})| - |corr(y_t, y_{t+1})| > threshold

    Parameters
    ----------
    X         : feature matrix (rows = time steps)
    y         : target series (same index as X)
    threshold : excess correlation above baseline that signals leakage

    Returns
    -------
    List of suspicious column names (empty = clean).
    """
    logger = get_logger("leakage_check")
    y_shifted = y.shift(-1).dropna()
    X_aligned = X.loc[y_shifted.index]
    y_curr    = y.loc[y_shifted.index]

    # Baseline: how well does y_t predict y_{t+1}?
    baseline = abs(y_curr.corr(y_shifted, method="spearman"))

    suspicious: List[str] = []
    for col in X_aligned.columns:
        try:
            corr = X_aligned[col].corr(y_shifted, method="spearman")
            excess = abs(corr) - baseline
            if excess > threshold:
                suspicious.append(col)
                logger.warning(
                    "Possible leakage: %s  |r|=%.3f  baseline=%.3f  excess=%.3f > %.2f",
                    col, abs(corr), baseline, excess, threshold,
                )
        except Exception:
            pass

    if not suspicious:
        logger.info("Leakage check PASSED — no features exceed excess-threshold %.2f", threshold)
    else:
        logger.error("Leakage check FAILED — %d suspicious features: %s", len(suspicious), suspicious)

    return suspicious


# ── Conformal prediction ───────────────────────────────────────────────────────
def conformal_quantile(scores: np.ndarray, alpha: float, n: int) -> float:
    """
    Finite-sample conformal quantile (Vovk et al.).

    q = quantile(scores, ceil((n+1)*(1-alpha)) / n)

    This guarantees marginal coverage >= 1-alpha unlike plain np.quantile.

    Parameters
    ----------
    scores : nonconformity scores on calibration set  |y - y_hat|
    alpha  : miscoverage level (e.g. 0.05 for 95% CI)
    n      : calibration set size (len(scores))

    Returns
    -------
    Scalar quantile value q95.
    """
    level = math.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)  # cap at 1.0 for small n
    return float(np.quantile(scores, level))


# ── ISW flag ───────────────────────────────────────────────────────────────────
def isw_flag(dates: pd.DatetimeIndex, window: int = 3) -> np.ndarray:
    """
    Binary flag: 1 if an ISW_MAJOR_EVENT falls within ±window calendar days.

    Parameters
    ----------
    dates  : DatetimeIndex of observations
    window : half-width in days

    Returns
    -------
    np.ndarray of 0/1 integers, same length as dates.
    """
    event_dates = pd.to_datetime([e[0] for e in ISW_MAJOR_EVENTS]).tz_localize(None)
    flags = np.zeros(len(dates), dtype=int)
    for i, d in enumerate(dates):
        d_naive = d.tz_localize(None) if getattr(d, "tzinfo", None) is not None else d
        for ev in event_dates:
            if abs((d_naive - ev).days) <= window:
                flags[i] = 1
                break
    return flags


def days_since_last_isw(dates: pd.DatetimeIndex) -> np.ndarray:
    """Days elapsed since the most recent ISW event (before or on each date)."""
    event_dates = sorted(pd.to_datetime([e[0] for e in ISW_MAJOR_EVENTS]).tz_localize(None))
    result = np.full(len(dates), np.nan)
    for i, d in enumerate(dates):
        d_naive = d.tz_localize(None) if getattr(d, "tzinfo", None) is not None else d
        past = [ev for ev in event_dates if ev <= d_naive]
        if past:
            result[i] = (d_naive - past[-1]).days
    return result


# ── Visualisation ──────────────────────────────────────────────────────────────
def style_ax(
    ax: plt.Axes,
    title: str = "",
    subtitle: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> None:
    """Apply unified dark GitHub-style theme to a matplotlib Axes."""
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.grid(color=GRID_COL, linewidth=0.5, linestyle="--", alpha=0.6)
    if title:
        ax.set_title(title, color=TEXT_COL, fontsize=11, fontweight="bold", pad=8)
    if subtitle:
        ax.text(
            0.5, 1.01, subtitle,
            transform=ax.transAxes,
            ha="center", va="bottom",
            color=MUTED, fontsize=8,
        )
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def make_fig(
    nrows: int = 1,
    ncols: int = 1,
    figsize: Optional[Tuple[float, float]] = None,
    title: str = "",
) -> Tuple[plt.Figure, np.ndarray]:
    """Create a figure with dark background. Returns (fig, axes_array)."""
    if figsize is None:
        figsize = (6 * ncols, 4 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=DARK_BG)
    if title:
        fig.suptitle(title, color=TEXT_COL, fontsize=13, fontweight="bold", y=0.98)
    axes_arr = np.array(axes).flatten() if not isinstance(axes, np.ndarray) else axes.flatten()
    return fig, axes_arr


def save_fig(fig: plt.Figure, name: str, out_dir: Path) -> Path:
    """Save figure with dark background at FIG_DPI."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=FIG_DPI, facecolor=DARK_BG, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Data split helper ──────────────────────────────────────────────────────────
def make_splits(n: int) -> Dict[str, Tuple[int, int]]:
    """
    Compute chronological 70/10/10/10 split indices.

    Returns dict with keys train, val, cal, test,
    each mapping to (start_idx, end_idx) exclusive of end.
    """
    from config import TRAIN_FRAC, VAL_FRAC, CAL_FRAC
    train_end = int(n * TRAIN_FRAC)
    val_end   = int(n * (TRAIN_FRAC + VAL_FRAC))
    cal_end   = int(n * (TRAIN_FRAC + VAL_FRAC + CAL_FRAC))
    return {
        "train": (0,         train_end),
        "val":   (train_end, val_end),
        "cal":   (val_end,   cal_end),
        "test":  (cal_end,   n),
    }


def assert_no_split_overlap(splits: Dict[str, Tuple[int, int]]) -> None:
    """Assert train_end < val_start, val_end < cal_start, cal_end < test_start."""
    assert splits["train"][1] <= splits["val"][0],   "train/val overlap!"
    assert splits["val"][1]   <= splits["cal"][0],   "val/cal overlap!"
    assert splits["cal"][1]   <= splits["test"][0],  "cal/test overlap!"
    assert splits["test"][1]  >  splits["test"][0],  "empty test set!"
