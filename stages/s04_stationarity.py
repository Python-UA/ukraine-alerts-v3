"""
Stage 04 — Stationarity, STL Decomposition & Structural Breaks
Tests H05 (ADF + KPSS). All tests on TRAIN SET ONLY.
Produces fig03_stationarity.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import FIGURES_DIR, RESULTS_DIR, PATH_DAILY, PALETTE, TEXT_COL, MUTED, ACCENT, WARNING, DANGER, DARK_BG
from utils import get_logger, make_fig, save_fig, style_ax, make_splits, assert_no_split_overlap
from stages.s02_preregister import verify_preregistration_unchanged
import matplotlib.pyplot as plt

logger = get_logger("s04_stationarity")


def run_adf_kpss(y_train: np.ndarray) -> Dict:
    """ADF + KPSS stationarity tests on training series."""
    from statsmodels.tsa.stattools import adfuller, kpss

    logger.info("H05: ADF test…")
    adf_result = adfuller(y_train, autolag="AIC", regression="ct")
    adf_stat, adf_p, adf_lag = adf_result[0], adf_result[1], adf_result[2]
    adf_crits = adf_result[4]

    logger.info("H05: KPSS test…")
    try:
        kpss_result = kpss(y_train, regression="ct", nlags="auto")
        kpss_stat, kpss_p = kpss_result[0], kpss_result[1]
        kpss_crits = kpss_result[3]
    except Exception as e:
        logger.warning("KPSS failed: %s — using nlags=10", e)
        kpss_result = kpss(y_train, regression="ct", nlags=10)
        kpss_stat, kpss_p = kpss_result[0], kpss_result[1]
        kpss_crits = kpss_result[3]

    # Interpretation
    adf_rejects  = adf_p < 0.05
    kpss_rejects = kpss_p < 0.05

    if adf_rejects and kpss_rejects:
        interpretation = "Trend-stationary (both tests reject H0)"
    elif adf_rejects and not kpss_rejects:
        interpretation = "Stationary (ADF rejects, KPSS does not)"
    elif not adf_rejects and kpss_rejects:
        interpretation = "Unit-root / non-stationary (neither confirms stationarity)"
    else:
        interpretation = "Ambiguous (neither test rejects)"

    result = {
        "H": "H05",
        "adf": {
            "statistic": round(float(adf_stat), 6),
            "p": float(adf_p),
            "used_lag": int(adf_lag),
            "critical_values": {k: round(float(v), 4) for k, v in adf_crits.items()},
            "rejects_unit_root": bool(adf_rejects),
        },
        "kpss": {
            "statistic": round(float(kpss_stat), 6),
            "p": float(kpss_p),
            "critical_values": {k: round(float(v), 4) for k, v in kpss_crits.items()},
            "rejects_stationarity": bool(kpss_rejects),
        },
        "interpretation": interpretation,
        "h05_confirmed": bool(adf_rejects and kpss_rejects),
    }
    logger.info(
        "H05: ADF p=%.4f (reject=%s)  KPSS p=%.4f (reject=%s)  → %s",
        adf_p, adf_rejects, kpss_p, kpss_rejects, interpretation,
    )
    return result


def run_stl(y_train: np.ndarray) -> Dict:
    """STL decomposition with seasonal strength and irregular share."""
    from statsmodels.tsa.seasonal import STL

    logger.info("STL decomposition (period=7, robust=True)…")
    stl = STL(y_train, period=7, robust=True)
    res = stl.fit()

    var_resid   = float(np.var(res.resid))
    var_seas    = float(np.var(res.seasonal))
    var_total   = float(np.var(y_train))

    seas_strength   = max(0.0, 1 - var_resid / max(var_seas + var_resid, 1e-10))
    irregular_share = var_resid / max(var_total, 1e-10)

    result = {
        "period": 7,
        "robust": True,
        "seasonal_strength": round(seas_strength, 4),
        "irregular_share":   round(irregular_share, 4),
        "var_resid":  round(var_resid, 4),
        "var_seas":   round(var_seas, 4),
        "var_total":  round(var_total, 4),
        "components": {
            "trend":    res.trend.tolist(),
            "seasonal": res.seasonal.tolist(),
            "resid":    res.resid.tolist(),
        },
    }
    logger.info(
        "STL: seasonal_strength=%.3f  irregular_share=%.3f",
        seas_strength, irregular_share,
    )
    return result, res


def run_acf_pacf(y_train: np.ndarray, nlags: int = 42) -> Dict:
    """Compute ACF and PACF up to nlags."""
    from statsmodels.tsa.stattools import acf, pacf

    acf_vals, acf_ci  = acf(y_train, nlags=nlags, alpha=0.05)
    pacf_vals, pacf_ci = pacf(y_train, nlags=nlags, alpha=0.05, method="ywm")

    # Identify AR order: last PACF lag outside CI before decay
    n = len(y_train)
    ci_bound = 1.96 / np.sqrt(n)
    ar_order = 0
    for k in range(1, min(nlags + 1, len(pacf_vals))):
        if abs(pacf_vals[k]) > ci_bound:
            ar_order = k

    return {
        "nlags": nlags,
        "acf":   acf_vals.tolist(),
        "pacf":  pacf_vals.tolist(),
        "acf_ci_lo":  acf_ci[:, 0].tolist(),
        "acf_ci_hi":  acf_ci[:, 1].tolist(),
        "ci_bound": round(float(ci_bound), 4),
        "suggested_ar_order": ar_order,
    }


def run_breakpoints(y_train: np.ndarray, dates_train: pd.DatetimeIndex) -> Dict:
    """Structural break detection with ruptures (Binseg + Pelt)."""
    try:
        import ruptures as rpt
    except ImportError:
        logger.warning("ruptures not installed — skipping breakpoint detection")
        return {"error": "ruptures not available"}

    y_arr = y_train.reshape(-1, 1)

    # Binseg L2
    binseg = rpt.Binseg(model="l2").fit(y_arr)
    binseg_bkps = binseg.predict(n_bkps=5)

    # Pelt RBF
    try:
        pelt = rpt.Pelt(model="rbf").fit(y_arr)
        pelt_bkps = pelt.predict(pen=10)
    except Exception as e:
        logger.warning("Pelt failed: %s", e)
        pelt_bkps = []

    def idx_to_date(idx_list: List[int]) -> List[str]:
        out = []
        for i in idx_list:
            if i < len(dates_train):
                out.append(str(dates_train[i].date()))
        return out

    result = {
        "binseg": {
            "breakpoint_indices": binseg_bkps,
            "breakpoint_dates":   idx_to_date(binseg_bkps),
        },
        "pelt": {
            "breakpoint_indices": pelt_bkps,
            "breakpoint_dates":   idx_to_date(pelt_bkps),
        },
    }
    logger.info("Breakpoints (Binseg): %s", result["binseg"]["breakpoint_dates"])
    logger.info("Breakpoints (Pelt):   %s", result["pelt"]["breakpoint_dates"])
    return result


def plot_stationarity(
    daily: pd.DataFrame,
    y_train: np.ndarray,
    dates_train: pd.DatetimeIndex,
    stl_res,
    acf_data: Dict,
    bkps: Dict,
    adf_kpss: Dict,
) -> None:
    """fig03_stationarity.png — STL + ADF/KPSS annotation + ACF/PACF + breakpoints."""
    fig = plt.figure(figsize=(16, 14), facecolor=DARK_BG)
    fig.suptitle("Stage 04 — Stationarity & Decomposition (H05)",
                 color=TEXT_COL, fontsize=13, fontweight="bold", y=0.99)

    # 6-panel layout: STL (4 panels) + ACF + PACF
    gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.3,
                           left=0.07, right=0.97, top=0.95, bottom=0.05)
    ax_orig  = fig.add_subplot(gs[0, 0])
    ax_trend = fig.add_subplot(gs[0, 1])
    ax_seas  = fig.add_subplot(gs[1, 0])
    ax_resid = fig.add_subplot(gs[1, 1])
    ax_acf   = fig.add_subplot(gs[2, 0])
    ax_pacf  = fig.add_subplot(gs[2, 1])

    # STL original + breakpoints
    ax_orig.plot(dates_train, y_train, color=ACCENT, lw=0.9, alpha=0.85)
    for bkp_date_str in bkps.get("binseg", {}).get("breakpoint_dates", []):
        ax_orig.axvline(pd.Timestamp(bkp_date_str), color=DANGER, lw=1.5, ls="--", alpha=0.8)
    style_ax(ax_orig, "Original Series + Structural Breaks (Binseg)")

    # ADF/KPSS annotation
    interp = adf_kpss.get("interpretation", "")
    adf_p  = adf_kpss.get("adf", {}).get("p", "?")
    kpss_p = adf_kpss.get("kpss", {}).get("p", "?")
    ax_orig.text(0.01, 0.97,
                 f"ADF p={float(adf_p):.4f}  KPSS p={float(kpss_p):.4f}\n{interp}",
                 transform=ax_orig.transAxes, va="top", fontsize=8,
                 color=TEXT_COL, bbox=dict(facecolor="#161b22", alpha=0.7, edgecolor="none"))

    # Trend
    ax_trend.plot(dates_train, stl_res.trend, color=WARNING, lw=1.2)
    style_ax(ax_trend, "STL — Trend Component")

    # Seasonal
    ax_seas.plot(dates_train, stl_res.seasonal, color="#3fb950", lw=0.8, alpha=0.8)
    style_ax(ax_seas, "STL — Seasonal Component (period=7)")

    # Residual
    ax_resid.plot(dates_train, stl_res.resid, color=MUTED, lw=0.6, alpha=0.7)
    ax_resid.axhline(0, color=ACCENT, lw=0.8, ls="--")
    style_ax(ax_resid, "STL — Residual (irregular) Component")

    # ACF
    lags  = np.arange(len(acf_data["acf"]))
    ci_b  = acf_data["ci_bound"]
    ax_acf.bar(lags, acf_data["acf"], color=ACCENT, width=0.7, alpha=0.8)
    ax_acf.axhline(ci_b,  color=WARNING, lw=1, ls="--")
    ax_acf.axhline(-ci_b, color=WARNING, lw=1, ls="--")
    ax_acf.axhline(0, color=MUTED, lw=0.5)
    style_ax(ax_acf, "ACF (lag 0..42)", xlabel="Lag (days)", ylabel="Correlation")

    # PACF
    ax_pacf.bar(lags, acf_data["pacf"], color="#3fb950", width=0.7, alpha=0.8)
    ax_pacf.axhline(ci_b,  color=WARNING, lw=1, ls="--")
    ax_pacf.axhline(-ci_b, color=WARNING, lw=1, ls="--")
    ax_pacf.axhline(0, color=MUTED, lw=0.5)
    style_ax(ax_pacf,
             f"PACF (suggested AR={acf_data['suggested_ar_order']})",
             xlabel="Lag (days)", ylabel="Partial correlation")

    save_fig(fig, "fig03_stationarity.png", FIGURES_DIR)
    logger.info("Saved → figures/fig03_stationarity.png")


def run(force: bool = False) -> Dict:
    """Run stage 04. Returns results dict."""
    result_file = RESULTS_DIR / "h05_stationarity.json"
    if result_file.exists() and not force:
        logger.info("Stage 04 already complete — loading cached results")
        with open(result_file) as f:
            return json.load(f)

    assert verify_preregistration_unchanged(), "Pre-registration tampered! Aborting."

    # Load and prepare daily series
    daily  = pd.read_csv(PATH_DAILY, parse_dates=["date"])
    daily  = daily.sort_values("date").reset_index(drop=True)
    if hasattr(daily["date"].dtype, "tz") and daily["date"].dtype.tz is not None:
        daily["date"] = daily["date"].dt.tz_localize(None)
    y_all  = daily["alerts_count"].values.astype(float)

    splits = make_splits(len(y_all))
    assert_no_split_overlap(splits)
    _, train_end = splits["train"]

    y_train     = y_all[:train_end]
    dates_train = pd.DatetimeIndex(daily["date"].iloc[:train_end])
    logger.info("Train set: %d days [%s → %s]",
                len(y_train), dates_train[0].date(), dates_train[-1].date())

    # Tests
    adf_kpss = run_adf_kpss(y_train)
    stl_data, stl_res = run_stl(y_train)
    acf_data = run_acf_pacf(y_train, nlags=42)
    bkps     = run_breakpoints(y_train, dates_train)

    full_result = {
        **adf_kpss,
        "stl": {k: v for k, v in stl_data.items() if k != "components"},
        "acf_pacf": {k: v for k, v in acf_data.items() if k not in ("acf", "pacf", "acf_ci_lo", "acf_ci_hi")},
        "breakpoints": bkps,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f:
        json.dump(full_result, f, indent=2)

    # Figure
    plot_stationarity(daily, y_train, dates_train, stl_res, acf_data, bkps, adf_kpss)

    return full_result


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
