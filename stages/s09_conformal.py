"""
Stage 09 — Conformal Prediction (H10)
Distribution-free CI using dedicated calibration set.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import RESULTS_DIR, FIGURES_DIR, PALETTE, TEXT_COL, MUTED, CARD_BG, DARK_BG
from utils import calc_metrics, conformal_quantile, get_logger, make_fig, save_fig, style_ax
from stages.s02_preregister import verify_preregistration_unchanged

logger = get_logger("s09_conformal")


def run(force: bool = False) -> dict:
    result_file = RESULTS_DIR / "h10_conformal.json"
    if result_file.exists() and not force:
        logger.info("Stage 09 already complete")
        with open(result_file) as f: return json.load(f)

    assert verify_preregistration_unchanged(), "Pre-registration tampered!"

    # Load predictions saved by Stage 08
    try:
        y_cal  = np.load(RESULTS_DIR / "y_cal.npy")
        y_test = np.load(RESULTS_DIR / "y_test.npy")
        y_hat_cal  = np.load(RESULTS_DIR / "ens_cal_preds.npy")
        y_hat_test = np.load(RESULTS_DIR / "ens_test_preds.npy")
    except FileNotFoundError as e:
        logger.error("Stage 08 outputs missing: %s", e)
        return {"error": str(e)}

    n_cal = len(y_cal)
    alpha = 0.05

    # Global conformal quantile
    scores_cal = np.abs(y_cal - y_hat_cal)
    q95 = conformal_quantile(scores_cal, alpha=alpha, n=n_cal)
    np.save(RESULTS_DIR / "conformal_quantiles.npy", np.array([q95]))

    lo = y_hat_test - q95
    hi = y_hat_test + q95

    metrics = calc_metrics(y_test, y_hat_test, y_lo=lo, y_hi=hi, label="Conformal/test")
    h10_confirmed = 0.94 <= metrics.get("coverage", 0) <= 0.97

    # Adaptive: local quantile (sorted by predicted value)
    sort_idx  = np.argsort(y_hat_cal)
    sorted_sc = scores_cal[sort_idx]
    window    = max(20, n_cal // 10)
    adaptive_q = np.zeros(len(y_hat_test))
    for i in range(len(y_hat_test)):
        close_idx = np.argsort(np.abs(y_hat_cal - y_hat_test[i]))[:window]
        adaptive_q[i] = conformal_quantile(scores_cal[close_idx], alpha, len(close_idx))

    lo_adp = y_hat_test - adaptive_q
    hi_adp = y_hat_test + adaptive_q
    adp_metrics = calc_metrics(y_test, y_hat_test, y_lo=lo_adp, y_hi=hi_adp, label="AdaptiveConformal/test")

    result = {
        "H": "H10",
        "alpha": alpha,
        "n_cal": n_cal,
        "global_q95": round(float(q95), 4),
        "global_metrics": metrics,
        "adaptive_metrics": adp_metrics,
        "h10_confirmed": h10_confirmed,
        "interpretation": (
            f"H10 {'confirmed' if h10_confirmed else 'not confirmed'}: "
            f"coverage={metrics.get('coverage', 0):.3f}"
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f: json.dump(result, f, indent=2)

    _plot_conformal(y_test, y_hat_test, lo, hi, lo_adp, hi_adp, result)
    return result


def _plot_conformal(y_test, y_hat, lo, hi, lo_adp, hi_adp, result):
    try:
        fig, axes = make_fig(1, 2, figsize=(14, 5), title="Stage 09 — Conformal Prediction (H10)")
        ax0, ax1 = axes
        t = np.arange(len(y_test))

        ax0.fill_between(t, lo, hi, alpha=0.25, color=PALETTE.get("ci_lo","#1f4068"), label=f"95% CI (global)")
        ax0.plot(t, y_hat, color=PALETTE["sarima"],  lw=1.2, label="Forecast")
        ax0.plot(t, y_test, color=PALETTE["actual"], lw=1.5, label="Actual")
        style_ax(ax0, f"Global Conformal CI\ncoverage={result['global_metrics'].get('coverage',0):.3f}  width={result['global_metrics'].get('interval_width',0):.1f}")
        ax0.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=CARD_BG, edgecolor=MUTED)

        ax1.fill_between(t, lo_adp, hi_adp, alpha=0.25, color="#3fb950", label="95% CI (adaptive)")
        ax1.plot(t, y_hat,  color=PALETTE["sarima"],  lw=1.2, label="Forecast")
        ax1.plot(t, y_test, color=PALETTE["actual"],  lw=1.5, label="Actual")
        style_ax(ax1, f"Adaptive Conformal CI\ncoverage={result['adaptive_metrics'].get('coverage',0):.3f}  width={result['adaptive_metrics'].get('interval_width',0):.1f}")
        ax1.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=CARD_BG, edgecolor=MUTED)

        save_fig(fig, "fig08_conformal.png", FIGURES_DIR)
        logger.info("Saved → figures/fig08_conformal.png")
    except Exception as e:
        logger.warning("Conformal figure failed: %s", e)


if __name__ == "__main__":
    import argparse; p = argparse.ArgumentParser(); p.add_argument("--force", action="store_true")
    run(force=p.parse_args().force)
