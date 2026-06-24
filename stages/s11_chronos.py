"""
Stage 11 — Chronos Zero-Shot Benchmark
Attempts to load ChronosPipeline for zero-shot inference.
Falls back to STL+naive proxy if unavailable.
Interprets result relative to SARIMA baseline.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    RESULTS_DIR, FIGURES_DIR, PATH_DAILY,
    PALETTE, TEXT_COL, MUTED, ACCENT, WARNING, DANGER,
    DARK_BG, CARD_BG,
)
from utils import calc_metrics, get_logger, make_fig, save_fig, style_ax, make_splits, assert_no_split_overlap
from stages.s02_preregister import verify_preregistration_unchanged

logger = get_logger("s11_chronos")
warnings.filterwarnings("ignore")

PROXY_WATERMARK = "⚠ STL PROXY — not real Chronos-2"


def _stl_proxy_forecast(y_train: np.ndarray, h: int) -> np.ndarray:
    """
    Fallback: STL decomposition on train, project trend + seasonal.
    NOT a substitute for real zero-shot inference; clearly watermarked.
    """
    try:
        from statsmodels.tsa.seasonal import STL
        stl = STL(y_train, period=7, robust=True)
        res = stl.fit()
        # Simple projection: last trend value + repeated seasonal cycle
        trend_last = res.trend[-1]
        seas_cycle  = res.seasonal[-7:]
        forecast    = np.array([
            trend_last + seas_cycle[i % 7]
            for i in range(h)
        ])
        return forecast
    except Exception as e:
        logger.warning("STL proxy failed: %s — using seasonal naive", e)
        return np.tile(y_train[-7:], (h // 7) + 1)[:h]


def run_chronos(
    y_train: np.ndarray,
    y_test: np.ndarray,
    h: int,
) -> Dict:
    """
    Attempt real Chronos; fall back to STL proxy.
    Returns dict with preds, metrics, method.
    """
    used_real_chronos = False
    preds = None

    try:
        from chronos import ChronosPipeline
        import torch

        logger.info("Chronos found — running zero-shot inference…")
        pipeline = ChronosPipeline.from_pretrained(
            "amazon/chronos-t5-small",
            device_map="cpu",
            torch_dtype=torch.float32,
        )
        context = torch.tensor(y_train[-512:].tolist()).unsqueeze(0)
        forecast_tensor, _ = pipeline.predict(context, prediction_length=h)
        preds = forecast_tensor[0].median(dim=0).values.numpy()
        used_real_chronos = True
        logger.info("Real Chronos inference complete")

    except ImportError:
        logger.info("chronos-forecasting not installed — using STL proxy")
        preds = _stl_proxy_forecast(y_train, h)

    except Exception as e:
        logger.warning("Chronos failed: %s — using STL proxy", e)
        preds = _stl_proxy_forecast(y_train, h)

    metrics = calc_metrics(y_test, preds, label=f"{'Chronos' if used_real_chronos else 'STL-proxy'}/test")

    return {
        "method": "chronos_zero_shot" if used_real_chronos else "stl_proxy",
        "real_chronos": used_real_chronos,
        "watermark": None if used_real_chronos else PROXY_WATERMARK,
        "predictions": preds.tolist(),
        "metrics": metrics,
    }


def interpret_result(chronos_mae: float, sarima_mae: float, naive_mae: float) -> str:
    """
    Interpret Chronos/proxy result relative to baselines.
    Decision tree from pre-specification:
    - Chronos ≈ SARIMA → predictable, structured seasonality
    - Chronos > Naïve  → event-driven, statistical models struggle
    - Chronos < Naïve  → zero-shot captures patterns beyond naïve
    """
    if chronos_mae <= sarima_mae * 1.05:
        return "Chronos ≈ SARIMA: series has learnable structure (seasonality + trend dominant)"
    elif chronos_mae >= naive_mae * 0.95:
        return "Chronos ≥ Naïve: event-driven component dominates; statistical models at ceiling"
    else:
        return "Chronos < Naïve but < SARIMA: moderate structure, fine-tuning would help"


def run(force: bool = False) -> Dict:
    result_file = RESULTS_DIR / "chronos_benchmark.json"
    if result_file.exists() and not force:
        logger.info("Stage 11 already complete")
        with open(result_file) as f:
            return json.load(f)

    assert verify_preregistration_unchanged(), "Pre-registration tampered!"

    daily    = pd.read_csv(PATH_DAILY, parse_dates=["date"])
    daily    = daily.sort_values("date").reset_index(drop=True)
    if hasattr(daily["date"].dtype, "tz") and daily["date"].dtype.tz is not None:
        daily["date"] = daily["date"].dt.tz_localize(None)
    y_all  = daily["alerts_count"].values.astype(float)
    splits = make_splits(len(y_all))
    assert_no_split_overlap(splits)

    tr_s, tr_e = splits["train"]
    ts_s, ts_e = splits["test"]

    y_train = y_all[tr_s:tr_e]
    y_test  = y_all[ts_s:ts_e]
    h       = len(y_test)

    # Run Chronos / proxy
    chronos_result = run_chronos(y_train, y_test, h)

    # Load baselines from Stage 07
    sarima_mae = naive_mae = None
    try:
        with open(RESULTS_DIR / "model_selection.json") as f:
            ms = json.load(f)
        sarima_mae = ms.get("sarima", {}).get("test_metrics", {}).get("mae")
        naive_mae  = ms.get("naive",  {}).get("test_metrics", {}).get("mae")
    except Exception:
        pass

    interpretation = None
    if sarima_mae and naive_mae:
        chronos_mae = chronos_result["metrics"]["mae"]
        interpretation = interpret_result(chronos_mae, sarima_mae, naive_mae)
        logger.info(
            "Chronos/proxy MAE=%.3f  SARIMA=%.3f  Naïve=%.3f",
            chronos_mae, sarima_mae, naive_mae,
        )
        logger.info("Interpretation: %s", interpretation)

    result = {
        **chronos_result,
        "sarima_mae": sarima_mae,
        "naive_mae":  naive_mae,
        "interpretation": interpretation,
    }
    # Don't store full pred list in JSON (large); use npy
    preds_arr = np.array(result.pop("predictions", []))
    np.save(RESULTS_DIR / "chronos_preds.npy", preds_arr)
    result["predictions_saved"] = "results/chronos_preds.npy"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2)

    # Figure
    _plot_chronos(
        pd.DatetimeIndex(daily["date"].iloc[ts_s:ts_e]),
        y_test, preds_arr, result,
    )
    return result


def _plot_chronos(dates_test, y_test, preds, result):
    try:
        fig, ax_arr = make_fig(1, 1, figsize=(13, 5))
        ax = ax_arr[0]

        ax.plot(dates_test, y_test, color=PALETTE["actual"], lw=1.5, label="Actual")
        ax.plot(dates_test, preds,  color=PALETTE.get("chronos", "#ff7b72"), lw=1.2,
                label=result.get("method", "chronos"), alpha=0.85)

        # Watermark if proxy
        if result.get("watermark"):
            ax.text(0.5, 0.5, result["watermark"],
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=14, color=DANGER, alpha=0.35, rotation=20, fontweight="bold")

        # Annotation
        mae = result.get("metrics", {}).get("mae", "?")
        interp = (result.get("interpretation") or "")[:60]
        ax.text(0.01, 0.97,
                f"MAE={mae:.2f}\n{interp}" if isinstance(mae, float) else f"MAE={mae}\n{interp}",
                transform=ax.transAxes, va="top", fontsize=8,
                color=TEXT_COL, bbox=dict(facecolor=CARD_BG, alpha=0.75, edgecolor="none"))

        method_lbl = "Chronos-2 Zero-Shot" if result.get("real_chronos") else "STL Proxy Benchmark"
        style_ax(ax, f"Stage 11 — {method_lbl}", xlabel="Date", ylabel="Alert count")
        ax.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=CARD_BG, edgecolor=MUTED)

        save_fig(fig, "fig10_chronos.png", FIGURES_DIR)
        logger.info("Saved → figures/fig10_chronos.png")
    except Exception as e:
        logger.warning("Chronos figure failed: %s", e)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--force", action="store_true")
    run(force=p.parse_args().force)
