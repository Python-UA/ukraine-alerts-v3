"""
Stage 08 — Two-Stage Stacking Ensemble (H09)
Prophet → residuals → LightGBM. OLS weights on VAL SET ONLY.
Test set untouched until final evaluation.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    MODELS_DIR, RESULTS_DIR, FIGURES_DIR, PATH_DAILY, PATH_FEATURES,
    PALETTE, TEXT_COL, MUTED, ACCENT, DARK_BG, CARD_BG, RANDOM_SEED,
)
from utils import calc_metrics, get_logger, make_fig, save_fig, style_ax, make_splits, assert_no_split_overlap
from stages.s02_preregister import verify_preregistration_unchanged

logger = get_logger("s08_ensemble")
warnings.filterwarnings("ignore")


def _load_model(name: str):
    path = MODELS_DIR / f"{name}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def get_prophet_predictions(
    prophet_model,
    dates: pd.DatetimeIndex,
    feat_df: pd.DataFrame,
    feature_cols,
) -> np.ndarray:
    """Get Prophet predictions for arbitrary date range."""
    try:
        extra_regressors = [c for c in ["isw_flag_3d", "isw_flag_7d", "moon_phase"]
                            if c in feature_cols and hasattr(prophet_model, "extra_regressors")]
        df_pred = pd.DataFrame({"ds": dates})
        for col in extra_regressors:
            if col in feat_df.columns:
                df_pred[col] = feat_df[col].values
        return prophet_model.predict(df_pred)["yhat"].values
    except Exception as e:
        logger.warning("Prophet predict failed: %s", e)
        return np.zeros(len(dates))


def run(force: bool = False) -> Dict:
    """Run stage 08. Returns ensemble results."""
    result_file = RESULTS_DIR / "ensemble_weights.json"
    if result_file.exists() and not force:
        logger.info("Stage 08 already complete")
        with open(result_file) as f:
            return json.load(f)

    assert verify_preregistration_unchanged(), "Pre-registration tampered!"

    daily    = pd.read_csv(PATH_DAILY, parse_dates=["date"])
    daily    = daily.sort_values("date").reset_index(drop=True)
    if hasattr(daily["date"].dtype, "tz") and daily["date"].dtype.tz is not None:
        daily["date"] = daily["date"].dt.tz_localize(None)
    feat_df  = pd.read_csv(PATH_FEATURES, parse_dates=["date"])
    feat_df  = feat_df.sort_values("date").reset_index(drop=True)

    y_all    = daily["alerts_count"].values.astype(float)
    splits   = make_splits(len(y_all))
    assert_no_split_overlap(splits)

    tr_s, tr_e = splits["train"]
    vl_s, vl_e = splits["val"]
    cl_s, cl_e = splits["cal"]
    ts_s, ts_e = splits["test"]

    y_train = y_all[tr_s:tr_e]
    y_val   = y_all[vl_s:vl_e]
    y_cal   = y_all[cl_s:cl_e]
    y_test  = y_all[ts_s:ts_e]

    dates_all   = pd.DatetimeIndex(daily["date"])
    dates_train = dates_all[tr_s:tr_e]
    dates_val   = dates_all[vl_s:vl_e]
    dates_cal   = dates_all[cl_s:cl_e]
    dates_test  = dates_all[ts_s:ts_e]

    feature_cols = [c for c in feat_df.columns if c not in ("date", "y")]

    # ── Level 1: Prophet fitted on TRAIN ONLY ────────────────────────────────
    prophet_model = _load_model("prophet_final")

    if prophet_model is None:
        logger.warning("Prophet model not found — fitting with defaults")
        from prophet import Prophet
        prophet_model = Prophet(changepoint_prior_scale=0.1, uncertainty_samples=0)
        train_df = pd.DataFrame({"ds": dates_train, "y": y_train})
        prophet_model.fit(train_df)

    # Prophet predictions on all splits
    feat_train = feat_df.iloc[tr_s:tr_e][feature_cols].reset_index(drop=True)
    feat_val   = feat_df.iloc[vl_s:vl_e][feature_cols].reset_index(drop=True)
    feat_cal   = feat_df.iloc[cl_s:cl_e][feature_cols].reset_index(drop=True)
    feat_test  = feat_df.iloc[ts_s:ts_e][feature_cols].reset_index(drop=True)

    prop_train = get_prophet_predictions(prophet_model, dates_train, feat_train, feature_cols)
    prop_val   = get_prophet_predictions(prophet_model, dates_val,   feat_val,   feature_cols)
    prop_cal   = get_prophet_predictions(prophet_model, dates_cal,   feat_cal,   feature_cols)
    prop_test  = get_prophet_predictions(prophet_model, dates_test,  feat_test,  feature_cols)

    # ── Level 2: LightGBM on residuals ────────────────────────────────────────
    resid_train = y_train - prop_train

    # Feature matrix for residuals: original features + prophet_pred
    def _feat_with_prop(feat_sub: pd.DataFrame, prop_preds: np.ndarray) -> pd.DataFrame:
        X = feat_sub.copy()
        X["prophet_pred"] = prop_preds
        return X.dropna()

    X_res_train = _feat_with_prop(feat_train, prop_train)
    X_res_val   = _feat_with_prop(feat_val,   prop_val)

    # Align residuals to non-NaN rows
    valid_idx_train = X_res_train.index
    resid_train_aligned = resid_train[valid_idx_train]

    try:
        import lightgbm as lgb
        lgbm_res_model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
        valid_idx_val = X_res_val.index
        resid_val = y_val - prop_val
        resid_val_aligned = resid_val[valid_idx_val]

        lgbm_res_model.fit(
            X_res_train, resid_train_aligned,
            eval_set=[(X_res_val, resid_val_aligned)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
    except Exception as e:
        logger.error("LGBM residual model failed: %s", e)
        lgbm_res_model = None

    # Ensemble predictions
    def _ensemble_pred(feat_sub, prop_pred, lgbm_res_m) -> np.ndarray:
        if lgbm_res_m is None:
            return prop_pred
        X_with_prop = _feat_with_prop(feat_sub, prop_pred)
        if len(X_with_prop) == 0:
            return prop_pred
        res_pred = np.zeros(len(prop_pred))
        res_pred[X_with_prop.index] = lgbm_res_m.predict(X_with_prop)
        return prop_pred + res_pred

    ens_val   = _ensemble_pred(feat_val,   prop_val,  lgbm_res_model)
    ens_cal   = _ensemble_pred(feat_cal,   prop_cal,  lgbm_res_model)
    ens_test  = _ensemble_pred(feat_test,  prop_test, lgbm_res_model)

    # ── OLS stacking weights on VAL SET ONLY ──────────────────────────────────
    # Load individual model val predictions from stage 07
    model_sel = {}
    model_sel_path = RESULTS_DIR / "model_selection.json"
    if model_sel_path.exists():
        with open(model_sel_path) as f:
            model_sel = json.load(f)

    # Re-derive val predictions for OLS (from stored metrics if preds not saved)
    # Use SARIMA + Prophet + LGBM on val for OLS weights
    sarima_val_mae = (model_sel.get("sarima", {}).get("val_metrics", {}).get("mae") or
                      model_sel.get("naive",  {}).get("val_metrics", {}).get("mae") or 0.0)

    # Use available base model val preds (approximate from stored predictions)
    # True leakage-free stacking: collect val preds from each model
    logger.info("Computing OLS stacking weights on VAL SET…")

    # Stack matrix for OLS: [n_val × n_models]
    val_preds_matrix = np.column_stack([prop_val, ens_val])
    stack_labels = ["prophet", "ensemble"]

    # Try to load sarima val preds if available
    sarima_model_pkl = _load_model("sarima_final")
    lgbm_model_pkl   = _load_model("lgbm_final")

    if sarima_model_pkl is not None:
        try:
            sarima_v = sarima_model_pkl.predict(n_periods=len(y_val))
            val_preds_matrix = np.column_stack([sarima_v, prop_val, ens_val])
            stack_labels = ["sarima", "prophet", "ensemble"]
        except Exception:
            pass

    # NNLS: weights >= 0, sum = 1
    try:
        A = val_preds_matrix
        b = y_val
        weights_raw, _ = nnls(A, b)
        weights_sum = weights_raw.sum()
        ols_weights = weights_raw / max(weights_sum, 1e-10)
    except Exception as e:
        logger.warning("NNLS failed: %s — using uniform weights", e)
        ols_weights = np.ones(val_preds_matrix.shape[1]) / val_preds_matrix.shape[1]

    # Final stacked val/test prediction
    stacked_val  = val_preds_matrix @ ols_weights
    test_preds_matrix = np.column_stack([p for p in [
        (sarima_model_pkl.predict(n_periods=len(y_val) + len(y_cal) + len(y_test))[len(y_val) + len(y_cal):]
         if sarima_model_pkl and len(stack_labels) == 3 else None),
        prop_test, ens_test,
    ] if p is not None])
    stacked_test = test_preds_matrix @ ols_weights[:test_preds_matrix.shape[1]]

    logger.info("OLS weights: %s → %s", stack_labels, [round(float(w), 4) for w in ols_weights])

    # ── H09: ensemble vs best single model ───────────────────────────────────
    ens_val_mae  = float(np.mean(np.abs(y_val - stacked_val)))
    best_single_val_mae = min(
        [v for v in [float(m.get("val_metrics", {}).get("mae", np.inf))
                     for m in [model_sel.get(k, {}) for k in ["naive","sarima","sarimax","lgbm","prophet"]]]
         if v and not np.isnan(v)],
        default=np.inf,
    )
    h09_confirmed = ens_val_mae < best_single_val_mae * 0.95

    ens_test_mae = float(np.mean(np.abs(y_test - stacked_test)))
    logger.info("H09: ensemble val_MAE=%.3f  best_single=%.3f  confirmed=%s",
                ens_val_mae, best_single_val_mae, h09_confirmed)

    # Save weights
    weight_result = {
        "H": "H09",
        "stack_labels": stack_labels,
        "ols_weights":  [round(float(w), 4) for w in ols_weights],
        "ensemble_val_mae": round(ens_val_mae, 4),
        "best_single_val_mae": round(best_single_val_mae, 4) if not np.isinf(best_single_val_mae) else None,
        "h09_confirmed": h09_confirmed,
        "test_metrics": calc_metrics(y_test, stacked_test, label="Ensemble/test"),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f:
        json.dump(weight_result, f, indent=2)
    np.save(MODELS_DIR / "ensemble_weights.npy", ols_weights)

    # Store stacked predictions for Stage 09
    np.save(RESULTS_DIR / "ens_cal_preds.npy",   ens_cal)
    np.save(RESULTS_DIR / "ens_test_preds.npy",  stacked_test)
    np.save(RESULTS_DIR / "y_cal.npy", y_cal)
    np.save(RESULTS_DIR / "y_test.npy", y_test)

    # ── Figure ────────────────────────────────────────────────────────────────
    _plot_ensemble(daily, y_all, splits, prop_val, ens_val, stacked_val, y_val, weight_result)

    return weight_result


def _plot_ensemble(daily, y_all, splits, prop_val, ens_val, stacked_val, y_val, result):
    try:
        dates_all = pd.DatetimeIndex(daily["date"])
        vl_s = splits["val"][0]; vl_e = splits["val"][1]
        dates_val = dates_all[vl_s:vl_e]

        fig, axes = make_fig(1, 2, figsize=(14, 5),
                              title="Stage 08 — Ensemble (H09)")
        ax0, ax1 = axes

        ax0.plot(dates_val, y_val,       color=PALETTE["actual"],   lw=1.5, label="Actual")
        ax0.plot(dates_val, prop_val,    color=PALETTE["prophet"],  lw=1.0, alpha=0.7, label="Prophet (L1)")
        ax0.plot(dates_val, ens_val,     color=PALETTE["lgbm"],     lw=1.0, alpha=0.7, label="Prophet+LGBM (L2)")
        ax0.plot(dates_val, stacked_val, color=PALETTE["ensemble"], lw=1.5, label="OLS-stacked")
        style_ax(ax0, "Ensemble vs Components (Val Set)")
        ax0.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=CARD_BG, edgecolor=MUTED)

        # Weights bar
        labels  = result.get("stack_labels", [])
        weights = result.get("ols_weights", [])
        if labels and weights:
            bars = ax1.bar(labels, weights, color=[PALETTE.get(l, ACCENT) for l in labels], alpha=0.85)
            ax1.bar_label(bars, fmt="%.3f", color=TEXT_COL, fontsize=9)
            style_ax(ax1, "OLS Stacking Weights (Val Set Only)", ylabel="Weight")
            ax1.set_ylim(0, 1)
            ax1.text(0.02, 0.97,
                     f"H09 {'✓ confirmed' if result.get('h09_confirmed') else '✗ not confirmed'}",
                     transform=ax1.transAxes, va="top", fontsize=9,
                     color=TEXT_COL)

        save_fig(fig, "fig07_ensemble.png", FIGURES_DIR)
        logger.info("Saved → figures/fig07_ensemble.png")
    except Exception as e:
        logger.warning("Ensemble figure failed: %s", e)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
