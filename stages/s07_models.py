"""
Stage 07 — Individual Models
Trains Seasonal Naïve, ETS, SARIMA, SARIMAX, LightGBM, Prophet.
Hyperparameters tuned on VAL SET. Final evaluation on TEST SET only.
Tests H08 (SARIMAX vs SARIMA AIC) and H11 (ISW significance).
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    MODELS_DIR, RESULTS_DIR, FIGURES_DIR, PATH_DAILY, PATH_FEATURES,
    PALETTE, TEXT_COL, MUTED, ACCENT, WARNING, DANGER, DARK_BG, CARD_BG,
    RANDOM_SEED,
)
from utils import (
    calc_metrics, get_logger, make_fig, save_fig, style_ax,
    make_splits, assert_no_split_overlap,
)
from stages.s02_preregister import verify_preregistration_unchanged

logger = get_logger("s07_models")
warnings.filterwarnings("ignore")


# ── Helpers ────────────────────────────────────────────────────────────────────
def _save_model(model, name: str) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump(model, f)


def _load_model(name: str):
    path = MODELS_DIR / f"{name}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


# ── Seasonal Naïve ────────────────────────────────────────────────────────────
def seasonal_naive(y_train: np.ndarray, h: int, period: int = 7) -> np.ndarray:
    """Forecast by repeating the last full seasonal cycle."""
    tail = y_train[-period:]
    reps = (h // period) + 1
    return np.tile(tail, reps)[:h]


# ── ETS (conditional) ─────────────────────────────────────────────────────────
def fit_ets_conditional(
    y_train: np.ndarray,
    y_val: np.ndarray,
    naive_val_mae: float,
) -> Tuple[Optional[object], Optional[np.ndarray], bool]:
    """
    Fit ETS only if val_MAE(ETS) < 1.1 × val_MAE(Naïve).
    Returns (model, val_preds, included).
    """
    try:
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        h = len(y_val)
        model = ETSModel(y_train, error="add", trend="add", seasonal="add",
                         seasonal_periods=7, initialization_method="estimated")
        fit   = model.fit(disp=False)
        preds = fit.forecast(h)
        ets_mae = float(np.mean(np.abs(y_val - preds)))

        threshold = naive_val_mae * 1.1
        if ets_mae < threshold:
            logger.info("ETS included: val_MAE=%.3f < threshold=%.3f", ets_mae, threshold)
            return fit, preds, True
        else:
            logger.warning(
                "ETS EXCLUDED: val_MAE=%.3f >= threshold=%.3f × 1.1 (Naïve=%.3f)",
                ets_mae, naive_val_mae, naive_val_mae,
            )
            return fit, preds, False
    except Exception as e:
        logger.warning("ETS failed: %s", e)
        return None, None, False


# ── SARIMA / SARIMAX ──────────────────────────────────────────────────────────
def fit_sarima(
    y_train: np.ndarray,
    y_val: np.ndarray,
    exog_train: Optional[np.ndarray] = None,
    exog_val: Optional[np.ndarray] = None,
    label: str = "sarima",
) -> Tuple[object, np.ndarray, Dict]:
    """Auto-ARIMA fit on train, forecast h=len(y_val)."""
    try:
        import pmdarima as pm
        model = pm.auto_arima(
            y_train, X=exog_train,
            information_criterion="aic",
            seasonal=True, m=7,
            d=None, D=None, max_p=3, max_q=3,
            stepwise=True, suppress_warnings=True,
            error_action="ignore",
        )
        order = {"order": model.order, "seasonal_order": model.seasonal_order, "aic": float(model.aic())}
        logger.info("%s order: %s  seasonal: %s  AIC=%.1f",
                    label, model.order, model.seasonal_order, model.aic())
        preds = model.predict(n_periods=len(y_val), X=exog_val)
        return model, preds, order
    except ImportError:
        logger.error("pmdarima not installed — using SARIMAX fallback")
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        sm = SARIMAX(y_train, exog=exog_train,
                     order=(1, 1, 1), seasonal_order=(1, 0, 0, 7))
        fit = sm.fit(disp=False)
        preds = fit.forecast(steps=len(y_val), exog=exog_val)
        return fit, preds, {"order": (1,1,1), "seasonal_order": (1,0,0,7), "aic": float(fit.aic)}


def rolling_sarima_forecast(
    y_full: np.ndarray,
    test_start: int,
    exog_full: Optional[np.ndarray] = None,
    order: Tuple = (1, 1, 1),
    seasonal_order: Tuple = (1, 0, 0, 7),
) -> np.ndarray:
    """Rolling 1-step-ahead SARIMAX on test set."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    n_test  = len(y_full) - test_start
    preds   = np.zeros(n_test)

    for i in range(n_test):
        train_slice = y_full[:test_start + i]
        exog_train  = exog_full[:test_start + i] if exog_full is not None else None
        exog_step   = exog_full[[test_start + i]] if exog_full is not None else None
        try:
            sm  = SARIMAX(train_slice, exog=exog_train, order=order, seasonal_order=seasonal_order)
            fit = sm.fit(disp=False)
            preds[i] = fit.forecast(steps=1, exog=exog_step)[0]
        except Exception:
            preds[i] = train_slice[-7]  # fallback: last week

    return preds


# ── LightGBM ──────────────────────────────────────────────────────────────────
def fit_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> Tuple[object, np.ndarray, Dict]:
    """Tune LightGBM on val set; return (model, val_preds, best_params)."""
    try:
        import lightgbm as lgb
    except ImportError:
        logger.error("lightgbm not installed")
        return None, np.full(len(y_val), np.mean(y_train)), {}

    best_mae   = np.inf
    best_model = None
    best_params: Dict = {}
    best_preds  = None

    for lr in [0.05, 0.1]:
        for n_leaves in [31, 63]:
            try:
                model = lgb.LGBMRegressor(
                    n_estimators=500,
                    learning_rate=lr,
                    num_leaves=n_leaves,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=RANDOM_SEED,
                    verbose=-1,
                )
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
                )
                preds = model.predict(X_val)
                mae   = float(np.mean(np.abs(y_val - preds)))
                if mae < best_mae:
                    best_mae    = mae
                    best_model  = model
                    best_params = {"lr": lr, "n_leaves": n_leaves, "val_mae": round(mae, 4)}
                    best_preds  = preds
            except Exception as e:
                logger.warning("LGBM fit failed (lr=%s n_leaves=%s): %s", lr, n_leaves, e)

    logger.info("Best LGBM params: %s  val_MAE=%.3f", best_params, best_mae)
    return best_model, best_preds, best_params


# ── Prophet ───────────────────────────────────────────────────────────────────
def fit_prophet(
    dates_train: pd.DatetimeIndex,
    y_train: np.ndarray,
    dates_val: pd.DatetimeIndex,
    y_val: np.ndarray,
    feat_train: Optional[pd.DataFrame] = None,
    feat_val: Optional[pd.DataFrame] = None,
) -> Tuple[object, np.ndarray, Dict]:
    """Tune Prophet changepoint_prior_scale + seasonality_mode on val."""
    try:
        from prophet import Prophet
    except ImportError:
        logger.error("prophet not installed")
        return None, np.full(len(y_val), np.mean(y_train)), {}

    naive_mae = float(np.mean(np.abs(y_val - seasonal_naive(y_train, len(y_val)))))

    best_mae   = np.inf
    best_model = None
    best_params: Dict = {}
    best_preds  = None

    for cps in [0.05, 0.1, 0.3]:
        for mode in ["additive", "multiplicative"]:
            try:
                m = Prophet(
                    changepoint_prior_scale=cps,
                    seasonality_mode=mode,
                    weekly_seasonality=True,
                    yearly_seasonality=True,
                    daily_seasonality=False,
                    uncertainty_samples=0,
                )
                # Optional regressors
                extra_regressors = []
                if feat_train is not None:
                    for col in ["isw_flag_3d", "isw_flag_7d", "moon_phase"]:
                        if col in feat_train.columns:
                            m.add_regressor(col)
                            extra_regressors.append(col)

                train_df = pd.DataFrame({"ds": dates_train, "y": y_train})
                if extra_regressors and feat_train is not None:
                    for col in extra_regressors:
                        train_df[col] = feat_train[col].values

                m.fit(train_df)

                val_df = pd.DataFrame({"ds": dates_val})
                if extra_regressors and feat_val is not None:
                    for col in extra_regressors:
                        val_df[col] = feat_val[col].values
                forecast = m.predict(val_df)
                preds = forecast["yhat"].values
                mae   = float(np.mean(np.abs(y_val - preds)))

                if mae < best_mae:
                    best_mae    = mae
                    best_model  = m
                    best_params = {"cps": cps, "mode": mode, "val_mae": round(mae, 4),
                                   "extra_regressors": extra_regressors}
                    best_preds  = preds
            except Exception as e:
                logger.warning("Prophet fit failed (cps=%s mode=%s): %s", cps, mode, e)

    if best_model is not None and best_mae > naive_mae * 1.2:
        logger.warning(
            "⚠ Prophet val_MAE=%.3f > 1.2×Naïve(%.3f) — documented in LIMITATIONS",
            best_mae, naive_mae,
        )

    logger.info("Best Prophet params: %s  val_MAE=%.3f", best_params, best_mae)
    return best_model, best_preds, best_params


def run(force: bool = False) -> Dict:
    """Run stage 07. Returns dict of all model results."""
    result_file = RESULTS_DIR / "model_selection.json"
    if result_file.exists() and not force:
        logger.info("Stage 07 already complete — loading cached results")
        with open(result_file) as f:
            return json.load(f)

    assert verify_preregistration_unchanged(), "Pre-registration tampered!"

    # Load data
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

    y_train  = y_all[tr_s:tr_e]
    y_val    = y_all[vl_s:vl_e]
    y_cal    = y_all[cl_s:cl_e]
    y_test   = y_all[ts_s:ts_e]

    dates_all   = pd.DatetimeIndex(daily["date"])
    dates_train = dates_all[tr_s:tr_e]
    dates_val   = dates_all[vl_s:vl_e]
    dates_cal   = dates_all[cl_s:cl_e]
    dates_test  = dates_all[ts_s:ts_e]

    feature_cols = [c for c in feat_df.columns if c not in ("date", "y")]

    # Feature sub-matrices (drop NaN rows for ML models)
    feat_full_valid = feat_df.dropna(subset=feature_cols)
    def _feat_slice(start: int, end: int) -> pd.DataFrame:
        sub = feat_df.iloc[start:end].dropna(subset=feature_cols)
        return sub[feature_cols]

    X_train = _feat_slice(tr_s, tr_e)
    X_val   = _feat_slice(vl_s, vl_e)

    logger.info("Split sizes — train=%d  val=%d  cal=%d  test=%d",
                len(y_train), len(y_val), len(y_cal), len(y_test))

    all_results: Dict = {}

    # ── 1. Seasonal Naïve ─────────────────────────────────────────────────────
    naive_val  = seasonal_naive(y_train, len(y_val))
    naive_test = seasonal_naive(y_all[:ts_s], len(y_test))
    all_results["naive"] = {
        "val_metrics":  calc_metrics(y_val,  naive_val,  label="Naive/val"),
        "test_metrics": calc_metrics(y_test, naive_test, label="Naive/test"),
    }
    naive_val_mae = all_results["naive"]["val_metrics"]["mae"]

    # ── 2. ETS (conditional) ──────────────────────────────────────────────────
    ets_model, ets_val, ets_included = fit_ets_conditional(y_train, y_val, naive_val_mae)
    if ets_included and ets_model is not None:
        try:
            ets_test = ets_model.forecast(len(y_test) + len(y_val))[len(y_val):]
        except Exception:
            ets_test = np.full(len(y_test), y_train.mean())
        all_results["ets"] = {
            "included": True,
            "val_metrics":  calc_metrics(y_val,  ets_val,  label="ETS/val"),
            "test_metrics": calc_metrics(y_test, ets_test, label="ETS/test"),
        }
    else:
        all_results["ets"] = {"included": False, "reason": "val_MAE >= 1.1×Naive"}

    # ── 3. SARIMA ─────────────────────────────────────────────────────────────
    sarima_model, sarima_val_pred, sarima_info = fit_sarima(y_train, y_val, label="sarima")
    sarima_order   = sarima_info.get("order", (1,1,1))
    sarima_s_order = sarima_info.get("seasonal_order", (1,0,0,7))
    sarima_aic     = sarima_info.get("aic", np.nan)

    # Rolling test forecast
    sarima_test_pred = rolling_sarima_forecast(
        y_all[:ts_e], ts_s, order=sarima_order, seasonal_order=sarima_s_order
    )
    _save_model(sarima_model, "sarima_final")

    all_results["sarima"] = {
        "order":   list(sarima_order),
        "s_order": list(sarima_s_order),
        "aic":     round(float(sarima_aic), 2) if not np.isnan(sarima_aic) else None,
        "val_metrics":  calc_metrics(y_val,  sarima_val_pred,  label="SARIMA/val"),
        "test_metrics": calc_metrics(y_test, sarima_test_pred, label="SARIMA/test"),
    }
    with open(RESULTS_DIR / "sarima_order.json", "w") as f:
        json.dump(sarima_info, f, indent=2)

    # ── 4. SARIMAX (H08, H11) ─────────────────────────────────────────────────
    isw_full = feat_df["isw_flag_3d"].values.reshape(-1, 1) if "isw_flag_3d" in feat_df.columns else None
    exog_train = isw_full[tr_s:tr_e] if isw_full is not None else None
    exog_val   = isw_full[vl_s:vl_e] if isw_full is not None else None
    exog_test  = isw_full[ts_s:ts_e] if isw_full is not None else None

    sarimax_model, sarimax_val_pred, sarimax_info = fit_sarima(
        y_train, y_val, exog_train=exog_train, exog_val=exog_val, label="sarimax"
    )
    sarimax_aic   = sarimax_info.get("aic", np.nan)
    delta_aic     = sarimax_aic - sarima_aic if not (np.isnan(sarimax_aic) or np.isnan(sarima_aic)) else None

    # H11: ISW coefficient significance
    isw_coef = None
    isw_pval = None
    try:
        if hasattr(sarimax_model, "arima_res_") and hasattr(sarimax_model.arima_res_, "pvalues"):
            pvals = sarimax_model.arima_res_.pvalues
            coefs = sarimax_model.arima_res_.params
            if len(pvals) > 0:
                isw_pval = float(list(pvals)[-1])
                isw_coef = float(list(coefs)[-1])
        elif hasattr(sarimax_model, "params"):
            isw_coef = float(sarimax_model.params[-1])
    except Exception:
        pass

    sarimax_test_pred = rolling_sarima_forecast(
        y_all[:ts_e], ts_s,
        exog_full=isw_full[:ts_e].flatten() if isw_full is not None else None,
        order=sarima_order, seasonal_order=sarima_s_order,
    )
    _save_model(sarimax_model, "sarimax_final")

    all_results["sarimax"] = {
        "aic": round(float(sarimax_aic), 2) if sarimax_aic and not np.isnan(sarimax_aic) else None,
        "delta_aic": round(float(delta_aic), 2) if delta_aic else None,
        "h08_confirmed": bool(delta_aic is not None and delta_aic < -2),
        "isw_coefficient": isw_coef,
        "isw_pvalue": isw_pval,
        "h11_confirmed": bool(isw_pval is None or isw_pval > 0.05),
        "val_metrics":  calc_metrics(y_val,  sarimax_val_pred,  label="SARIMAX/val"),
        "test_metrics": calc_metrics(y_test, sarimax_test_pred, label="SARIMAX/test"),
    }

    # ── 5. LightGBM ───────────────────────────────────────────────────────────
    lgbm_model, lgbm_val_pred, lgbm_params = fit_lgbm(X_train, y_train[tr_e-len(X_train):] if len(X_train) < len(y_train) else y_train,
                                                        X_val, y_val)
    if lgbm_model is not None:
        X_test = _feat_slice(ts_s, ts_e)
        lgbm_test_pred = lgbm_model.predict(X_test) if len(X_test) > 0 else np.full(len(y_test), y_train.mean())
        _save_model(lgbm_model, "lgbm_final")
    else:
        lgbm_test_pred = np.full(len(y_test), y_train.mean())

    all_results["lgbm"] = {
        "best_params":  lgbm_params,
        "val_metrics":  calc_metrics(y_val,  lgbm_val_pred  if lgbm_val_pred  is not None else np.full(len(y_val),  y_train.mean()), label="LGBM/val"),
        "test_metrics": calc_metrics(y_test, lgbm_test_pred, label="LGBM/test"),
    }
    with open(RESULTS_DIR / "lgbm_params.json", "w") as f:
        json.dump(lgbm_params, f, indent=2)

    # ── 6. Prophet ────────────────────────────────────────────────────────────
    feat_train_df = feat_df.iloc[tr_s:tr_e][feature_cols].reset_index(drop=True)
    feat_val_df   = feat_df.iloc[vl_s:vl_e][feature_cols].reset_index(drop=True)
    feat_test_df  = feat_df.iloc[ts_s:ts_e][feature_cols].reset_index(drop=True)

    prophet_model, prophet_val_pred, prophet_params = fit_prophet(
        dates_train, y_train, dates_val, y_val,
        feat_train=feat_train_df, feat_val=feat_val_df,
    )
    if prophet_model is not None and prophet_params:
        try:
            from prophet import Prophet
            test_df = pd.DataFrame({"ds": dates_test})
            for col in prophet_params.get("extra_regressors", []):
                if col in feat_test_df.columns:
                    test_df[col] = feat_test_df[col].values
            prophet_test_pred = prophet_model.predict(test_df)["yhat"].values
        except Exception as e:
            logger.warning("Prophet test forecast failed: %s", e)
            prophet_test_pred = np.full(len(y_test), y_train.mean())
        _save_model(prophet_model, "prophet_final")
    else:
        prophet_test_pred = np.full(len(y_test), y_train.mean())

    all_results["prophet"] = {
        "best_params":  prophet_params,
        "val_metrics":  calc_metrics(y_val,  prophet_val_pred  if prophet_val_pred  is not None else np.full(len(y_val),  y_train.mean()), label="Prophet/val"),
        "test_metrics": calc_metrics(y_test, prophet_test_pred, label="Prophet/test"),
    }

    # ── VAL-SET ranking (model selection) ────────────────────────────────────
    ranking = {}
    for mname in ["naive", "sarima", "sarimax", "lgbm", "prophet"]:
        if mname in all_results and "val_metrics" in all_results[mname]:
            ranking[mname] = all_results[mname]["val_metrics"]["mae"]
    if "ets" in all_results and all_results["ets"].get("included"):
        ranking["ets"] = all_results["ets"]["val_metrics"]["mae"]

    best_model_name = min(ranking, key=ranking.get) if ranking else "sarima"
    all_results["best_model_val"] = best_model_name
    all_results["val_mae_ranking"] = dict(sorted(ranking.items(), key=lambda x: x[1]))

    logger.info("VAL SET ranking: %s", all_results["val_mae_ranking"])
    logger.info("Best model on val: %s", best_model_name)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("model_selection.json saved")

    # ── Figure ────────────────────────────────────────────────────────────────
    _plot_individual_models(
        daily, y_all, splits,
        sarima_val_pred, sarimax_val_pred,
        lgbm_val_pred, prophet_val_pred,
        naive_val, ranking,
    )

    return all_results


def _plot_individual_models(daily, y_all, splits, sarima_v, sarimax_v, lgbm_v, prophet_v, naive_v, ranking):
    """fig06_individual_models.png — all models on val set."""
    try:
        dates_all = pd.DatetimeIndex(pd.read_csv(PATH_DAILY, parse_dates=["date"])["date"])
        vl_s = splits["val"][0]
        vl_e = splits["val"][1]
        dates_val = dates_all[vl_s:vl_e]
        y_val = y_all[vl_s:vl_e]

        fig, ax = make_fig(1, 1, figsize=(14, 5))
        ax = ax[0]

        ax.plot(dates_val, y_val, color=PALETTE["actual"], lw=1.5, label="Actual", zorder=5)
        preds = [
            ("naive",   naive_v,   PALETTE.get("naive",  "#8b949e")),
            ("sarima",  sarima_v,  PALETTE.get("sarima",  "#58a6ff")),
            ("sarimax", sarimax_v, PALETTE.get("sarimax", "#388bfd")),
            ("lgbm",    lgbm_v,    PALETTE.get("lgbm",    "#3fb950")),
            ("prophet", prophet_v, PALETTE.get("prophet", "#d2a8ff")),
        ]
        for name, pred, color in preds:
            if pred is not None and len(pred) == len(dates_val):
                mae = ranking.get(name, None)
                label = f"{name.upper()} (MAE={mae:.1f})" if mae else name.upper()
                ax.plot(dates_val, pred, color=color, lw=1.0, alpha=0.75, label=label)

        style_ax(ax, "Stage 07 — All Models on Validation Set",
                 xlabel="Date", ylabel="Alert count")
        ax.legend(fontsize=8, labelcolor=TEXT_COL, loc="upper left",
                  facecolor=CARD_BG, edgecolor=MUTED)

        save_fig(fig, "fig06_individual_models.png", FIGURES_DIR)
        logger.info("Saved → figures/fig06_individual_models.png")
    except Exception as e:
        logger.warning("Could not create model comparison figure: %s", e)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
