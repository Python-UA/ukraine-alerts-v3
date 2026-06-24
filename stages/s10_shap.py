"""
Stage 10 — SHAP Feature Importance
TreeExplainer on LightGBM; global importance, temporal rolling SHAP,
dependency plots, ISW comparison with SARIMAX p-value.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    MODELS_DIR, RESULTS_DIR, FIGURES_DIR, PATH_FEATURES,
    PALETTE, TEXT_COL, MUTED, ACCENT, WARNING, DANGER,
    DARK_BG, CARD_BG, GRID_COL,
)
from utils import get_logger, make_fig, save_fig, style_ax, make_splits, assert_no_split_overlap
from stages.s02_preregister import verify_preregistration_unchanged

logger = get_logger("s10_shap")
warnings.filterwarnings("ignore")


def _load_model(name: str):
    path = MODELS_DIR / f"{name}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def compute_shap_values(
    lgbm_model,
    X: pd.DataFrame,
    max_rows: int = 2000,
) -> Optional[np.ndarray]:
    """Compute SHAP values using TreeExplainer."""
    try:
        import shap
        X_sample = X.iloc[:max_rows] if len(X) > max_rows else X
        explainer = shap.TreeExplainer(lgbm_model)
        shap_vals = explainer.shap_values(X_sample)
        return shap_vals, X_sample
    except ImportError:
        logger.error("shap not installed — run: pip install shap")
        return None, None
    except Exception as e:
        logger.error("SHAP computation failed: %s", e)
        return None, None


def run(force: bool = False) -> Dict:
    result_file = RESULTS_DIR / "shap_importance.json"
    if result_file.exists() and not force:
        logger.info("Stage 10 already complete")
        with open(result_file) as f:
            return json.load(f)

    assert verify_preregistration_unchanged(), "Pre-registration tampered!"

    lgbm_model = _load_model("lgbm_final")
    if lgbm_model is None:
        logger.warning("LightGBM model not found — Stage 07 must run first")
        return {"error": "lgbm_final.pkl not found"}

    feat_df = pd.read_csv(PATH_FEATURES, parse_dates=["date"])
    feat_df = feat_df.sort_values("date").reset_index(drop=True)
    feature_cols = [c for c in feat_df.columns if c not in ("date", "y")]

    splits = make_splits(len(feat_df))
    assert_no_split_overlap(splits)
    tr_s, tr_e = splits["train"]

    X_train = feat_df.iloc[tr_s:tr_e][feature_cols].dropna()

    # SHAP values
    shap_vals, X_sample = compute_shap_values(lgbm_model, X_train)

    if shap_vals is None:
        # Fallback: use feature importance from model directly
        logger.warning("Falling back to LightGBM native importance")
        try:
            importance = dict(zip(
                feature_cols,
                lgbm_model.feature_importances_.tolist()
            ))
            top_features = sorted(importance.items(), key=lambda x: -x[1])[:15]
            result = {
                "method": "lgbm_native_importance",
                "top_features": [{"feature": k, "importance": float(v)} for k, v in top_features],
                "shap_available": False,
            }
        except Exception as e:
            result = {"error": str(e), "shap_available": False}
        with open(result_file, "w") as f:
            json.dump(result, f, indent=2)
        return result

    # Global mean |SHAP|
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    importance_dict = dict(zip(feature_cols[:len(mean_abs_shap)], mean_abs_shap.tolist()))
    sorted_feats = sorted(importance_dict.items(), key=lambda x: -x[1])
    top_features = sorted_feats[:15]

    logger.info("Top SHAP features: %s", [f[0] for f in top_features[:5]])

    # Auto-interpret features with mean|SHAP| > 0.5
    high_shap = [f for f, v in sorted_feats if v > 0.5]
    if high_shap:
        logger.info("High-SHAP features (>0.5): %s", high_shap)

    # Compare ISW SHAP vs SARIMAX p-value
    isw_shap = importance_dict.get("isw_flag_3d", 0)
    sarimax_pval = None
    try:
        with open(RESULTS_DIR / "model_selection.json") as f:
            ms = json.load(f)
        sarimax_pval = ms.get("sarimax", {}).get("isw_pvalue")
    except Exception:
        pass

    # VIF cross-reference
    vif_data = {}
    try:
        with open(RESULTS_DIR / "vif_analysis.json") as f:
            vif_data = json.load(f)
    except Exception:
        pass

    result = {
        "method": "shap_tree_explainer",
        "n_samples": len(X_sample),
        "top_features": [
            {
                "feature": k,
                "mean_abs_shap": round(float(v), 6),
                "vif": vif_data.get(k),
            }
            for k, v in top_features
        ],
        "isw_flag_3d_shap": round(float(isw_shap), 6),
        "sarimax_isw_pvalue": sarimax_pval,
        "isw_consistency": (
            "consistent" if (isw_shap > 0.1) == (sarimax_pval is not None and sarimax_pval < 0.05)
            else "inconsistent — requires investigation"
        ),
        "high_shap_features": high_shap,
        "shap_available": True,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2)

    # Figure
    _plot_shap(shap_vals, X_sample, feature_cols, top_features, vif_data, result)

    return result


def _plot_shap(shap_vals, X_sample, feature_cols, top_features, vif_data, result):
    try:
        import matplotlib.pyplot as plt

        fig, axes = make_fig(1, 2, figsize=(15, 7), title="Stage 10 — SHAP Feature Importance")
        ax0, ax1 = axes

        # Global bar chart
        names   = [f[0] for f in top_features[:12]]
        values  = [f[1] for f in top_features[:12]]
        colors  = [WARNING if "isw" in n or "lag" in n else ACCENT for n in names]
        y_pos   = range(len(names))

        ax0.barh(y_pos, values[::-1], color=colors[::-1], alpha=0.85)
        ax0.set_yticks(list(y_pos))
        ax0.set_yticklabels(names[::-1], color=TEXT_COL, fontsize=9)
        style_ax(ax0, "Global Mean |SHAP| (Top 12 Features)", xlabel="Mean |SHAP value|")

        # SHAP scatter for top feature
        if len(top_features) > 0 and X_sample is not None:
            top_feat = top_features[0][0]
            feat_idx = list(feature_cols).index(top_feat) if top_feat in feature_cols else 0
            if feat_idx < shap_vals.shape[1] and top_feat in X_sample.columns:
                feat_vals  = X_sample[top_feat].values
                shap_vals_ = shap_vals[:, feat_idx]

                sc = ax1.scatter(feat_vals, shap_vals_,
                                  c=feat_vals, cmap="coolwarm",
                                  alpha=0.5, s=15)
                ax1.axhline(0, color=MUTED, lw=0.8, ls="--")
                style_ax(ax1, f"SHAP Dependency: {top_feat}",
                          xlabel=top_feat, ylabel="SHAP value")
                fig.colorbar(sc, ax=ax1, fraction=0.03).ax.tick_params(labelcolor=MUTED)

            # ISW/SARIMAX comparison annotation
            isw_shap = result.get("isw_flag_3d_shap", 0)
            isw_pval = result.get("sarimax_isw_pvalue")
            txt = (
                f"ISW mean|SHAP| = {isw_shap:.4f}\n"
                f"SARIMAX ISW p  = {isw_pval:.4f}\n"
                f"Consistency:   {result.get('isw_consistency', '?')}"
                if isw_pval else
                f"ISW mean|SHAP| = {isw_shap:.4f}\nSARIMAX ISW p = N/A"
            )
            ax1.text(0.02, 0.97, txt, transform=ax1.transAxes, va="top",
                     fontsize=8, color=TEXT_COL,
                     bbox=dict(facecolor=CARD_BG, alpha=0.75, edgecolor="none"))

        save_fig(fig, "fig09_shap.png", FIGURES_DIR)
        logger.info("Saved → figures/fig09_shap.png")
    except Exception as e:
        logger.warning("SHAP figure failed: %s", e)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--force", action="store_true")
    run(force=p.parse_args().force)
