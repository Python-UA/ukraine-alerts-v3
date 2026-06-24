"""
Stage 12 — Final Report Generation
Produces:
  - fig11_summary.png  (MAE bar + best forecast + SHAP top-10 + H01-H11 table)
  - reports/LIMITATIONS.md
  - reports/model_card.md
  - reports/summary_metrics.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    RESULTS_DIR, FIGURES_DIR, REPORTS_DIR,
    PATH_DAILY, PATH_FEATURES,
    PALETTE, TEXT_COL, MUTED, ACCENT, WARNING, DANGER,
    DARK_BG, CARD_BG, GRID_COL,
)
from utils import get_logger, make_fig, save_fig, style_ax, make_splits
from stages.s02_preregister import verify_preregistration_unchanged
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

logger = get_logger("s12_report")


# ── Load all stage results ─────────────────────────────────────────────────────
def _load_json(path: Path) -> Dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def load_all_results() -> Dict:
    return {
        "h01":       _load_json(RESULTS_DIR / "h01_shapiro.json"),
        "h02":       _load_json(RESULTS_DIR / "h02_frontline.json"),
        "h03":       _load_json(RESULTS_DIR / "h03_hourly.json"),
        "h04":       _load_json(RESULTS_DIR / "h04_moran.json"),
        "h05":       _load_json(RESULTS_DIR / "h05_stationarity.json"),
        "h06":       _load_json(RESULTS_DIR / "h06_clusters.json"),
        "h07":       _load_json(RESULTS_DIR / "h07_granger.json"),
        "models":    _load_json(RESULTS_DIR / "model_selection.json"),
        "ensemble":  _load_json(RESULTS_DIR / "ensemble_weights.json"),
        "conformal": _load_json(RESULTS_DIR / "h10_conformal.json"),
        "shap":      _load_json(RESULTS_DIR / "shap_importance.json"),
        "chronos":   _load_json(RESULTS_DIR / "chronos_benchmark.json"),
        "integrity": _load_json(RESULTS_DIR / "integrity_report.json"),
    }


# ── Summary metrics CSV ────────────────────────────────────────────────────────
def build_summary_metrics_csv(results: Dict) -> pd.DataFrame:
    """Compile all model × metric into a single DataFrame."""
    rows = []
    models_data = results.get("models", {})

    for mname in ["naive", "ets", "sarima", "sarimax", "lgbm", "prophet"]:
        mdata = models_data.get(mname, {})
        if not mdata:
            continue
        for split_key in ["val_metrics", "test_metrics"]:
            m = mdata.get(split_key, {})
            if not m:
                continue
            split = split_key.replace("_metrics", "")
            rows.append({
                "model": mname,
                "split": split,
                "MAE":             round(m.get("mae",   np.nan), 4),
                "RMSE":            round(m.get("rmse",  np.nan), 4),
                "MAPE":            round(m.get("mape",  np.nan), 2),
                "coverage":        round(m.get("coverage", np.nan), 4),
                "interval_width":  round(m.get("interval_width", np.nan), 4),
            })

    # Ensemble
    ens = results.get("ensemble", {})
    ens_m = ens.get("test_metrics", {})
    if ens_m:
        rows.append({
            "model": "ensemble",
            "split": "test",
            "MAE":   round(ens_m.get("mae",  np.nan), 4),
            "RMSE":  round(ens_m.get("rmse", np.nan), 4),
            "MAPE":  round(ens_m.get("mape", np.nan), 2),
            "coverage": np.nan,
            "interval_width": np.nan,
        })

    # Conformal
    conf_m = results.get("conformal", {}).get("global_metrics", {})
    if conf_m:
        rows.append({
            "model": "ensemble+conformal",
            "split": "test",
            "MAE":            round(conf_m.get("mae",   np.nan), 4),
            "RMSE":           round(conf_m.get("rmse",  np.nan), 4),
            "MAPE":           round(conf_m.get("mape",  np.nan), 2),
            "coverage":       round(conf_m.get("coverage", np.nan), 4),
            "interval_width": round(conf_m.get("interval_width", np.nan), 4),
        })

    # Chronos
    chr_m = results.get("chronos", {}).get("metrics", {})
    if chr_m:
        method = results["chronos"].get("method", "chronos")
        rows.append({
            "model": method,
            "split": "test",
            "MAE":  round(chr_m.get("mae",  np.nan), 4),
            "RMSE": round(chr_m.get("rmse", np.nan), 4),
            "MAPE": round(chr_m.get("mape", np.nan), 2),
            "coverage": np.nan,
            "interval_width": np.nan,
        })

    df = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS_DIR / "summary_metrics.csv", index=False)
    logger.info("summary_metrics.csv saved (%d rows)", len(df))
    return df


# ── Pre-registration outcomes table ───────────────────────────────────────────
def build_prereg_table(results: Dict) -> List[Dict]:
    """Build H01–H11 outcomes for display."""
    h01 = results.get("h01", {})
    h02 = results.get("h02", {})
    h03 = results.get("h03", {})
    h04 = results.get("h04", {})
    h05 = results.get("h05", {})
    h06 = results.get("h06", {})
    h07 = results.get("h07", {})
    ms  = results.get("models", {})
    ens = results.get("ensemble", {})
    cf  = results.get("conformal", {})

    def _fmt(val) -> str:
        if val is None: return "N/A"
        if isinstance(val, float): return f"{val:.4f}"
        return str(val)

    table = [
        {
            "id": "H01", "short": "Non-normal durations",
            "expected": "W < 0.90, p < 0.05",
            "observed": f"W={_fmt(h01.get('W'))}  p={_fmt(h01.get('p'))}",
            "confirmed": h01.get("normality_rejected"),
        },
        {
            "id": "H02", "short": "Frontline correlation",
            "expected": "r < -0.50",
            "observed": f"r={_fmt(h02.get('r'))}  p={_fmt(h02.get('p'))}",
            "confirmed": h02.get("significance") and h02.get("direction_confirmed"),
        },
        {
            "id": "H03", "short": "Hourly non-uniform",
            "expected": "χ² large, p < 0.001",
            "observed": f"χ²={_fmt(h03.get('chi2'))}  p={_fmt(h03.get('p'))}",
            "confirmed": h03.get("non_uniform_confirmed"),
        },
        {
            "id": "H04", "short": "Moran's I > 0.50",
            "expected": "I > 0.50, p < 0.01",
            "observed": f"I={_fmt(h04.get('I'))}  p={_fmt(h04.get('p_sim'))}",
            "confirmed": h04.get("h04_confirmed"),
        },
        {
            "id": "H05", "short": "Trend-stationary",
            "expected": "ADF + KPSS both reject",
            "observed": h05.get("interpretation", "N/A"),
            "confirmed": h05.get("h05_confirmed"),
        },
        {
            "id": "H06", "short": "Ward k=4 optimal",
            "expected": "k=4, silhouette > 0.30",
            "observed": f"k={h06.get('optimal_k')}  sil={_fmt(h06.get('optimal_silhouette'))}",
            "confirmed": h06.get("h06_confirmed"),
        },
        {
            "id": "H07", "short": "Granger front→west",
            "expected": "p < 0.05",
            "observed": f"p={_fmt(h07.get('frontline_to_western_p'))}",
            "confirmed": h07.get("h07_confirmed"),
        },
        {
            "id": "H08", "short": "SARIMAX < SARIMA AIC",
            "expected": "ΔAIC < -2",
            "observed": f"ΔAIC={_fmt(ms.get('sarimax', {}).get('delta_aic'))}",
            "confirmed": ms.get("sarimax", {}).get("h08_confirmed"),
        },
        {
            "id": "H09", "short": "Ensemble MAE < 0.95× best",
            "expected": "confirmed",
            "observed": f"ens_MAE={_fmt(ens.get('ensemble_val_mae'))}",
            "confirmed": ens.get("h09_confirmed"),
        },
        {
            "id": "H10", "short": "Conformal ≥ 95% coverage",
            "expected": "coverage ∈ [0.94, 0.97]",
            "observed": f"coverage={_fmt(cf.get('global_metrics', {}).get('coverage'))}",
            "confirmed": cf.get("h10_confirmed"),
        },
        {
            "id": "H11", "short": "ISW p > 0.05 (exploratory)",
            "expected": "p > 0.05",
            "observed": f"p={_fmt(ms.get('sarimax', {}).get('isw_pvalue'))}",
            "confirmed": ms.get("sarimax", {}).get("h11_confirmed"),
        },
    ]
    return table


# ── Fig 11: Summary figure ─────────────────────────────────────────────────────
def plot_summary(results: Dict, metrics_df: pd.DataFrame, prereg_table: List[Dict]) -> None:
    """fig11_summary.png — 4-panel summary."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(18, 14), facecolor=DARK_BG)
    fig.suptitle("Ukraine Air-Raid Alert Pipeline v2 — Final Summary",
                 color=TEXT_COL, fontsize=14, fontweight="bold", y=0.99)

    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35,
                           left=0.07, right=0.97, top=0.95, bottom=0.05)
    ax_mae  = fig.add_subplot(gs[0, 0])
    ax_fc   = fig.add_subplot(gs[0, 1])
    ax_shap = fig.add_subplot(gs[1, 0])
    ax_preg = fig.add_subplot(gs[1, 1])

    # ── Panel 0: MAE bar chart (test set) ─────────────────────────────────────
    test_df = metrics_df[metrics_df["split"] == "test"].dropna(subset=["MAE"])
    if not test_df.empty:
        test_sorted = test_df.sort_values("MAE")
        colors_bar = [
            ACCENT if m in ("ensemble", "ensemble+conformal") else MUTED
            for m in test_sorted["model"]
        ]
        bars = ax_mae.barh(test_sorted["model"], test_sorted["MAE"],
                           color=colors_bar, alpha=0.85)
        ax_mae.bar_label(bars, fmt="%.2f", color=TEXT_COL, fontsize=8, padding=3)
        style_ax(ax_mae, "Test Set MAE (all models)", xlabel="MAE")
    else:
        ax_mae.text(0.5, 0.5, "No test metrics available",
                    transform=ax_mae.transAxes, ha="center", color=MUTED)
        style_ax(ax_mae, "Test Set MAE")

    # ── Panel 1: Best model forecast + conformal bands ─────────────────────────
    try:
        daily    = pd.read_csv(PATH_DAILY, parse_dates=["date"])
        daily    = daily.sort_values("date").reset_index(drop=True)
        if hasattr(daily["date"].dtype, "tz") and daily["date"].dtype.tz is not None:
            daily["date"] = daily["date"].dt.tz_localize(None)
        y_all  = daily["alerts_count"].values.astype(float)
        splits = make_splits(len(y_all))
        ts_s, ts_e = splits["test"]
        dates_test  = pd.DatetimeIndex(daily["date"].iloc[ts_s:ts_e])
        y_test      = y_all[ts_s:ts_e]

        # Load ensemble test preds
        ens_test = np.load(RESULTS_DIR / "ens_test_preds.npy") if (RESULTS_DIR / "ens_test_preds.npy").exists() else np.full(len(y_test), y_test.mean())
        q95      = results.get("conformal", {}).get("global_q95", 0)

        lo = ens_test - q95
        hi = ens_test + q95

        ax_fc.fill_between(dates_test, lo, hi, alpha=0.2, color=PALETTE.get("ci_lo","#1f4068"),
                           label=f"95% CI (±{q95:.1f})")
        ax_fc.plot(dates_test, y_test,   color=PALETTE["actual"],   lw=1.5, label="Actual")
        ax_fc.plot(dates_test, ens_test, color=PALETTE["ensemble"], lw=1.2, label="Ensemble")
        style_ax(ax_fc, "Best Model — Test Set Forecast + Conformal CI",
                 xlabel="Date", ylabel="Alert count")
        ax_fc.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=CARD_BG, edgecolor=MUTED)
    except Exception as e:
        logger.warning("Forecast panel failed: %s", e)
        ax_fc.text(0.5, 0.5, f"Forecast plot error:\n{e}", transform=ax_fc.transAxes,
                   ha="center", color=MUTED, fontsize=8)
        style_ax(ax_fc, "Forecast Panel")

    # ── Panel 2: SHAP top-10 ──────────────────────────────────────────────────
    shap_data = results.get("shap", {})
    top_feats = shap_data.get("top_features", [])
    if top_feats:
        top10 = top_feats[:10]
        names_s  = [f["feature"] for f in top10]
        vals_s   = [f["mean_abs_shap"] for f in top10]
        colors_s = [WARNING if "isw" in n or "flag" in n else ACCENT for n in names_s]
        y_pos_s  = range(len(names_s))
        ax_shap.barh(y_pos_s, vals_s[::-1], color=colors_s[::-1], alpha=0.85)
        ax_shap.set_yticks(list(y_pos_s))
        ax_shap.set_yticklabels(names_s[::-1], color=TEXT_COL, fontsize=8)
        style_ax(ax_shap, "SHAP Top-10 Features", xlabel="Mean |SHAP|")

        # ISW annotation
        isw_shap = shap_data.get("isw_flag_3d_shap", 0)
        ax_shap.text(0.98, 0.02,
                     f"ISW SHAP={isw_shap:.4f}\nconsistency: {shap_data.get('isw_consistency','?')}",
                     transform=ax_shap.transAxes, ha="right", va="bottom",
                     fontsize=7.5, color=TEXT_COL,
                     bbox=dict(facecolor=CARD_BG, alpha=0.7, edgecolor="none"))
    else:
        ax_shap.text(0.5, 0.5, "SHAP not available\n(run Stage 10)",
                     transform=ax_shap.transAxes, ha="center", color=MUTED)
        style_ax(ax_shap, "SHAP Top-10 Features")

    # ── Panel 3: Pre-registration outcomes table ───────────────────────────────
    ax_preg.axis("off")
    if prereg_table:
        col_labels = ["H", "Statement", "Expected", "Observed", "✓?"]
        cell_data  = [
            [row["id"], row["short"][:28], row["expected"][:22],
             row["observed"][:22],
             "✓" if row.get("confirmed") else ("?" if row.get("confirmed") is None else "✗")]
            for row in prereg_table
        ]
        tbl = ax_preg.table(
            cellText=cell_data,
            colLabels=col_labels,
            loc="center",
            cellLoc="left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)
        tbl.scale(1.0, 1.5)

        # Color rows: green=confirmed, yellow=unexpected, grey=N/A
        for (row_idx, col_idx), cell in tbl.get_celld().items():
            cell.set_facecolor(CARD_BG)
            cell.set_text_props(color=TEXT_COL)
            cell.set_edgecolor(GRID_COL)
            if row_idx == 0:
                cell.set_facecolor(GRID_COL)
                cell.set_text_props(color=TEXT_COL, fontweight="bold")
            elif row_idx > 0:
                confirmed = prereg_table[row_idx - 1].get("confirmed")
                if confirmed is True:
                    cell.set_facecolor("#1a3a1a")  # dark green
                elif confirmed is False:
                    cell.set_facecolor("#3a1a1a")  # dark red → unexpected
                else:
                    cell.set_facecolor(CARD_BG)

        ax_preg.set_title("Pre-Registration Outcomes (H01–H11)",
                          color=TEXT_COL, fontsize=10, fontweight="bold", pad=8)

    save_fig(fig, "fig11_summary.png", FIGURES_DIR)
    logger.info("Saved → figures/fig11_summary.png")


# ── LIMITATIONS.md ─────────────────────────────────────────────────────────────
LIMITATIONS_CONTENT = """\
# LIMITATIONS — Ukraine Air-Raid Alert Pipeline v2

**Document version**: 2.0  
**Status**: Auto-generated by Stage 12

---

## 1. Occupied Territory Data Dropout

Luhanska oblast has near-zero records in the official dataset (typically 2–5 vs
13,000+ for Donetska). This reflects occupation-driven disruption of data
collection infrastructure, not absence of alarm activity. Any spatial model
trained on this dataset systematically underestimates threat intensity in
occupied regions and cannot be extrapolated to them.

**Consequence**: Luhanska is excluded from H02, H04, and H06. All spatial
cluster interpretations apply only to government-controlled territory.

---

## 2. Alert ≠ Strike Conflation

An air-raid alert indicates a declared threat, not a confirmed strike.
Alert frequency is a function of threat-assessment procedures, sensor
range, and political thresholds — not only of actual attack intensity.
A region may have many alerts with few strikes (high sensitivity policy)
or few alerts with many strikes (low sensitivity / degraded infrastructure).

**Consequence**: the pipeline models alert behavior, not physical attack
frequency. Any translation to casualty or damage estimation requires
an independent strike validation layer (e.g., ACLED geocoded events).

---

## 3. Temporal Leakage Risks

The 70/10/10/10 chronological split was designed to prevent leakage, but
residual risks remain:

- **Region encoding leak**: oblast mean-rate encoding is computed on the
  train set and applied forward. If the train/test distribution of oblast
  frequencies diverges substantially (as it does 2022→2025), this encoding
  degrades on the test set.
- **ISW event regressor**: the binary ±3d ISW flag is constructed from a
  pre-specified a priori list. If any events were retroactively included
  after exploratory data analysis, this would constitute leakage.
  *Mitigation*: the ISW list is frozen in config.py and reflects
  publicly documented events prior to pipeline design.
- **OLS stacking weights**: weights are estimated on the validation set
  (rows 70%–80%). They cannot be considered truly out-of-sample; they
  represent one additional tuning step on held-out data.

---

## 4. Ecological Fallacy

The daily national alert count aggregates across 24+ oblasts with
heterogeneous threat exposure. Statistical findings (H02 frontline
correlation, H04 Moran's I, H07 Granger) describe macro-level spatial
patterns and must not be interpreted as individual-oblast predictions.
In particular, the 4-cluster solution (H06) reflects dominant variance
patterns but does not preclude within-cluster heterogeneity.

---

## 5. Non-Stationary Regime Shifts

Annual alert volume approximately tripled between 2022 and 2025
(~34K → ~52K → ~91K oblast-level rows). This violates the stationarity
assumption required by SARIMA and STL decomposition. The ADF/KPSS tests
(H05) are evaluated on the training set only, where the regime is
relatively stable; the test set may represent a regime the model has
never seen.

**Consequence**: out-of-sample forecast errors will be systematically
underestimated relative to deployment-period divergence. The ~60%
irregular variance share observed in STL further confirms that
statistical seasonality models are limited without external regressors
capturing campaign dynamics.

---

## 6. OPSEC Ethics

This analysis is conducted on publicly available, aggregated, oblast-level
data. No information that could enable targeting, identification of
individuals in shelters, or operational security degradation is used or
produced. All analysis is purely retrospective. Results should not be
used to predict specific future strike timing or location without
independent domain-expert validation and ethical review.

---

## 7. ISW Regressor Limitations

The ISW binary flag captures ±3 and ±7 day windows around 24 manually
identified events. This encoding is coarse:

- It assigns equal weight to major escalations and smaller incidents.
- Window symmetry (±3d) does not reflect directional causality
  (alerts may spike after, not before, confirmed events).
- The SHAP vs SARIMAX p-value consistency check (Stage 10) provides
  a rudimentary cross-validation; inconsistency signals that the
  encoding is misspecified.

---

## 8. Ensemble Failure Modes

The two-stage stacking ensemble (Prophet + LightGBM residuals) has the
following known failure modes:

- **Concept drift**: both base models were fitted on 2022–2024 training
  data. Sustained campaign-pattern changes in 2025+ will cause
  Prophet's changepoint-based trend to lag.
- **NNLS weight instability**: non-negative least squares on the
  validation set (10% of data, ~130–150 days) produces noisy weight
  estimates. A single anomalous validation period can inflate one
  model's weight pathologically.
- **Residual model leakage**: the LightGBM residual model uses Prophet
  predictions as a feature. If Prophet systematically over/under-forecasts
  in a predictable pattern, LGBM may partially learn to anticipate this —
  blurring the model boundaries.

---

*End of LIMITATIONS.md*
"""


def write_limitations(results: Dict) -> Path:
    """Write LIMITATIONS.md with data-grounded statistics where possible."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "LIMITATIONS.md"

    # Inject concrete figures if available
    content = LIMITATIONS_CONTENT
    integrity = results.get("integrity", {})
    luh_count = integrity.get("source1", {}).get("luhanska_records")
    if luh_count is not None:
        content = content.replace(
            "typically 2–5", f"observed: {luh_count}"
        )

    path.write_text(content, encoding="utf-8")
    logger.info("LIMITATIONS.md saved → %s", path)
    return path


# ── model_card.md ──────────────────────────────────────────────────────────────
def write_model_card(results: Dict, metrics_df: pd.DataFrame) -> Path:
    """Write HuggingFace-style model card for best model."""
    ms          = results.get("models", {})
    best_name   = ms.get("best_model_val", "sarima")
    best_data   = ms.get(best_name, {})
    test_m      = best_data.get("test_metrics", {})
    ens_m       = results.get("ensemble", {}).get("test_metrics", {})
    conf_m      = results.get("conformal", {}).get("global_metrics", {})
    shap_top    = results.get("shap", {}).get("top_features", [])
    top3_feats  = [f["feature"] for f in shap_top[:3]] if shap_top else ["N/A"]

    prereg_ok   = sum(1 for row in build_prereg_table(results) if row.get("confirmed"))
    prereg_tot  = 11

    card = f"""\
# Model Card — Ukraine Air-Raid Alert Forecasting Pipeline v2

## Model Details

| Field | Value |
|-------|-------|
| Model type | Two-stage stacking ensemble (Prophet + LightGBM residuals) |
| Base model (val best) | {best_name.upper()} |
| Task | Multi-step daily alert count forecasting (national aggregate) |
| Training data | Ukraine Air-Raid Sirens Dataset (Vadimkin GitHub) |
| Observation window | 2022-02-24 → present (approximately) |
| Chronological split | 70% train / 10% val / 10% cal / 10% test |
| Framework | Prophet (Meta), LightGBM, statsmodels, scikit-learn |
| Language | Python 3.12 |

## Performance (Test Set)

| Metric | Best Single ({best_name.upper()}) | Ensemble | +Conformal |
|--------|------|----------|------------|
| MAE    | {test_m.get('mae',  'N/A') if isinstance(test_m.get('mae'), float) and not __import__('math').isnan(test_m.get('mae',float('nan'))) else 'N/A'} | {ens_m.get('mae',  'N/A') if isinstance(ens_m.get('mae'), float) else 'N/A'} | — |
| RMSE   | {test_m.get('rmse', 'N/A') if isinstance(test_m.get('rmse'), float) else 'N/A'} | {ens_m.get('rmse', 'N/A') if isinstance(ens_m.get('rmse'), float) else 'N/A'} | — |
| Coverage | — | — | {conf_m.get('coverage', 'N/A')} |
| CI Width | — | — | {conf_m.get('interval_width', 'N/A')} |

## Key Features (SHAP Top-3)

{chr(10).join(f"- {f}" for f in top3_feats)}

## Pre-Registration Outcomes

{prereg_ok}/{prereg_tot} hypotheses confirmed as pre-registered.
See `reports/preregistration.md` for full specification.

## Intended Use

- **Intended**: Academic analysis of historical air-raid alert patterns.
- **NOT intended**: Operational strike prediction, targeting assistance, or
  any use that could compromise OPSEC or endanger civilians.
- **Limitations**: See `reports/LIMITATIONS.md` for full discussion.

## Data Sources

1. Official dataset: Vadimkin/ukrainian-air-raid-sirens-dataset (GitHub)
2. Volunteer dataset: same repository, volunteer CSV variant
3. Spatial reference: ISW public reporting (a priori event list)

## Ethics Statement

This research uses only publicly available, aggregated administrative-level
data. The analysis is retrospective and descriptive. No individual-level
data is used or produced. The OPSEC ethics limitation (Section 6 of
LIMITATIONS.md) must be read before any operational use of this work.

---
*Auto-generated by Stage 12, Ukraine Air-Raid Alerts Pipeline v2*
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "model_card.md"
    path.write_text(card, encoding="utf-8")
    logger.info("model_card.md saved → %s", path)
    return path


# ── Entry point ────────────────────────────────────────────────────────────────
def run(force: bool = False) -> Dict:
    """Run stage 12."""
    result_file = REPORTS_DIR / "stage12_complete.json"
    if result_file.exists() and not force:
        logger.info("Stage 12 already complete")
        with open(result_file) as f:
            return json.load(f)

    assert verify_preregistration_unchanged(), "Pre-registration tampered!"

    results       = load_all_results()
    metrics_df    = build_summary_metrics_csv(results)
    prereg_table  = build_prereg_table(results)
    write_limitations(results)
    write_model_card(results, metrics_df)
    plot_summary(results, metrics_df, prereg_table)

    # Count confirmed hypotheses
    confirmed = sum(1 for row in prereg_table if row.get("confirmed") is True)
    not_conf  = sum(1 for row in prereg_table if row.get("confirmed") is False)
    pending   = sum(1 for row in prereg_table if row.get("confirmed") is None)

    summary = {
        "pipeline_version": "2.0",
        "hypotheses_confirmed": confirmed,
        "hypotheses_not_confirmed": not_conf,
        "hypotheses_pending": pending,
        "best_model_val": results.get("models", {}).get("best_model_val"),
        "ensemble_h09": results.get("ensemble", {}).get("h09_confirmed"),
        "conformal_h10": results.get("conformal", {}).get("h10_confirmed"),
        "outputs": {
            "figures": [str(p.name) for p in FIGURES_DIR.glob("*.png")],
            "reports": [str(p.name) for p in REPORTS_DIR.iterdir() if p.is_file()],
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Stage 12 complete: %d/%d hypotheses confirmed, %d not confirmed, %d pending",
        confirmed, 11, not_conf, pending,
    )
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
