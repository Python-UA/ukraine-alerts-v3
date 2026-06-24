"""
Stage 03 — Descriptive Analysis
Tests H01 (Shapiro-Wilk), H02 (frontline correlation), H03 (hourly chi-square).
Produces fig02_descriptive.png and results/h01-h03 JSON files.
RUNS AFTER preregistration.md is frozen.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    FIGURES_DIR, RESULTS_DIR, PATH_CLEAN, PATH_DAILY,
    FRONTLINE_DISTANCES, ISW_MAJOR_EVENTS, PALETTE,
    DARK_BG, TEXT_COL, MUTED, ACCENT, WARNING, DANGER, RANDOM_SEED,
)
from utils import get_logger, make_fig, save_fig, style_ax
from stages.s02_preregister import verify_preregistration_unchanged
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

logger = get_logger("s03_descriptive")


# ── H01 — Duration normality ───────────────────────────────────────────────────
def test_h01_shapiro(df_clean: pd.DataFrame) -> Dict:
    """Shapiro-Wilk on n=5000 duration sample (seed=42)."""
    logger.info("H01: Shapiro-Wilk on alert duration…")
    durations = df_clean["duration_minutes"].dropna()
    durations = durations[(durations > 0) & (durations < 1440)]  # <24h

    rng = np.random.default_rng(RANDOM_SEED)
    sample_size = min(5000, len(durations))
    sample = rng.choice(durations.values, size=sample_size, replace=False)

    W, p = stats.shapiro(sample)
    skewness  = float(stats.skew(sample))
    kurtosis  = float(stats.kurtosis(sample))

    result = {
        "test": "Shapiro-Wilk",
        "H": "H01",
        "n_sample": sample_size,
        "W": round(float(W), 6),
        "p": float(p),
        "skewness": round(skewness, 4),
        "kurtosis": round(kurtosis, 4),
        "normality_rejected": bool(p < 0.05),
        "interpretation": (
            "Non-normal (as expected)" if p < 0.05
            else "UNEXPECTED: normality not rejected"
        ),
        "consequence": "All subsequent correlations use Spearman" if p < 0.05 else "Use Pearson",
    }
    logger.info("H01: W=%.4f  p=%.6f  skew=%.2f  kurt=%.2f  rejected=%s",
                W, p, skewness, kurtosis, result["normality_rejected"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "h01_shapiro.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


# ── H02 — Frontline correlation ────────────────────────────────────────────────
def test_h02_frontline(df_clean: pd.DataFrame, use_spearman: bool = True) -> Dict:
    """Spearman/Pearson correlation: alert count vs frontline distance."""
    logger.info("H02: Frontline correlation (Spearman=%s)…", use_spearman)

    # Aggregate: oblast → total events (excluding Luhanska)
    df_clean = df_clean[df_clean["oblast"] != "Luhanska oblast"].copy()
    oblast_counts = (
        df_clean.groupby("oblast")["started_at_utc"].count()
        .rename("alert_count")
        .reset_index()
    )
    oblast_counts["frontline_km"] = oblast_counts["oblast"].map(FRONTLINE_DISTANCES)
    oblast_counts = oblast_counts.dropna(subset=["frontline_km"])

    if use_spearman:
        corr, p = stats.spearmanr(
            oblast_counts["alert_count"],
            oblast_counts["frontline_km"],
        )
        method = "Spearman"
    else:
        corr, p = stats.pearsonr(
            oblast_counts["alert_count"],
            oblast_counts["frontline_km"],
        )
        method = "Pearson"

    result = {
        "test": f"{method} correlation",
        "H": "H02",
        "n_oblasts": int(len(oblast_counts)),
        "r": round(float(corr), 4),
        "p": float(p),
        "expected_direction": "negative",
        "direction_confirmed": bool(corr < 0),
        "significance": bool(p < 0.05),
        "interpretation": (
            f"H02 confirmed: r={corr:.3f} p={p:.4f} (negative, significant)"
            if corr < 0 and p < 0.05
            else f"H02 not confirmed: r={corr:.3f} p={p:.4f}"
        ),
        "oblast_data": oblast_counts[["oblast", "alert_count", "frontline_km"]].to_dict(orient="records"),
    }
    logger.info("H02: r=%.4f  p=%.4f  n=%d  confirmed=%s",
                corr, p, len(oblast_counts), result["significance"])

    with open(RESULTS_DIR / "h02_frontline.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


# ── H03 — Hourly chi-square ────────────────────────────────────────────────────
def test_h03_hourly(df_clean: pd.DataFrame) -> Dict:
    """Chi-square goodness-of-fit on 24 hourly bins."""
    logger.info("H03: Hourly chi-square…")

    counts_by_hour = df_clean.groupby("hour_local").size()
    # Ensure all 24 hours present
    counts_by_hour = counts_by_hour.reindex(range(24), fill_value=0)
    total = counts_by_hour.sum()
    expected = np.full(24, total / 24.0)

    chi2, p = stats.chisquare(counts_by_hour.values, f_exp=expected)

    # Working hours ratio: 08–18 vs rest
    work_hours = counts_by_hour[8:18].sum()
    off_hours  = counts_by_hour.drop(range(8, 18)).sum()
    work_ratio = work_hours / max(total, 1)

    result = {
        "test": "Chi-square goodness-of-fit",
        "H": "H03",
        "df": 23,
        "chi2": round(float(chi2), 2),
        "p": float(p),
        "total_alerts": int(total),
        "counts_by_hour": counts_by_hour.to_dict(),
        "working_hours_pct": round(float(work_ratio) * 100, 2),
        "non_uniform_confirmed": bool(p < 0.001),
        "interpretation": (
            "H03 confirmed: significant non-uniformity" if p < 0.001
            else "H03 not confirmed at p<0.001"
        ),
    }
    logger.info("H03: χ²=%.1f  df=23  p=%.6f  working-hours=%.1f%%",
                chi2, p, work_ratio * 100)

    with open(RESULTS_DIR / "h03_hourly.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


# ── Figure ─────────────────────────────────────────────────────────────────────
def plot_descriptive(
    df_clean: pd.DataFrame,
    daily: pd.DataFrame,
    h01: Dict,
    h02: Dict,
    h03: Dict,
) -> None:
    """fig02_descriptive.png — 4-panel descriptive overview."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = make_fig(2, 2, figsize=(15, 10),
                         title="Stage 03 — Descriptive Analysis (H01 / H02 / H03)")
    ax0, ax1, ax2, ax3 = axes

    # ── Panel 0: Duration histogram (log scale) ────────────────────────────────
    durations = df_clean["duration_minutes"].dropna()
    durations = durations[(durations > 0) & (durations < 1440)]
    ax0.hist(durations, bins=100, color=ACCENT, alpha=0.75, log=True)
    ax0.set_xscale("log")
    style_ax(ax0, "H01 — Alert Duration Distribution",
             f"W={h01['W']:.4f}  p={h01['p']:.2e}  skew={h01['skewness']:.2f}",
             xlabel="Duration (minutes, log scale)", ylabel="Count (log)")
    ax0.axvline(durations.median(), color=WARNING, lw=1.5, ls="--",
                label=f"Median = {durations.median():.0f} min")
    ax0.legend(fontsize=8, labelcolor=TEXT_COL)

    # ── Panel 1: Frontline scatter ─────────────────────────────────────────────
    if h02.get("oblast_data"):
        odf = pd.DataFrame(h02["oblast_data"])
        ax1.scatter(odf["frontline_km"], odf["alert_count"],
                    color=ACCENT, s=60, alpha=0.85, zorder=3)
        # Regression line
        x = odf["frontline_km"].values
        y = odf["alert_count"].values
        m, b = np.polyfit(x, y, 1)
        xline = np.linspace(x.min(), x.max(), 100)
        ax1.plot(xline, m * xline + b, color=WARNING, lw=1.5, ls="--")
        # Labels
        for _, row in odf.iterrows():
            short = str(row["oblast"]).replace(" oblast", "").replace("ska", "")[:8]
            ax1.annotate(short, (row["frontline_km"], row["alert_count"]),
                         fontsize=6.5, color=MUTED, ha="left",
                         xytext=(3, 0), textcoords="offset points")
        style_ax(ax1, "H02 — Alert Count vs Frontline Distance",
                 f"r={h02['r']:.3f}  p={h02['p']:.4f}  n={h02['n_oblasts']} oblasts",
                 xlabel="Distance to frontline (km)", ylabel="Total alert events")

    # ── Panel 2: Hourly heatmap (24h × 7 dow) ─────────────────────────────────
    pivot = df_clean.groupby(["hour_local", "dow"]).size().unstack(fill_value=0)
    pivot = pivot.reindex(columns=range(7), fill_value=0)
    im = ax2.imshow(pivot.values, aspect="auto", cmap="Blues", origin="lower")
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                         color=MUTED, fontsize=8)
    ax2.set_yticks(range(0, 24, 3))
    ax2.set_yticklabels([f"{h:02d}:00" for h in range(0, 24, 3)], color=MUTED, fontsize=8)
    ax2.set_facecolor("#161b22")
    ax2.set_title(
        f"H03 — Hourly × Weekday Heatmap\nχ²={h03['chi2']:.0f}  p={h03['p']:.2e}  "
        f"work-hrs={h03['working_hours_pct']:.1f}%",
        color=TEXT_COL, fontsize=10, fontweight="bold",
    )
    fig.colorbar(im, ax=ax2, fraction=0.03, pad=0.04).ax.tick_params(labelcolor=MUTED)

    # ── Panel 3: Monthly dynamics with ISW markers ─────────────────────────────
    daily["year_month"] = pd.to_datetime(daily["date"]).dt.to_period("M")
    monthly = daily.groupby("year_month")["alerts_count"].sum()
    monthly.index = monthly.index.to_timestamp()

    roll = monthly.rolling(3).mean()
    ax3.bar(monthly.index, monthly.values, width=25, color=ACCENT, alpha=0.5, label="Monthly sum")
    ax3.plot(roll.index, roll.values, color=WARNING, lw=2, label="3-month rolling mean")

    # ISW markers
    isw_dates = [pd.Timestamp(e[0]) for e in ISW_MAJOR_EVENTS]
    isw_labels = [e[1] for e in ISW_MAJOR_EVENTS]
    for d, lbl in zip(isw_dates, isw_labels):
        if monthly.index.min() <= d <= monthly.index.max():
            ax3.axvline(d, color=DANGER, lw=0.7, alpha=0.6)
            ax3.text(d, monthly.max() * 0.95, lbl[:20],
                     rotation=70, fontsize=5.5, color=DANGER, va="top", ha="right")

    style_ax(ax3, "Monthly Alert Dynamics + ISW Events",
             xlabel="Month", ylabel="Alerts count")
    ax3.legend(fontsize=8, labelcolor=TEXT_COL)
    ax3.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y-%m"))
    for lbl in ax3.get_xticklabels():
        lbl.set_rotation(45)

    plt.tight_layout()
    save_fig(fig, "fig02_descriptive.png", FIGURES_DIR)
    logger.info("Saved → figures/fig02_descriptive.png")


def run(force: bool = False) -> Dict:
    """Run stage 03. Returns dict of H01/H02/H03 results."""
    results_exist = all(
        (RESULTS_DIR / f).exists()
        for f in ["h01_shapiro.json", "h02_frontline.json", "h03_hourly.json"]
    )
    if results_exist and not force:
        logger.info("Stage 03 already complete — loading cached results")
        out = {}
        for key, fname in [("h01", "h01_shapiro.json"), ("h02", "h02_frontline.json"), ("h03", "h03_hourly.json")]:
            with open(RESULTS_DIR / fname) as f:
                out[key] = json.load(f)
        return out

    # Integrity check
    assert verify_preregistration_unchanged(), "Pre-registration tampered! Aborting."

    df_clean = pd.read_csv(PATH_CLEAN, low_memory=False)
    daily    = pd.read_csv(PATH_DAILY, parse_dates=["date"])
    if hasattr(daily["date"].dtype, "tz") and daily["date"].dtype.tz is not None:
        daily["date"] = daily["date"].dt.tz_localize(None)

    h01 = test_h01_shapiro(df_clean)
    h02 = test_h02_frontline(df_clean, use_spearman=h01["normality_rejected"])
    h03 = test_h03_hourly(df_clean)
    plot_descriptive(df_clean, daily, h01, h02, h03)

    return {"h01": h01, "h02": h02, "h03": h03}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
