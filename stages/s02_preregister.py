"""
Stage 02 — Pre-Registration
CRITICAL: Must run BEFORE any statistical test or visualisation.
Generates preregistration.md, then freezes it (read-only).
All subsequent stages reference H0x IDs from this file.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import REPORTS_DIR, RESULTS_DIR, PATH_PREREG
from utils import get_logger

logger = get_logger("s02_preregister")

PREREGISTRATION_CONTENT = """\
# Pre-Registration: Ukraine Air-Raid Alert Time-Series Analysis
**Pipeline version**: 2.0
**Generated**: {timestamp}
**Status**: FROZEN — do not edit after generation
**MD5 at freeze**: {md5_placeholder}

---

## Scope

This document registers all hypotheses **before** any data exploration, statistical
testing, or visualisation. Results that deviate from pre-registered expectations are
reported as *Exploratory/Unexpected* and interpreted with appropriate caution.

Data: Ukrainian air-raid siren dataset (Vadimkin GitHub, official + volunteer CSVs).
Observation window: 2022-02-24 → present.

---

## H01 — Duration Normality

| Field | Value |
|-------|-------|
| Statement | The distribution of alert durations is non-normal (W < 0.90, p < 0.05) |
| Rationale | Right-skewed by design: short all-clears dominate, long siege alerts rare |
| Test | Shapiro-Wilk on random sample n=5,000 (seed=42) |
| Expected | W << 1 (leptokurtic, right-skewed); p < 0.001 |
| Correction | None (single test) |
| Consequence | If H01 confirmed → all subsequent correlations use Spearman, not Pearson |

---

## H02 — Frontline Distance Correlation

| Field | Value |
|-------|-------|
| Statement | Oblast alert frequency negatively correlates with frontline distance |
| Rationale | Proximity to active combat increases alert rate (direct fire + drone range) |
| Test | Spearman (conditional on H01 rejection; otherwise Pearson) |
| Expected | r < −0.50, p < 0.05 |
| Correction | None |
| Note | Luhanska excluded from correlation (occupation data dropout) |

---

## H03 — Hourly Non-Uniformity

| Field | Value |
|-------|-------|
| Statement | Hourly distribution of alerts is non-uniform |
| Rationale | Attacks follow tactical patterns (darkness, shift changes, etc.) |
| Test | Chi-square goodness-of-fit, df=23 |
| Expected | χ² >> critical(df=23, α=0.001); p < 0.001 |
| Correction | None |
| Secondary | Document working-hours ratio (08–18) vs off-hours |

---

## H04 — Spatial Autocorrelation (Moran's I)

| Field | Value |
|-------|-------|
| Statement | Alert activity is spatially autocorrelated across oblasts (Moran's I > 0) |
| Rationale | Adjacent regions share threat vectors and early-warning propagation |
| Test | Moran's I with permutation test (n=999, seed=42) |
| Expected | I > 0.50, p < 0.01 |
| Correction | None |
| Weights | Queen contiguity (shared border) adjacency matrix |

---

## H05 — Stationarity / Unit Root

| Field | Value |
|-------|-------|
| Statement | The daily alert count series is trend-stationary (neither pure I(0) nor pure I(1)) |
| Rationale | Series has rising trend 2022→2025 but is bounded; structural breaks expected |
| Test | ADF (H0: unit root, regression='ct') + KPSS (H0: stationarity, regression='ct') |
| Expected | ADF rejects H0 (p < 0.05) AND KPSS rejects H0 (p < 0.05) → trend-stationary |
| Correction | None |
| Note | Tests run on TRAIN SET ONLY to prevent test-set leakage |

---

## H06 — Spatial Clustering (Ward)

| Field | Value |
|-------|-------|
| Statement | Ward hierarchical clustering of oblast time-series reveals k=4 optimal clusters |
| Rationale | Four threat vectors expected: frontline, sea-launched, ballistic/deep, mixed |
| Test | Ward linkage on (1 − Spearman correlation) distance; silhouette for k=2..8 |
| Expected | Optimal k=4, silhouette > 0.30 |
| Correction | None |

---

## H07 — Granger Causality (Frontline → Western)

| Field | Value |
|-------|-------|
| Statement | Frontline-cluster activity Granger-causes Western-cluster activity with lag ≤ 3 days |
| Rationale | Escalations typically spread from eastern front to rear areas with delay |
| Test | VAR(p) with AIC-optimal lag + Granger causality test, max_lag=7, α=0.05 |
| Expected | p < 0.05 for Frontline→Western; p > 0.05 for reverse direction |
| Correction | Bonferroni for k×(k−1) pairs |

---

## H08 — SARIMAX vs SARIMA (AIC)

| Field | Value |
|-------|-------|
| Statement | SARIMAX with ISW event regressor achieves lower AIC than SARIMA alone |
| Rationale | ISW events represent exogenous shocks; their inclusion should improve fit |
| Test | AIC comparison on TRAIN SET |
| Expected | ΔAIC < −2 in favour of SARIMAX |
| Correction | None |

---

## H09 — Ensemble Superiority

| Field | Value |
|-------|-------|
| Statement | Two-stage stacking ensemble (Prophet + LightGBM residuals) outperforms best single model on MAE |
| Rationale | Complementary model classes capture trend (Prophet) and nonlinear features (LGBM) |
| Test | MAE on leakage-free TEST SET (chronological 70/10/10/10 split) |
| Expected | MAE_ensemble < MAE_best_single × 0.95 |
| Correction | None |

---

## H10 — Conformal Coverage

| Field | Value |
|-------|-------|
| Statement | Conformal prediction achieves ≥ 95% empirical coverage at α=0.05 on the test set |
| Rationale | Distribution-free guarantee holds by construction for exchangeable data |
| Test | Coverage computed on DEDICATED CALIBRATION SET (10%) + verified on TEST SET |
| Expected | Coverage ∈ [0.94, 0.97] |
| Correction | None |

---

## H11 — ISW Regressor Statistical Significance

| Field | Value |
|-------|-------|
| Statement | The ISW event regressor is statistically insignificant in SARIMAX (p > 0.05) |
| Rationale | Binary ±3d flag is a coarse proxy; model may absorb effect through ARMA terms |
| Test | t-test on coefficient x1 in SARIMAX (train set) |
| Expected | p > 0.05 (exploratory: if p < 0.05, re-examine regressor specification) |
| Correction | None |
| Classification | **Exploratory** — regardless of outcome, document and compare with SHAP importance |

---

## Pre-registration Outcomes (filled in by Stage 12)

| H_id | Statement (short) | Expected | Observed | Confirmed? |
|------|-------------------|----------|----------|------------|
| H01  | Non-normal durations | W < 0.90, p < 0.05 | TBD | TBD |
| H02  | Frontline correlation | r < −0.50 | TBD | TBD |
| H03  | Hourly non-uniform | p < 0.001 | TBD | TBD |
| H04  | Moran's I > 0.50 | I > 0.50 | TBD | TBD |
| H05  | Trend-stationary | ADF + KPSS both reject | TBD | TBD |
| H06  | k=4 clusters | silhouette > 0.30 | TBD | TBD |
| H07  | Granger front→west | p < 0.05 | TBD | TBD |
| H08  | SARIMAX < SARIMA AIC | ΔAIC < −2 | TBD | TBD |
| H09  | Ensemble MAE < 0.95× best | confirmed | TBD | TBD |
| H10  | Conformal ≥ 95% coverage | coverage ∈ [0.94, 0.97] | TBD | TBD |
| H11  | ISW p > 0.05 | p > 0.05 | TBD | TBD |

---

## Notes

- All tests use TRAIN SET only (or the designated split) to prevent data leakage.
- Luhanska oblast is excluded from H02, H04, H06 due to documented data dropout.
- α = 0.05 throughout unless stated otherwise.
- Multiple comparisons: Bonferroni applied only in H07 (k×(k−1) Granger pairs).
"""


def generate_preregistration(force: bool = False) -> Path:
    """Generate and freeze preregistration.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if PATH_PREREG.exists() and not force:
        logger.info("preregistration.md already exists — skipping (use --force to regenerate)")
        logger.warning("⚠ Regenerating would invalidate pre-registration guarantee!")
        return PATH_PREREG

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    content   = PREREGISTRATION_CONTENT.format(
        timestamp=timestamp,
        md5_placeholder="[computed below]",
    )

    # Write
    PATH_PREREG.write_text(content, encoding="utf-8")

    # Compute and embed MD5
    md5 = hashlib.md5(content.encode("utf-8")).hexdigest()
    content_final = content.replace("[computed below]", md5)
    PATH_PREREG.write_text(content_final, encoding="utf-8")

    # Freeze: chmod 444
    try:
        PATH_PREREG.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        logger.info("preregistration.md frozen (read-only)")
    except Exception as e:
        logger.warning("Could not chmod 444: %s", e)

    # Save MD5 to results for integrity verification
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_hash = {"md5": md5, "timestamp": timestamp, "path": str(PATH_PREREG)}
    with open(RESULTS_DIR / "preregistration_hash.json", "w") as f:
        json.dump(prereg_hash, f, indent=2)

    logger.info("Pre-registration complete: %s  MD5=%s", PATH_PREREG, md5)
    return PATH_PREREG


def verify_preregistration_unchanged() -> bool:
    """
    Assert preregistration.md has not been modified since freezing.
    Call this at the start of every subsequent stage.
    """
    hash_file = RESULTS_DIR / "preregistration_hash.json"
    if not hash_file.exists():
        logger.error("preregistration_hash.json not found — Stage 02 may not have run!")
        return False
    if not PATH_PREREG.exists():
        logger.error("preregistration.md not found!")
        return False

    with open(hash_file) as f:
        stored = json.load(f)

    current_md5 = hashlib.md5(PATH_PREREG.read_bytes()).hexdigest()
    stored_md5  = stored.get("md5", "")

    if current_md5 != stored_md5:
        logger.error(
            "⚠ PRE-REGISTRATION TAMPERED! stored=%s  current=%s",
            stored_md5, current_md5,
        )
        return False

    logger.info("Pre-registration integrity OK (MD5=%s)", current_md5)
    return True


def run(force: bool = False) -> Path:
    """Run stage 02."""
    return generate_preregistration(force=force)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="Regenerate (breaks pre-reg guarantee)")
    args = p.parse_args()
    run(force=args.force)
