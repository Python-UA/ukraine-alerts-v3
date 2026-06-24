# Pre-Registration: Ukraine Air-Raid Alert Time-Series Analysis
**Pipeline version**: 2.0
**Generated**: 2026-06-24T22:16:57Z
**Status**: FROZEN — do not edit after generation
**MD5 at freeze**: 578dc2db7238a98a643487d9a7aad5d8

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
