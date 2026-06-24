# Ukraine Air-Raid Alerts — Analytical Pipeline v3

> **Scientific analysis of air raid alert notifications across Ukraine using time-series methods, statistical inference, and data-driven modelling to uncover temporal dynamics and regional patterns.**

---

## Overview

This project implements a fully reproducible, 13-stage analytical pipeline for studying Ukrainian air raid alert data from February 2022 onward. It combines classical time-series analysis, spatial statistics, and modern machine learning to test pre-registered hypotheses about alert patterns, regional risk, and frontline proximity effects.

The pipeline is designed for scientific transparency: all hypotheses are pre-registered before any statistical tests are run, all intermediate outputs are cached, and all results are reproducible from raw data in a single command.

---

## Pipeline Stages

| # | Stage | Description |
|---|-------|-------------|
| 00 | Data Acquisition | Download & integrity-check raw CSVs from two independent sources |
| 01 | Harmonization | Deduplicate, normalize oblast names, engineer temporal features |
| 02 | Pre-Registration | Freeze hypotheses and hash before any statistical testing |
| 03 | Descriptive Analysis | H01 normality, H02 frontline distance effect, H03 hourly patterns |
| 04 | Stationarity | H05 ADF/KPSS tests, seasonal decomposition |
| 05 | Spatial Analysis | H04 Moran's I, H06 Ward clustering, H07 Granger causality |
| 06 | Feature Engineering | Build lagged feature matrix for ML models |
| 07 | Individual Models | H08/H11 — SARIMA, SARIMAX, LightGBM, Prophet |
| 08 | Ensemble Stacking | H09 — stacked ensemble with calibrated weights |
| 09 | Conformal Prediction | H10 — distribution-free uncertainty quantification |
| 10 | SHAP Importance | Explainability for tree-based models |
| 11 | Chronos Benchmark | Zero-shot forecasting baseline (Amazon Chronos) |
| 12 | Final Report | Aggregated metrics, figures, and summary JSON |

---

## Data Sources

Both sources are fetched automatically from the public dataset by [@Vadimkin](https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset):

- `official_data_en.csv` — official government alert records
- `volunteer_data_en.csv` — volunteer-maintained parallel dataset

Coverage: all 25 Ukrainian oblasts + Kyiv City, from 2022-02-24 onward.

---

## Requirements

- Python 3.10+
- Anaconda or Miniconda (recommended for Windows users)

### Core dependencies

```
pandas>=2.0
numpy>=1.24
scipy>=1.11
statsmodels>=0.14
scikit-learn>=1.3
matplotlib>=3.7
ruptures>=1.1
```

### Optional dependencies (used in specific stages)

```
lightgbm>=4.0
prophet>=1.1
shap>=0.42
pmdarima>=2.0
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Python-UA/Ukraine-alerts-v3-learning.git
cd Ukraine-alerts-v3-learning
```

### 2. Install dependencies

**Recommended (Anaconda — avoids C++ build issues on Windows):**

```bash
conda install -c conda-forge ruptures
pip install -r requirements.txt
```

**pip only:**

```bash
pip install -r requirements.txt
```

> ⚠️ On Windows without Visual C++ Build Tools, `ruptures` may fail to install via pip. Use the conda route above.

---

## Usage

```bash
# Run the full pipeline (all 13 stages)
python pipeline.py

# Run specific stages only
python pipeline.py --stages 0,1,2

# Run a range of stages
python pipeline.py --stages 0-6

# Re-run stages even if outputs are cached
python pipeline.py --force

# Preview execution plan without running
python pipeline.py --dry-run

# Use pre-downloaded CSVs (skip Stage 00)
python pipeline.py --csv /path/to/csvs

# Override output directory
python pipeline.py --out /path/to/output

# Auto-install missing pip packages
python pipeline.py --install-deps
```

---

## Project Structure

```
Ukraine-alerts-v3-learning/
├── pipeline.py          # Main entry point
├── config.py            # All constants, paths, hyperparameters
├── utils.py             # Shared utilities and logger
├── requirements.txt     # Python dependencies
├── stages/
│   ├── s00_download.py
│   ├── s01_harmonize.py
│   ├── s02_preregister.py
│   ├── s03_descriptive.py
│   ├── s04_stationarity.py
│   ├── s05_spatial.py
│   ├── s06_features.py
│   ├── s07_models.py
│   ├── s08_ensemble.py
│   ├── s09_conformal.py
│   ├── s10_shap.py
│   ├── s11_chronos.py
│   └── s12_report.py
├── results/             # JSON outputs from each hypothesis test
├── figures/             # Generated plots and visualisations
└── reports/             # Final summaries and pre-registration document
```

---

## Reproducibility

- **Random seed**: fixed at `42` across all stages
- **Chronological splits**: 70% train / 10% val / 10% calibration / 10% test — no shuffling
- **Pre-registration**: Stage 02 freezes a SHA-256 hash of all hypotheses before any statistical tests are run; this hash is stored in `results/preregistration_hash.json`
- **Caching**: each stage checks for existing outputs and skips if complete; use `--force` to override

---

## Key Events Reference

The pipeline encodes 24 major conflict events from ISW public reports (Kyiv siege, Kherson liberation, Avdiivka fall, Kursk incursion, etc.) as exogenous regressors for SARIMAX and feature engineering.

---

## License

This project is released for research and educational purposes. Data sources are public and credited to their respective maintainers.

---

## Author

**Python-UA** — [github.com/Python-UA](https://github.com/Python-UA)
