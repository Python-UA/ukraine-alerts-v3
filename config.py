"""
config.py — Ukraine Air-Raid Alerts Pipeline v2
All constants, paths, hyperparameters. Never hardcode in stages.
"""
from pathlib import Path
from typing import Dict, List, Tuple

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
RESULTS_DIR= BASE_DIR / "results"
FIGURES_DIR= BASE_DIR / "figures"
REPORTS_DIR= BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"
STAGES_DIR = BASE_DIR / "stages"

# ── Data Sources ───────────────────────────────────────────────────────────────
URL_SOURCE1 = (
    "https://raw.githubusercontent.com/Vadimkin/ukrainian-air-raid-sirens-dataset"
    "/main/datasets/official_data_en.csv"
)
URL_SOURCE2 = (
    "https://raw.githubusercontent.com/Vadimkin/ukrainian-air-raid-sirens-dataset"
    "/main/datasets/volunteer_data_en.csv"
)

PATH_SOURCE1   = DATA_DIR / "alerts_source1.csv"
PATH_SOURCE2   = DATA_DIR / "alerts_source2.csv"
PATH_CLEAN     = DATA_DIR / "alerts_clean.csv"
PATH_DAILY     = DATA_DIR / "alerts_daily.csv"
PATH_FEATURES  = DATA_DIR / "feature_matrix.csv"
PATH_SPEARMAN  = DATA_DIR / "spearman_matrix.csv"
PATH_CHECKSUMS = RESULTS_DIR / "checksums.json"
PATH_INTEGRITY = RESULTS_DIR / "integrity_report.json"
PATH_PREREG    = REPORTS_DIR / "preregistration.md"

MIN_DAILY_COUNT = 10  # filter incomplete tail days

# ── Train/Val/Cal/Test splits (chronological, NO shuffle) ─────────────────────
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.10
CAL_FRAC   = 0.10
TEST_FRAC  = 0.10

# ── Reproducibility ────────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ── ISW major events (a priori list from public ISW reports) ──────────────────
ISW_MAJOR_EVENTS: List[Tuple[str, str]] = [
    ("2022-03-01", "Kyiv siege intensification"),
    ("2022-04-02", "Kyiv oblast withdrawal"),
    ("2022-05-20", "Azovstal surrender"),
    ("2022-07-03", "Lysychansk fall"),
    ("2022-08-29", "Kherson counteroffensive start"),
    ("2022-09-01", "Kharkiv counteroffensive start"),
    ("2022-10-10", "Mass missile strikes on infrastructure"),
    ("2022-11-09", "Kherson city liberation"),
    ("2022-12-05", "First deep-strike drones on Russian territory"),
    ("2023-01-20", "Bakhmut intense phase"),
    ("2023-04-01", "Spring mud-season pause"),
    ("2023-05-14", "Bakhmut fall"),
    ("2023-06-04", "Zaporizhzhia counteroffensive start"),
    ("2023-07-17", "Kakhovka dam destruction aftermath"),
    ("2023-10-01", "Autumn escalation wave"),
    ("2023-12-29", "Largest single-day missile strike"),
    ("2024-01-02", "New Year 2024 strike"),
    ("2024-02-17", "Avdiivka fall"),
    ("2024-04-01", "Spring 2024 escalation"),
    ("2024-05-10", "Kharkiv border incursion"),
    ("2024-08-06", "Kursk incursion"),
    ("2024-09-01", "Post-Kursk consolidation"),
    ("2024-12-01", "Winter 2024 escalation"),
    ("2025-02-01", "2025 winter offensive"),
]

# ── Frontline distances km (oblast centroid → frontline, 2024-01-01 estimate) ─
FRONTLINE_DISTANCES: Dict[str, float] = {
    "Donetska oblast":          0.0,
    "Luhanska oblast":          5.0,    # occupied — data dropout expected
    "Zaporizka oblast":         20.0,
    "Khersonska oblast":        30.0,
    "Kharkivska oblast":        40.0,
    "Sumska oblast":            80.0,
    "Dnipropetrovska oblast":   120.0,
    "Chernihivska oblast":      120.0,
    "Zaporizhzhia oblast":      20.0,   # alt spelling
    "Mykolaivska oblast":       150.0,
    "Poltavska oblast":         200.0,
    "Zhytomyrska oblast":       550.0,
    "Kyivska oblast":           400.0,
    "Kyiv City":                400.0,
    "Kirovohradska oblast":     250.0,
    "Cherkaska oblast":         300.0,
    "Vinnytska oblast":         500.0,
    "Khmelnytska oblast":       600.0,
    "Ternopilska oblast":       700.0,
    "Lvivska oblast":           800.0,
    "Ivano-Frankivska oblast":  750.0,
    "Zakarpatska oblast":       850.0,
    "Chernivetska oblast":      720.0,
    "Rivnenska oblast":         650.0,
    "Volynska oblast":          700.0,
    "Odeska oblast":            180.0,
}

# ── Oblast name normalisation map ─────────────────────────────────────────────
# Maps raw variants → canonical name
OBLAST_NAME_MAP: Dict[str, str] = {
    # Donetsk
    "Donetska oblast":             "Donetska oblast",
    "Donetsk oblast":              "Donetska oblast",
    "Donetsk":                     "Donetska oblast",
    "Donets'ka oblast":            "Donetska oblast",
    # Luhansk
    "Luhanska oblast":             "Luhanska oblast",
    "Luhansk oblast":              "Luhanska oblast",
    "Lugansk oblast":              "Luhanska oblast",
    # Zaporizhzhia
    "Zaporizka oblast":            "Zaporizka oblast",
    "Zaporizhzhia oblast":         "Zaporizka oblast",
    "Zaporizhzhya oblast":         "Zaporizka oblast",
    "Zaporiz'ka oblast":           "Zaporizka oblast",
    # Kherson
    "Khersonska oblast":           "Khersonska oblast",
    "Kherson oblast":              "Khersonska oblast",
    # Kharkiv
    "Kharkivska oblast":           "Kharkivska oblast",
    "Kharkiv oblast":              "Kharkivska oblast",
    "Kharkov oblast":              "Kharkivska oblast",
    # Dnipro
    "Dnipropetrovska oblast":      "Dnipropetrovska oblast",
    "Dnipropetrovsk oblast":       "Dnipropetrovska oblast",
    "Dnipro oblast":               "Dnipropetrovska oblast",
    # Kyiv
    "Kyivska oblast":              "Kyivska oblast",
    "Kyiv oblast":                 "Kyivska oblast",
    "Kiev oblast":                 "Kyivska oblast",
    "Kyiv City":                   "Kyiv City",
    "m. Kyiv":                     "Kyiv City",
    "Kyiv":                        "Kyiv City",
    # Mykolaiv
    "Mykolaivska oblast":          "Mykolaivska oblast",
    "Mykolaiv oblast":             "Mykolaivska oblast",
    "Nikolaev oblast":             "Mykolaivska oblast",
    # Odesa
    "Odeska oblast":               "Odeska oblast",
    "Odessa oblast":               "Odeska oblast",
    "Odesa oblast":                "Odeska oblast",
    # Sumy
    "Sumska oblast":               "Sumska oblast",
    "Sumy oblast":                 "Sumska oblast",
    # Chernihiv
    "Chernihivska oblast":         "Chernihivska oblast",
    "Chernihiv oblast":            "Chernihivska oblast",
    "Chernigiv oblast":            "Chernihivska oblast",
    # Poltava
    "Poltavska oblast":            "Poltavska oblast",
    "Poltava oblast":              "Poltavska oblast",
    # Zhytomyr
    "Zhytomyrska oblast":          "Zhytomyrska oblast",
    "Zhytomyr oblast":             "Zhytomyrska oblast",
    # Vinnytsia
    "Vinnytska oblast":            "Vinnytska oblast",
    "Vinnytsia oblast":            "Vinnytska oblast",
    "Vinnitsa oblast":             "Vinnytska oblast",
    # Cherkasy
    "Cherkaska oblast":            "Cherkaska oblast",
    "Cherkasy oblast":             "Cherkaska oblast",
    # Kirovohrad
    "Kirovohradska oblast":        "Kirovohradska oblast",
    "Kirovohrad oblast":           "Kirovohradska oblast",
    "Kropyvnytskyi oblast":        "Kirovohradska oblast",
    # Lviv
    "Lvivska oblast":              "Lvivska oblast",
    "Lviv oblast":                 "Lvivska oblast",
    # Ivano-Frankivsk
    "Ivano-Frankivska oblast":     "Ivano-Frankivska oblast",
    "Ivano-Frankivsk oblast":      "Ivano-Frankivska oblast",
    # Ternopil
    "Ternopilska oblast":          "Ternopilska oblast",
    "Ternopil oblast":             "Ternopilska oblast",
    # Khmelnytskyi
    "Khmelnytska oblast":          "Khmelnytska oblast",
    "Khmelnytskyi oblast":         "Khmelnytska oblast",
    "Khmelnitsky oblast":          "Khmelnytska oblast",
    # Volyn
    "Volynska oblast":             "Volynska oblast",
    "Volyn oblast":                "Volynska oblast",
    # Rivne
    "Rivnenska oblast":            "Rivnenska oblast",
    "Rivne oblast":                "Rivnenska oblast",
    # Zakarpattia
    "Zakarpatska oblast":          "Zakarpatska oblast",
    "Zakarpattia oblast":          "Zakarpatska oblast",
    "Transcarpathia oblast":       "Zakarpatska oblast",
    # Chernivtsi
    "Chernivetska oblast":         "Chernivetska oblast",
    "Chernivtsi oblast":           "Chernivetska oblast",
    "Chernovtsy oblast":           "Chernivetska oblast",
}

# ── Ward cluster interpretation (if k==4) ─────────────────────────────────────
CLUSTER_LABELS: Dict[int, str] = {
    0: "Western/Central-West (deep ballistic)",
    1: "Frontline East (Donetsk + Zaporizhzhia)",
    2: "Black Sea South (sea-launched)",
    3: "Central-East corridor (mixed)",
}

# ── Visualisation ──────────────────────────────────────────────────────────────
DARK_BG  = "#0d1117"
CARD_BG  = "#161b22"
GRID_COL = "#21262d"
TEXT_COL = "#e6edf3"
MUTED    = "#8b949e"
ACCENT   = "#58a6ff"
SUCCESS  = "#3fb950"
WARNING  = "#d29922"
DANGER   = "#f85149"

PALETTE: Dict[str, str] = {
    "actual":   "#e6edf3",
    "naive":    "#8b949e",
    "ets":      "#a5d6ff",
    "sarima":   "#58a6ff",
    "sarimax":  "#388bfd",
    "lgbm":     "#3fb950",
    "prophet":  "#d2a8ff",
    "ensemble": "#ffa657",
    "chronos":  "#ff7b72",
    "ci_lo":    "#1f4068",
    "ci_hi":    "#1f4068",
}

FIG_DPI = 140
