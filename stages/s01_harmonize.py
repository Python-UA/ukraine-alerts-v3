"""
Stage 01 — Data Harmonization & Feature Engineering
Produces alerts_clean.csv (~166K rows) from both raw sources.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DATA_DIR, PATH_SOURCE1, PATH_SOURCE2, PATH_CLEAN,
    OBLAST_NAME_MAP, FRONTLINE_DISTANCES, RANDOM_SEED,
)
from utils import get_logger

logger = get_logger("s01_harmonize")

# Ukraine DST transitions (simplified): UTC+2 winter, UTC+3 summer
# Last Sunday in March → UTC+3; Last Sunday in October → UTC+2
_DST_TRANSITIONS = [
    # (start_utc, end_utc, offset_hours)
    (pd.Timestamp("2022-03-27 01:00:00"), pd.Timestamp("2022-10-30 01:00:00"), 3),
    (pd.Timestamp("2022-10-30 01:00:00"), pd.Timestamp("2023-03-26 01:00:00"), 2),
    (pd.Timestamp("2023-03-26 01:00:00"), pd.Timestamp("2023-10-29 01:00:00"), 3),
    (pd.Timestamp("2023-10-29 01:00:00"), pd.Timestamp("2024-03-31 01:00:00"), 2),
    (pd.Timestamp("2024-03-31 01:00:00"), pd.Timestamp("2024-10-27 01:00:00"), 3),
    (pd.Timestamp("2024-10-27 01:00:00"), pd.Timestamp("2025-03-30 01:00:00"), 2),
    (pd.Timestamp("2025-03-30 01:00:00"), pd.Timestamp("2025-10-26 01:00:00"), 3),
    (pd.Timestamp("2025-10-26 01:00:00"), pd.Timestamp("2026-12-31 00:00:00"), 2),
]


def _utc_offset(ts_utc: pd.Timestamp) -> int:
    for start, end, offset in _DST_TRANSITIONS:
        if start <= ts_utc < end:
            return offset
    # Default: UTC+2
    return 2


def _to_local(ts_utc: pd.Timestamp) -> Optional[pd.Timestamp]:
    if pd.isna(ts_utc):
        return pd.NaT
    offset = _utc_offset(ts_utc)
    return ts_utc + pd.Timedelta(hours=offset)


def _moon_phase(date: pd.Timestamp) -> float:
    """Return moon phase 0..1 using ephem if available, else formula fallback."""
    try:
        import ephem
        m = ephem.Moon()
        m.compute(date.date().isoformat())
        return float(m.phase) / 100.0
    except ImportError:
        # Approximate synodic cycle formula (29.53 days)
        known_new_moon = pd.Timestamp("2022-01-02")
        delta = (date - known_new_moon).days % 29.53
        return delta / 29.53


def _season(month: int) -> str:
    return {12: "winter", 1: "winter", 2: "winter",
            3: "spring",  4: "spring", 5: "spring",
            6: "summer",  7: "summer", 8: "summer",
            9: "autumn", 10: "autumn", 11: "autumn"}[month]


def _time_bucket(hour: int) -> str:
    if 0  <= hour < 6:  return "night"
    if 6  <= hour < 12: return "morning"
    if 12 <= hour < 18: return "day"
    return "evening"


def _normalise_oblast(name: str) -> str:
    if pd.isna(name):
        return "unknown"
    return OBLAST_NAME_MAP.get(str(name).strip(), str(name).strip())


def preprocess_source(
    df: pd.DataFrame,
    source_label: str,
    is_source2: bool = False,
) -> pd.DataFrame:
    """
    Normalise a single source DataFrame:
    - Filter to oblast level
    - Parse timestamps → UTC, local
    - Compute duration (NaN for naive=True in Source2)
    - Add temporal features
    - Add moon phase
    - Add data_confidence flag
    """
    # ── Level filter ──────────────────────────────────────────────────────────
    if "level" in df.columns:
        df = df[df["level"] == "oblast"].copy()
    else:
        df = df.copy()
    logger.info("  %s: %d oblast-level rows", source_label, len(df))

    # ── Oblast column detection (Source2 uses 'region', not 'oblast') ──────────
    if "oblast" not in df.columns and "region" in df.columns:
        df = df.rename(columns={"region": "oblast"})
    oblast_col = "oblast" if "oblast" in df.columns else None
    if oblast_col:
        df["oblast_raw"] = df[oblast_col].copy()
        df["oblast"] = df[oblast_col].apply(_normalise_oblast)

    # ── Timestamp parsing → UTC ────────────────────────────────────────────────
    for col in ["started_at", "finished_at"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
            df[col] = df[col].dt.tz_convert(None)  # strip tz → naive UTC

    # ── Local time ────────────────────────────────────────────────────────────
    if "started_at" in df.columns:
        df["started_at_utc"]   = df["started_at"]
        df["started_at_local"] = df["started_at"].apply(_to_local)

    # ── Duration ──────────────────────────────────────────────────────────────
    naive_flag = (
        (df["naive"] == True) if "naive" in df.columns
        else pd.Series(False, index=df.index)
    )
    if "started_at" in df.columns and "finished_at" in df.columns:
        raw_dur = (df["finished_at"] - df["started_at"]).dt.total_seconds() / 60
        # Source2 naive=True → NaN (avoids the 30-min imputation artifact)
        df["duration_minutes"] = np.where(naive_flag, np.nan, raw_dur)
        df["duration_minutes"] = df["duration_minutes"].clip(lower=0)
    else:
        df["duration_minutes"] = np.nan

    # ── Temporal features (no leakage risk: purely calendar) ──────────────────
    ts_local = df.get("started_at_local", df.get("started_at"))
    df["hour_local"]   = ts_local.dt.hour
    df["dow"]          = ts_local.dt.dayofweek          # 0=Mon
    df["month"]        = ts_local.dt.month
    df["year"]         = ts_local.dt.year
    df["date"]         = ts_local.dt.normalize()
    df["season"]       = df["month"].map(_season)
    df["is_weekend"]   = df["dow"].isin([5, 6]).astype(int)
    df["time_bucket"]  = df["hour_local"].apply(_time_bucket)

    # ── Moon phase ────────────────────────────────────────────────────────────
    dates_unique = df["date"].dropna().unique()
    phase_map = {d: _moon_phase(pd.Timestamp(d)) for d in dates_unique}
    df["moon_phase"]  = df["date"].map(phase_map)
    df["is_dark_moon"] = (df["moon_phase"] < 0.1).astype(int)

    # ── Frontline distance proxy ───────────────────────────────────────────────
    df["frontline_km"] = df["oblast"].map(FRONTLINE_DISTANCES)

    # ── data_confidence ────────────────────────────────────────────────────────
    occupied = {"Luhanska oblast", "Donetska oblast"}  # note: partial data
    is_luh   = df["oblast"] == "Luhanska oblast"

    conditions = [
        # HIGH: both sources present & no naive flag & duration > 0
        ~is_source2 & ~naive_flag & (df["duration_minutes"].fillna(-1) > 0),
        # LOW: Luhanska (occupation dropout)
        is_luh,
    ]
    choices = ["high", "low"]

    def _confidence(row: pd.Series) -> str:
        if row.get("oblast") == "Luhanska oblast":
            return "low"
        if is_source2 and row.get("naive", False):
            return "medium"
        if pd.isna(row.get("duration_minutes")):
            return "medium"
        if row.get("duration_minutes", -1) > 0:
            return "high"
        return "medium"

    df["data_confidence"] = df.apply(_confidence, axis=1)

    # ── Source label ──────────────────────────────────────────────────────────
    df["data_source"] = source_label

    return df


def preprocess_and_harmonize() -> pd.DataFrame:
    """
    Load both sources, harmonize, deduplicate, and save alerts_clean.csv.
    Returns the merged DataFrame.
    """
    df1_raw = pd.read_csv(PATH_SOURCE1, low_memory=False)
    df2_raw = pd.read_csv(PATH_SOURCE2, low_memory=False)
    logger.info("Raw rows: Source1=%d  Source2=%d", len(df1_raw), len(df2_raw))

    df1 = preprocess_source(df1_raw, "source1", is_source2=False)
    df2 = preprocess_source(df2_raw, "source2", is_source2=True)

    # Merge: prefer source1 on exact duplicates
    combined = pd.concat([df1, df2], ignore_index=True)

    # Deduplicate: keep source1 rows over source2 where (oblast, started_at) match
    dedup_cols = ["oblast", "started_at_utc"]
    combined = combined.sort_values("data_source")  # source1 < source2 alphabetically
    dedup_cols_present = [c for c in dedup_cols if c in combined.columns]
    combined = combined.drop_duplicates(subset=dedup_cols_present, keep="first")
    combined = combined.reset_index(drop=True)

    logger.info("After harmonization & dedup: %d rows", len(combined))

    # ── Year breakdown ─────────────────────────────────────────────────────────
    yr_counts = combined["year"].value_counts().sort_index()
    logger.info("Rows by year:\n%s", yr_counts.to_string())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(PATH_CLEAN, index=False)
    logger.info("Saved → %s  (%d rows, %d columns)", PATH_CLEAN, len(combined), len(combined.columns))
    return combined


def run(force: bool = False) -> pd.DataFrame:
    """Run stage 01. Returns clean DataFrame."""
    if PATH_CLEAN.exists() and not force:
        logger.info("Stage 01 already complete — loading %s", PATH_CLEAN)
        return pd.read_csv(PATH_CLEAN, low_memory=False)
    return preprocess_and_harmonize()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
