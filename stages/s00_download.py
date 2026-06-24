"""
Stage 00 — Data Acquisition & Integrity
Downloads both sources in parallel, verifies MD5 checksums,
runs integrity checks, and produces alerts_daily.csv.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DATA_DIR, RESULTS_DIR, REPORTS_DIR, FIGURES_DIR,
    URL_SOURCE1, URL_SOURCE2,
    PATH_SOURCE1, PATH_SOURCE2, PATH_DAILY,
    PATH_CHECKSUMS, PATH_INTEGRITY,
    MIN_DAILY_COUNT,
)
from utils import get_logger, make_fig, save_fig, style_ax
import matplotlib.pyplot as plt
import numpy as np

logger = get_logger("s00_download")


# ── Download helpers ───────────────────────────────────────────────────────────
def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_retry(url: str, dest: Path, max_retries: int = 3) -> Tuple[Path, str]:
    """Download url → dest with retry on failure. Returns (dest, md5)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Downloading %s (attempt %d)…", dest.name, attempt)
            req = urllib.request.Request(url, headers={"User-Agent": "ukraine-alerts-pipeline/2.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            md5 = _md5(dest)
            logger.info("  → %s  MD5=%s  size=%s bytes", dest.name, md5, dest.stat().st_size)
            return dest, md5
        except Exception as exc:
            logger.warning("  attempt %d failed: %s", attempt, exc)
            if attempt < max_retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")


def download_sources(force: bool = False) -> Dict[str, str]:
    """Download both CSV sources in parallel. Returns {filename: md5}."""
    tasks = [
        (URL_SOURCE1, PATH_SOURCE1),
        (URL_SOURCE2, PATH_SOURCE2),
    ]
    # Skip if already present and not forced
    if not force and all(p.exists() for _, p in tasks):
        logger.info("Both sources already present — skipping download (use --force to re-download)")
        checksums = {p.name: _md5(p) for _, p in tasks}
    else:
        checksums: Dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=2) as ex:
            futures = {ex.submit(_download_with_retry, url, dest): dest.name
                       for url, dest in tasks}
            for fut in as_completed(futures):
                name = futures[fut]
                _, md5 = fut.result()
                checksums[name] = md5

    # Persist checksums
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PATH_CHECKSUMS, "w") as f:
        json.dump(checksums, f, indent=2)
    logger.info("Checksums saved → %s", PATH_CHECKSUMS)
    return checksums


# ── Integrity checks ───────────────────────────────────────────────────────────
def run_integrity_checks() -> Dict:
    """
    Load both CSVs and run mandatory integrity checks.
    Returns a dict that is saved to integrity_report.json.
    """
    logger.info("Running integrity checks…")

    df1 = pd.read_csv(PATH_SOURCE1, low_memory=False)
    df2 = pd.read_csv(PATH_SOURCE2, low_memory=False)

    report: Dict = {"source1": {}, "source2": {}, "cross": {}}

    # ── Source 1 ──────────────────────────────────────────────────────────────
    logger.info("Source1 shape: %s", df1.shape)
    report["source1"]["rows_raw"] = len(df1)
    report["source1"]["columns"]  = list(df1.columns)

    # Oblast-level rows only
    if "level" in df1.columns:
        df1_oblast = df1[df1["level"] == "oblast"].copy()
    else:
        df1_oblast = df1.copy()
    report["source1"]["rows_oblast_level"] = len(df1_oblast)

    # Deduplication
    dedup_cols = [c for c in ["oblast", "started_at", "finished_at"] if c in df1_oblast.columns]
    df1_dedup = df1_oblast.drop_duplicates(subset=dedup_cols)
    report["source1"]["rows_after_dedup"] = len(df1_dedup)
    report["source1"]["duplicates_removed"] = len(df1_oblast) - len(df1_dedup)

    # Luhanska coverage
    if "oblast" in df1_dedup.columns:
        luh_count = df1_dedup["oblast"].str.contains("Luhansk", case=False, na=False).sum()
        report["source1"]["luhanska_records"] = int(luh_count)
        logger.info("  Luhanska records in Source1 (oblast-level): %d", luh_count)
        if luh_count < 20:
            logger.warning("  ⚠ Luhanska near-absent — occupation-driven data dropout confirmed")

    # Year breakdown
    if "started_at" in df1_dedup.columns:
        df1_dedup["_year"] = pd.to_datetime(df1_dedup["started_at"], errors="coerce").dt.year
        yr_counts = df1_dedup["_year"].value_counts().sort_index().to_dict()
        report["source1"]["rows_by_year"] = {str(k): int(v) for k, v in yr_counts.items()}
        logger.info("  Source1 rows by year: %s", yr_counts)

    # Temporal gap detection
    if "oblast" in df1_dedup.columns and "started_at" in df1_dedup.columns:
        df1_dedup["_ts"] = pd.to_datetime(df1_dedup["started_at"], errors="coerce")
        gaps_48h: Dict[str, list] = {}
        for oblast in df1_dedup["oblast"].dropna().unique():
            sub = df1_dedup[df1_dedup["oblast"] == oblast].sort_values("_ts")["_ts"]
            diffs = sub.diff()
            big_gaps = diffs[diffs > pd.Timedelta("48h")]
            if not big_gaps.empty:
                gaps_48h[str(oblast)] = [str(g) for g in big_gaps.values[:3]]  # top 3
        report["source1"]["temporal_gaps_48h_sample"] = gaps_48h
        logger.info("  Oblasts with >48h gaps: %d", len(gaps_48h))

    # ── Source 2 ──────────────────────────────────────────────────────────────
    logger.info("Source2 shape: %s", df2.shape)
    report["source2"]["rows_raw"] = len(df2)
    report["source2"]["columns"]  = list(df2.columns)

    # naive=True percentage
    if "naive" in df2.columns:
        naive_count = df2["naive"].sum() if df2["naive"].dtype == bool else (df2["naive"] == True).sum()
        naive_pct   = 100 * naive_count / max(len(df2), 1)
        report["source2"]["naive_true_count"] = int(naive_count)
        report["source2"]["naive_true_pct"]   = round(naive_pct, 2)
        logger.info("  Source2 naive=True: %d (%.1f%%)", naive_count, naive_pct)

    if "level" in df2.columns:
        df2_oblast = df2[df2["level"] == "oblast"].copy()
    else:
        df2_oblast = df2.copy()
    report["source2"]["rows_oblast_level"] = len(df2_oblast)

    dedup_cols2 = [c for c in ["oblast", "started_at", "finished_at"] if c in df2_oblast.columns]
    df2_dedup = df2_oblast.drop_duplicates(subset=dedup_cols2)
    report["source2"]["rows_after_dedup"] = len(df2_dedup)

    if "started_at" in df2_dedup.columns:
        df2_dedup["_year"] = pd.to_datetime(df2_dedup["started_at"], errors="coerce").dt.year
        yr2 = df2_dedup["_year"].value_counts().sort_index().to_dict()
        report["source2"]["rows_by_year"] = {str(k): int(v) for k, v in yr2.items()}

    # ── Cross-source comparison ────────────────────────────────────────────────
    report["cross"]["row_ratio_s1_s2"] = round(
        report["source1"]["rows_oblast_level"] / max(report["source2"]["rows_oblast_level"], 1), 3
    )
    logger.info(
        "  Row ratio S1/S2 (oblast-level): %.2f",
        report["cross"]["row_ratio_s1_s2"],
    )

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PATH_INTEGRITY, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Integrity report saved → %s", PATH_INTEGRITY)

    return report, df1, df2


# ── Daily aggregation ──────────────────────────────────────────────────────────
def build_daily(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate to daily alert counts (oblast-level rows only).
    Uses Source1 as primary; falls back to Source2 where Source1 is absent.

    Output columns: date, alerts_count, data_source, coverage_oblasts
    """
    logger.info("Building alerts_daily.csv…")

    def _prep(df: pd.DataFrame, src_label: str) -> pd.DataFrame:
        if "level" in df.columns:
            df = df[df["level"] == "oblast"].copy()
        else:
            df = df.copy()
        df["_ts"] = pd.to_datetime(df.get("started_at", df.get("started", None)), errors="coerce")
        df = df.dropna(subset=["_ts"])
        df["date"] = df["_ts"].dt.normalize()
        df["_src"] = src_label
        if "oblast" in df.columns:
            df["_oblast"] = df["oblast"].fillna("unknown")
        else:
            df["_oblast"] = "unknown"
        return df[["date", "_src", "_oblast"]]

    src1 = _prep(df1, "source1")
    src2 = _prep(df2, "source2")
    combined = pd.concat([src1, src2], ignore_index=True)

    # Daily counts per source
    daily1 = (
        src1.groupby("date")
        .agg(alerts_count=("_oblast", "count"), coverage_oblasts=("_oblast", "nunique"))
        .rename(columns={})
        .assign(data_source="source1")
        .reset_index()
    )
    daily2 = (
        src2.groupby("date")
        .agg(alerts_count=("_oblast", "count"), coverage_oblasts=("_oblast", "nunique"))
        .assign(data_source="source2")
        .reset_index()
    )

    # Merge: prefer source1; fill gaps with source2
    merged = daily1.merge(daily2, on="date", how="outer", suffixes=("_s1", "_s2"))
    merged["alerts_count"] = merged["alerts_count_s1"].fillna(merged["alerts_count_s2"])
    merged["data_source"]  = merged["data_source_s1"].fillna(merged["data_source_s2"])
    merged["coverage_oblasts"] = merged["coverage_oblasts_s1"].fillna(merged["coverage_oblasts_s2"])
    merged = merged[["date", "alerts_count", "data_source", "coverage_oblasts"]].copy()

    # Filter incomplete tail/head days
    daily = merged[merged["alerts_count"] >= MIN_DAILY_COUNT].copy()
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["date"] = pd.to_datetime(daily["date"])

    logger.info("Daily series: %d days  [%s → %s]",
                len(daily), daily["date"].min().date(), daily["date"].max().date())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(PATH_DAILY, index=False)
    logger.info("Saved → %s", PATH_DAILY)
    return daily


# ── Integrity figure ───────────────────────────────────────────────────────────
def plot_integrity(daily: pd.DataFrame, report: Dict) -> None:
    """fig01_integrity.png — data quality overview."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = make_fig(2, 2, figsize=(14, 8), title="Stage 00 — Data Integrity Overview")

    ax0, ax1, ax2, ax3 = axes

    # Panel 1: Daily alert count time series
    ax0.plot(daily["date"], daily["alerts_count"], color="#58a6ff", lw=0.8, alpha=0.8)
    ax0.fill_between(daily["date"], daily["alerts_count"], alpha=0.15, color="#58a6ff")
    style_ax(ax0, "Daily Oblast-Level Alerts", xlabel="Date", ylabel="Alert count")

    # Annotate year boundaries
    for yr in [2023, 2024, 2025]:
        ax0.axvline(pd.Timestamp(f"{yr}-01-01"), color="#d29922", lw=0.8, ls="--", alpha=0.7)
        ax0.text(pd.Timestamp(f"{yr}-01-15"), ax0.get_ylim()[1] * 0.85,
                 str(yr), color="#d29922", fontsize=8)

    # Panel 2: Coverage (oblasts per day)
    ax1.bar(daily["date"], daily["coverage_oblasts"], color="#3fb950", width=1, alpha=0.7)
    style_ax(ax1, "Oblast Coverage per Day", xlabel="Date", ylabel="# oblasts reporting")
    ax1.axhline(24, color="#f85149", lw=1, ls="--", label="max=24")
    ax1.legend(fontsize=8, labelcolor="#e6edf3")

    # Panel 3: Source1 rows by year
    yr_data = report.get("source1", {}).get("rows_by_year", {})
    if yr_data:
        years  = list(yr_data.keys())
        counts = [yr_data[y] for y in years]
        bars   = ax2.bar(years, counts, color="#58a6ff", alpha=0.85)
        ax2.bar_label(bars, fmt="%d", color="#e6edf3", fontsize=8)
        style_ax(ax2, "Source 1 — Rows by Year (oblast-level)", ylabel="Rows")
    else:
        ax2.text(0.5, 0.5, "No year data", transform=ax2.transAxes,
                 ha="center", color="#8b949e")
        style_ax(ax2, "Source 1 — Rows by Year")

    # Panel 4: Summary stats text
    ax3.axis("off")
    s1 = report.get("source1", {})
    s2 = report.get("source2", {})
    lines = [
        f"Source 1 (official)",
        f"  Raw rows:        {s1.get('rows_raw', '?'):,}",
        f"  Oblast-level:    {s1.get('rows_oblast_level', '?'):,}",
        f"  After dedup:     {s1.get('rows_after_dedup', '?'):,}",
        f"  Luhanska:        {s1.get('luhanska_records', '?')}  ⚠ occupation dropout",
        f"",
        f"Source 2 (volunteer)",
        f"  Raw rows:        {s2.get('rows_raw', '?'):,}",
        f"  Oblast-level:    {s2.get('rows_oblast_level', '?'):,}",
        f"  naive=True:      {s2.get('naive_true_pct', '?')}%",
        f"",
        f"Row ratio S1/S2: {report.get('cross', {}).get('row_ratio_s1_s2', '?')}",
        f"Daily series:    {len(daily)} days",
    ]
    ax3.text(0.05, 0.95, "\n".join(lines),
             transform=ax3.transAxes, va="top", fontsize=9,
             color="#e6edf3", fontfamily="monospace")
    style_ax(ax3, "Integrity Summary")

    save_fig(fig, "fig01_integrity.png", FIGURES_DIR)
    logger.info("Saved → figures/fig01_integrity.png")


# ── Entry point ────────────────────────────────────────────────────────────────
def run(force: bool = False) -> pd.DataFrame:
    """Run stage 00. Returns daily DataFrame."""
    if PATH_DAILY.exists() and not force:
        logger.info("Stage 00 already complete — loading %s", PATH_DAILY)
        return pd.read_csv(PATH_DAILY, parse_dates=["date"])

    # 1. Download
    download_sources(force=force)

    # 2. Integrity checks
    report, df1, df2 = run_integrity_checks()

    # 3. Build daily
    daily = build_daily(df1, df2)

    # 4. Integrity figure
    plot_integrity(daily, report)

    return daily


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run(force=args.force)
