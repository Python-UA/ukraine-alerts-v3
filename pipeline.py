#!/usr/bin/env python3
"""
pipeline.py — Ukraine Air-Raid Alerts Pipeline v2
Single entry point for the full 13-stage analytical workflow.

Usage:
    python pipeline.py                        # run all stages
    python pipeline.py --stages 0,1,2         # run specific stages
    python pipeline.py --stages 0-6           # run range of stages
    python pipeline.py --force                # re-run all regardless of cache
    python pipeline.py --stages 3 --force     # re-run specific stage
    python pipeline.py --csv /path/to/src     # use pre-downloaded CSVs
    python pipeline.py --out /path/to/output  # override output directory
    python pipeline.py --dry-run              # show plan, don't execute
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Set

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from utils import get_logger
import config as cfg

logger = get_logger("pipeline", level=logging.INFO)

STAGE_NAMES = {
    0:  "Data Acquisition & Integrity",
    1:  "Data Harmonization & Feature Engineering",
    2:  "Pre-Registration (FREEZE BEFORE ANY TESTS)",
    3:  "Descriptive Analysis (H01/H02/H03)",
    4:  "Stationarity & Decomposition (H05)",
    5:  "Spatial Analysis (H04/H06/H07)",
    6:  "Feature Matrix Engineering",
    7:  "Individual Models (H08/H11)",
    8:  "Ensemble Stacking (H09)",
    9:  "Conformal Prediction (H10)",
    10: "SHAP Feature Importance",
    11: "Chronos Zero-Shot Benchmark",
    12: "Final Report & Metrics",
}

STAGE_DEPENDENCIES = {
    0: [],
    1: [0],
    2: [1],
    3: [2],
    4: [2, 3],
    5: [2, 3],
    6: [4, 5],
    7: [6],
    8: [7],
    9: [8],
    10: [7],
    11: [7],
    12: [9, 10, 11],
}


def parse_stages(spec: Optional[str]) -> Set[int]:
    """Parse stage specification string into a set of stage IDs.
    Supports: 'all', '0,1,3', '0-6', '3'
    """
    if spec is None or spec.lower() == "all":
        return set(range(13))
    stages: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            stages.update(range(int(lo), int(hi) + 1))
        else:
            stages.add(int(part))
    return stages


def check_stage_outputs(stage_id: int) -> bool:
    """Return True if stage appears already completed (skip-guard)."""
    checks = {
        0:  cfg.PATH_DAILY.exists(),
        1:  cfg.PATH_CLEAN.exists(),
        2:  cfg.PATH_PREREG.exists() and (cfg.RESULTS_DIR / "preregistration_hash.json").exists(),
        3:  all((cfg.RESULTS_DIR / f).exists() for f in ["h01_shapiro.json", "h02_frontline.json", "h03_hourly.json"]),
        4:  (cfg.RESULTS_DIR / "h05_stationarity.json").exists(),
        5:  all((cfg.RESULTS_DIR / f).exists() for f in ["h04_moran.json", "h06_clusters.json", "h07_granger.json"]),
        6:  cfg.PATH_FEATURES.exists(),
        7:  (cfg.RESULTS_DIR / "model_selection.json").exists(),
        8:  (cfg.RESULTS_DIR / "ensemble_weights.json").exists(),
        9:  (cfg.RESULTS_DIR / "h10_conformal.json").exists(),
        10: (cfg.RESULTS_DIR / "shap_importance.json").exists(),
        11: (cfg.RESULTS_DIR / "chronos_benchmark.json").exists(),
        12: (cfg.REPORTS_DIR / "stage12_complete.json").exists(),
    }
    return checks.get(stage_id, False)


def run_stage(stage_id: int, force: bool = False) -> bool:
    """Run a single stage. Returns True on success, False on failure."""
    name = STAGE_NAMES[stage_id]
    logger.info("=" * 60)
    logger.info("STAGE %02d — %s", stage_id, name)
    logger.info("=" * 60)

    if not force and check_stage_outputs(stage_id):
        logger.info("Stage %02d already complete — skipping (use --force to re-run)", stage_id)
        return True

    t0 = time.time()
    try:
        if stage_id == 0:
            from stages.s00_download import run
            run(force=force)
        elif stage_id == 1:
            from stages.s01_harmonize import run
            run(force=force)
        elif stage_id == 2:
            from stages.s02_preregister import run
            run(force=False)  # never force: breaks frozen pre-reg guarantee
        elif stage_id == 3:
            from stages.s03_descriptive import run
            run(force=force)
        elif stage_id == 4:
            from stages.s04_stationarity import run
            run(force=force)
        elif stage_id == 5:
            from stages.s05_spatial import run
            run(force=force)
        elif stage_id == 6:
            from stages.s06_features import run
            run(force=force)
        elif stage_id == 7:
            from stages.s07_models import run
            run(force=force)
        elif stage_id == 8:
            from stages.s08_ensemble import run
            run(force=force)
        elif stage_id == 9:
            from stages.s09_conformal import run
            run(force=force)
        elif stage_id == 10:
            from stages.s10_shap import run
            run(force=force)
        elif stage_id == 11:
            from stages.s11_chronos import run
            run(force=force)
        elif stage_id == 12:
            from stages.s12_report import run
            run(force=force)

        elapsed = time.time() - t0
        logger.info("Stage %02d COMPLETE in %.1f s", stage_id, elapsed)
        return True

    except KeyboardInterrupt:
        logger.warning("Stage %02d interrupted by user", stage_id)
        return False
    except Exception as exc:
        logger.error("Stage %02d FAILED: %s", stage_id, exc, exc_info=True)
        return False


def resolve_execution_order(requested: Set[int]) -> List[int]:
    """
    Return stages to run in topological order, respecting STAGE_DEPENDENCIES.
    Always includes pre-registration (stage 2) first if any test stage is requested.
    """
    # Always run stage 2 before any of 3-12
    if requested & set(range(3, 13)):
        requested.add(2)
    # Sort by natural order (dependencies already in ascending order)
    return sorted(requested)


def print_plan(stages: List[int], force: bool) -> None:
    """Print execution plan."""
    logger.info("")
    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║        Ukraine Air-Raid Alerts Pipeline v2               ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")
    logger.info("")
    logger.info("Execution plan (%d stages, force=%s):", len(stages), force)
    for sid in stages:
        status = "✓ cached" if (check_stage_outputs(sid) and not force) else "→ will run"
        logger.info("  S%02d  %-42s  %s", sid, STAGE_NAMES[sid], status)
    logger.info("")


def install_dependencies() -> None:
    """Attempt to install critical missing dependencies."""
    required = {
        "pandas": "pandas>=2.0",
        "numpy": "numpy>=1.24",
        "scipy": "scipy>=1.11",
        "statsmodels": "statsmodels>=0.14",
        "sklearn": "scikit-learn>=1.3",
        "matplotlib": "matplotlib>=3.7",
        "ruptures": "ruptures>=1.1",
    }
    optional = {
        "pmdarima": "pmdarima>=2.0",
        "lightgbm": "lightgbm>=4.0",
        "prophet": "prophet>=1.1",
        "shap": "shap>=0.42",
    }
    import importlib, subprocess

    missing_required = []
    missing_optional = []
    for mod, pkg in required.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing_required.append(pkg)
    for mod, pkg in optional.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing_optional.append(pkg)

    if missing_required:
        logger.info("Installing required packages: %s", missing_required)
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "--break-system-packages", "--quiet",
        ] + missing_required)

    if missing_optional:
        logger.warning(
            "Optional packages not installed: %s\n"
            "  Install with: pip install %s",
            missing_optional, " ".join(missing_optional),
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ukraine Air-Raid Alerts Pipeline v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--stages",
        default="all",
        help="Stages to run: 'all', '0,1,3', '0-6', or single number (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run stages even if outputs already exist",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan without running",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to directory containing pre-downloaded CSVs (skips download)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Override base output directory",
    )
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="Auto-install missing pip packages before running",
    )

    args = parser.parse_args()

    # Override output dir if requested
    if args.out:
        out_dir = Path(args.out)
        cfg.DATA_DIR    = out_dir / "data"
        cfg.RESULTS_DIR = out_dir / "results"
        cfg.FIGURES_DIR = out_dir / "figures"
        cfg.REPORTS_DIR = out_dir / "reports"
        cfg.MODELS_DIR  = out_dir / "models"
        logger.info("Output directory overridden → %s", out_dir)

    # Pre-stage: copy CSVs if provided
    if args.csv:
        src = Path(args.csv)
        cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
        import shutil
        for fname in ["alerts_source1.csv", "alerts_source2.csv",
                      "official_data_en.csv", "volunteer_data_en.csv"]:
            src_file = src / fname
            if src_file.exists():
                dst = cfg.DATA_DIR / (fname if "source" in fname else
                                      ("alerts_source1.csv" if "official" in fname else "alerts_source2.csv"))
                shutil.copy(src_file, dst)
                logger.info("Copied %s → %s", src_file, dst)

    # Install deps
    if args.install_deps:
        install_dependencies()

    # Parse and resolve stages
    requested = parse_stages(args.stages)
    ordered   = resolve_execution_order(requested)

    print_plan(ordered, args.force)

    if args.dry_run:
        logger.info("DRY RUN — no stages executed")
        return 0

    # Execute
    failed: List[int] = []
    for sid in ordered:
        ok = run_stage(sid, force=args.force)
        if not ok:
            failed.append(sid)
            logger.error("Pipeline halted at Stage %02d", sid)
            break  # stop on first failure to preserve causal ordering

    logger.info("")
    if not failed:
        logger.info("✅ Pipeline complete — all %d stages succeeded", len(ordered))
        logger.info("   Figures: %s", cfg.FIGURES_DIR)
        logger.info("   Reports: %s", cfg.REPORTS_DIR)
        logger.info("   Models:  %s", cfg.MODELS_DIR)
        return 0
    else:
        logger.error("❌ Pipeline FAILED at stage(s): %s", failed)
        return 1


if __name__ == "__main__":
    sys.exit(main())
