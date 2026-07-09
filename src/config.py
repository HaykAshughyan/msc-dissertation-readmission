"""Central configuration: paths, random seed, and shared constants.

Importing paths from one place keeps the pipeline reproducible and avoids
hard-coded absolute paths scattered through notebooks.
"""
from __future__ import annotations

from pathlib import Path

# --- Reproducibility -------------------------------------------------------
# A single seed used everywhere (train/test splits, model initialisation,
# resampling) so that every run is repeatable.
RANDOM_SEED = 42

# --- Paths -----------------------------------------------------------------
# Resolved relative to this file, so the project works regardless of where
# it is checked out.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Problem definition ----------------------------------------------------
# The prediction target: unplanned all-cause readmission within this window.
READMISSION_WINDOW_DAYS = 30
