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

# Discharge disposition codes that must be EXCLUDED from a readmission cohort:
# a patient who died or was sent to hospice cannot be "readmitted", so leaving
# them in would bias the label. (Codes per the dataset's IDS_mapping.)
EXPIRED_HOSPICE_DISPOSITIONS = {11, 13, 14, 19, 20, 21}

# --- Evaluation protocol -----------------------------------------------------
# Hold-out fraction for the patient-level test set. Fixed here (with the seed)
# so every experiment sees the identical split.
TEST_SIZE = 0.2
