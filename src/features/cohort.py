"""Cohort definition for the UCI Diabetes 130-US Hospitals dataset.

CRISP-DM: Data Preparation (step 1 of 2). Turns the raw encounter file into a
clean modelling cohort by applying, in order:

    1. EXCLUDE encounters ending in death or hospice — those patients cannot
       be readmitted, so keeping them would corrupt the label.
    2. EXCLUDE encounters missing the primary diagnosis (diag_1) and the
       handful of 'Unknown/Invalid' gender rows.
    3. DE-DUPLICATE to one encounter per patient, keeping each patient's
       earliest encounter (lowest encounter_id — IDs increase with time).
       This prevents the same patient landing in both train and test, the
       leakage flaw identified in Emi-Johnson & Nkrumah (2025).
    4. LABEL: binary target = 1 if readmitted within 30 days ('<30'), else 0.

Output: data/interim/cohort.csv (one row per patient, with 'target' column).

Run:
    python -m src.features.cohort
"""
from __future__ import annotations

import pandas as pd

from src.config import EXPIRED_HOSPICE_DISPOSITIONS, INTERIM_DIR, RAW_DIR

RAW_CSV = RAW_DIR / "uci_diabetes" / "diabetic_data.csv"
COHORT_CSV = INTERIM_DIR / "cohort.csv"


def _section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def _report(step: str, before: int, after: int) -> None:
    print(f"{step}: {before:,} -> {after:,}  (removed {before - after:,})")


def build_cohort() -> pd.DataFrame:
    _section("COHORT DEFINITION")
    df = pd.read_csv(RAW_CSV, na_values="?", low_memory=False)
    print(f"Raw encounters: {len(df):,}")

    # 1. Death/hospice discharges cannot be readmitted.
    n = len(df)
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_HOSPICE_DISPOSITIONS)]
    _report("Exclude death/hospice discharges", n, len(df))

    # 2a. Primary diagnosis is required for the diagnosis-group features.
    n = len(df)
    df = df[df["diag_1"].notna()]
    _report("Exclude missing primary diagnosis", n, len(df))

    # 2b. Three rows carry 'Unknown/Invalid' gender — too few to model.
    n = len(df)
    df = df[df["gender"] != "Unknown/Invalid"]
    _report("Exclude unknown/invalid gender", n, len(df))

    # 3. One encounter per patient (earliest), so no patient can appear on
    # both sides of the train/test split.
    n = len(df)
    df = df.sort_values("encounter_id").drop_duplicates(
        subset="patient_nbr", keep="first"
    )
    _report("De-duplicate to first encounter per patient", n, len(df))

    # 4. Binary label.
    df = df.copy()
    df["target"] = (df["readmitted"] == "<30").astype(int)
    rate = df["target"].mean()
    print(f"\nFinal cohort: {len(df):,} patients")
    print(f"Positive (readmitted <30d): {df['target'].sum():,} "
          f"({rate * 100:.1f}%)")
    return df


def main() -> None:
    df = build_cohort()
    COHORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(COHORT_CSV, index=False)
    print(f"\nSaved: {COHORT_CSV}")


if __name__ == "__main__":
    main()
