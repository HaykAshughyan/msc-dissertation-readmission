"""Feature engineering for the readmission cohort.

CRISP-DM: Data Preparation (step 2 of 2). Takes data/interim/cohort.csv and
produces the frozen feature set plus the fixed patient-level train/test split.

Design decisions (each traceable to docs/01_data_understanding.md):

- DROP 'weight' (96.9% missing) and 'payer_code' (39.6% missing and
  non-clinical); drop identifier and label columns from the feature list.
- 'Not measured' IS a signal in clinical data: max_glu_serum / A1Cresult keep
  their missingness as an explicit 'Not_measured' category; race and
  medical_specialty get an explicit 'Unknown' category. No blind imputation.
- ICD-9 diagnosis codes (diag_1/2/3, ~700 distinct values) are grouped into
  the 9 clinical categories of Strack et al. (2014) so models see clinically
  meaningful, non-sparse groups.
- Admission/discharge/source ID codes are collapsed into small named groups
  (per IDS_mapping.csv), with all NULL/'Not Available'/'Not Mapped' codes
  pooled as 'Unknown'.
- The age bracket string (e.g. '[70-80)') becomes its numeric midpoint (75).
- Drug columns that never vary in the cohort are dropped (zero information);
  two aggregate features are added: number of active diabetes medications and
  number of dose changes — medication change is predictive per Strack et al.
- Categorical columns are saved as strings, NOT one-hot encoded here:
  encoding belongs inside the model pipeline (fit on the training fold only).
- Split: stratified 80/20 with the global seed. One row per patient, so this
  is a patient-level split by construction.

Outputs:
    data/processed/train.csv, data/processed/test.csv
    reports/feature_dictionary.csv  (name, type, cardinality, description)

Run:
    python -m src.features.build_features
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    INTERIM_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_SIZE,
)

COHORT_CSV = INTERIM_DIR / "cohort.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
DICTIONARY_CSV = REPORTS_DIR / "feature_dictionary.csv"

# Kept in the saved files but never used as features: patient_nbr for
# traceability, target as the label. encounter_id and the raw 'readmitted'
# column (which encodes the target) are dropped from the files entirely so
# they cannot leak into a model by accident.
ID_AND_LABEL_COLS = ["patient_nbr", "target"]

# Dropped for missingness / non-clinical content (see module docstring),
# plus the encounter identifier and the raw label source.
DROP_COLS = ["weight", "payer_code", "encounter_id", "readmitted"]

# Age bracket -> numeric midpoint.
AGE_MIDPOINTS = {f"[{lo}-{lo + 10})": lo + 5 for lo in range(0, 100, 10)}

# IDS_mapping.csv groupings. Codes meaning NULL / Not Available / Not Mapped
# are pooled as 'Unknown'; rare clinically similar codes share a group.
ADMISSION_TYPE_GROUPS = {
    1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn",
    5: "Unknown", 6: "Unknown", 7: "Trauma", 8: "Unknown",
}
DISCHARGE_GROUPS = {
    1: "Home",
    6: "Home_with_health_service", 8: "Home_with_health_service",
    7: "Left_AMA",
    18: "Unknown", 25: "Unknown", 26: "Unknown",
    # remaining codes = transfer to another facility / other care setting
}
ADMISSION_SOURCE_GROUPS = {
    1: "Referral", 2: "Referral", 3: "Referral",
    7: "Emergency_room",
    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
    18: "Transfer", 19: "Transfer", 22: "Transfer", 25: "Transfer",
    26: "Transfer",
    9: "Unknown", 15: "Unknown", 17: "Unknown", 20: "Unknown", 21: "Unknown",
}

# Strack et al. (2014) ICD-9 grouping for the three diagnosis columns.
ICD9_GROUPS = [
    ((390, 459), "Circulatory"), ((785, 785), "Circulatory"),
    ((460, 519), "Respiratory"), ((786, 786), "Respiratory"),
    ((520, 579), "Digestive"), ((787, 787), "Digestive"),
    ((250, 250), "Diabetes"),
    ((800, 999), "Injury"),
    ((710, 739), "Musculoskeletal"),
    ((580, 629), "Genitourinary"), ((788, 788), "Genitourinary"),
    ((140, 239), "Neoplasms"),
]


def _section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def icd9_group(code: object) -> str:
    """Map a raw ICD-9 code string to a Strack et al. clinical group."""
    if pd.isna(code):
        return "Missing"
    text = str(code)
    if text.startswith(("V", "E")):  # supplementary / external-cause codes
        return "Other"
    try:
        value = float(text)
    except ValueError:
        return "Other"
    for (lo, hi), group in ICD9_GROUPS:
        if lo <= value < hi + 1:
            return group
    return "Other"


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    _section("FEATURE ENGINEERING")
    out = df.drop(columns=DROP_COLS)
    print(f"Dropped (missingness / non-clinical): {DROP_COLS}")

    # Age bracket -> numeric midpoint.
    out["age"] = out["age"].map(AGE_MIDPOINTS)

    # 'Not measured' as an explicit category; 'Unknown' for absent values.
    # NOTE: the label must not be "None" — pandas parses the string "None"
    # back to NaN when the CSV is re-read, silently undoing the fill.
    out["max_glu_serum"] = out["max_glu_serum"].fillna("Not_measured")
    out["A1Cresult"] = out["A1Cresult"].fillna("Not_measured")
    out["race"] = out["race"].fillna("Unknown")
    out["medical_specialty"] = out["medical_specialty"].fillna("Unknown")

    # Collapse admission/discharge/source codes into named groups.
    out["admission_type"] = out["admission_type_id"].map(
        ADMISSION_TYPE_GROUPS).fillna("Unknown")
    out["discharge_disposition"] = out["discharge_disposition_id"].map(
        DISCHARGE_GROUPS).fillna("Transferred_or_other")
    out["admission_source"] = out["admission_source_id"].map(
        ADMISSION_SOURCE_GROUPS).fillna("Other")
    out = out.drop(columns=["admission_type_id", "discharge_disposition_id",
                            "admission_source_id"])

    # Diagnosis codes -> clinical groups.
    for col in ("diag_1", "diag_2", "diag_3"):
        out[col] = out[col].map(icd9_group)
    print("Grouped diag_1/2/3 into Strack et al. ICD-9 categories:")
    print(out["diag_1"].value_counts().to_string())

    # Medication columns: aggregates first, then prune constant columns.
    drug_cols = [c for c in out.columns
                 if out[c].dropna().isin(["No", "Steady", "Up", "Down"]).all()
                 and out[c].nunique() > 0 and c not in ("change",)]
    out["n_active_meds"] = (out[drug_cols] != "No").sum(axis=1)
    out["n_med_dose_changes"] = out[drug_cols].isin(["Up", "Down"]).sum(axis=1)
    constant = [c for c in drug_cols if out[c].nunique() == 1]
    out = out.drop(columns=constant)
    print(f"\nDrug columns kept: {len(drug_cols) - len(constant)}, "
          f"dropped as constant: {constant}")

    # Simple binary flags.
    out["change"] = (out["change"] == "Ch").astype(int)
    out["diabetesMed"] = (out["diabetesMed"] == "Yes").astype(int)

    n_features = out.shape[1] - len(
        [c for c in ID_AND_LABEL_COLS if c in out.columns])
    print(f"\nFrozen feature set: {n_features} features for {len(out):,} "
          f"patients")
    return out


def split_and_save(df: pd.DataFrame) -> None:
    _section("PATIENT-LEVEL TRAIN/TEST SPLIT")
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["target"],
        random_state=RANDOM_SEED,
    )
    for name, part, path in (("train", train, TRAIN_CSV),
                             ("test", test, TEST_CSV)):
        part.to_csv(path, index=False)
        print(f"{name}: {len(part):,} rows, positive rate "
              f"{part['target'].mean() * 100:.1f}%  -> {path}")
    overlap = set(train["patient_nbr"]) & set(test["patient_nbr"])
    print(f"Patients in both sets (must be 0): {len(overlap)}")
    assert not overlap, "Patient leakage across the split!"


def save_dictionary(df: pd.DataFrame) -> None:
    """Write reports/feature_dictionary.csv describing the frozen features."""
    rows = []
    for col in df.columns:
        if col in ID_AND_LABEL_COLS and col != "target":
            continue
        kind = ("label" if col == "target"
                else "numeric" if pd.api.types.is_numeric_dtype(df[col])
                else "categorical")
        rows.append({
            "feature": col,
            "type": kind,
            "n_unique": df[col].nunique(),
            "example": df[col].iloc[0],
        })
    pd.DataFrame(rows).to_csv(DICTIONARY_CSV, index=False)
    print(f"Feature dictionary ({len(rows)} rows): {DICTIONARY_CSV}")


def main() -> None:
    df = pd.read_csv(COHORT_CSV, low_memory=False)
    df = engineer(df)
    split_and_save(df)
    save_dictionary(df)
    _section("DONE")


if __name__ == "__main__":
    main()
