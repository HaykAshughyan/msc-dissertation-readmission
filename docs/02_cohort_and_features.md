# Step-by-step guide: Cohort Definition & Feature Engineering

**CRISP-DM phase:** Data Preparation
**Status:** complete — the feature set is **frozen** as of 17 July 2026 (the
end-of-July milestone from the portfolio time plan). Every number below is
reproducible by running the two scripts named in each step.

---

## Why this phase matters

This is where the dissertation's main methodological claims are actually
implemented: leakage prevention, a defensible cohort, and honest handling of
missing data. Emi-Johnson & Nkrumah (2025) — our closest reference, on this
exact dataset — did **not** de-duplicate patients before splitting, which is a
leakage risk we fix here. That fix is a stated contribution of this project.

---

## Step 1 — Cohort definition

Script: `src/features/cohort.py` (run with `python -m src.features.cohort`).
Input: `data/raw/uci_diabetes/diabetic_data.csv` → output:
`data/interim/cohort.csv`.

Exclusions are applied in a fixed, reported order so the flow can be drawn as
a cohort (CONSORT-style) diagram in the dissertation:

| Step | Rule | Rows removed | Rows left |
|---|---|---|---|
| — | Raw encounters | — | 101,766 |
| 1 | Discharge to death/hospice (codes 11, 13, 14, 19, 20, 21) — these patients **cannot** be readmitted | 2,423 | 99,343 |
| 2 | Missing primary diagnosis (`diag_1`) | 20 | 99,323 |
| 3 | Gender recorded as 'Unknown/Invalid' | 3 | 99,320 |
| 4 | De-duplicate to **one encounter per patient** (earliest, by `encounter_id`) | 29,341 | **69,979** |

**The label:** `target = 1` if `readmitted == '<30'`, else 0.

**Final cohort: 69,979 patients, 6,283 positive (9.0%).**

> **Write-up note:** the positive rate falls from 11.2% (encounter level) to
> 9.0% (patient level). This is expected — repeat encounters belong
> disproportionately to frequently readmitted patients, so keeping them
> inflates the base rate. Reporting at the patient level is the honest choice
> and should be stated explicitly when comparing against Emi-Johnson &
> Nkrumah's encounter-level figures.

**Why "earliest encounter"?** `encounter_id` increases with admission time, so
keeping the minimum per patient selects their first recorded admission — the
same convention as Strack et al. (2014), the dataset's descriptor paper.

---

## Step 2 — Feature engineering

Script: `src/features/build_features.py`
(run with `python -m src.features.build_features`).
Input: `data/interim/cohort.csv` → outputs: `data/processed/train.csv`,
`data/processed/test.csv`, `reports/feature_dictionary.csv`.

### 2.1 Columns dropped

| Column | Reason |
|---|---|
| `weight` | 96.9% missing — unusable |
| `payer_code` | 39.6% missing **and** non-clinical (insurance, not patient state) |
| `encounter_id`, `patient_nbr`, `readmitted` | identifiers / raw label — never features (`patient_nbr` is kept in the saved files for traceability but excluded via the feature dictionary) |
| `examide`, `citoglipton`, `glimepiride-pioglitazone` | constant in the cohort (zero information) |

### 2.2 Missing data — explicit categories, no blind imputation

The principle carried over from EDA: *in clinical data, the fact that
something was not measured is itself informative.*

| Column | Handling |
|---|---|
| `max_glu_serum`, `A1Cresult` | missing → `'None'` (= test not performed, a real clinical signal) |
| `race`, `medical_specialty` | missing → `'Unknown'` category |

### 2.3 Transformations

- **Age** — bracket string `'[70-80)'` → numeric midpoint `75` (ordinal
  information preserved, models see a number).
- **Diagnoses** (`diag_1/2/3`) — ~700 raw ICD-9 codes grouped into the nine
  clinical categories of Strack et al. (2014): Circulatory (21,391 primary),
  Other (12,124), Respiratory (9,491), Digestive (6,488), Diabetes (5,748),
  Injury (4,694), Musculoskeletal (4,064), Genitourinary (3,441), Neoplasms
  (2,538).
- **Admission type / discharge disposition / admission source** — numeric
  codes collapsed into small named groups per `IDS_mapping.csv` (e.g.
  Emergency / Urgent / Elective; Home / Home-with-health-service / Left AMA /
  Transferred), with all NULL / 'Not Available' / 'Not Mapped' codes pooled
  as `'Unknown'`.
- **Medications** — the 20 varying drug columns are kept as categorical
  (`No/Steady/Up/Down`); two aggregates added, both literature-motivated
  (medication change is predictive per Strack et al.):
  `n_active_meds` (count of drugs ≠ 'No') and `n_med_dose_changes`
  (count of 'Up'/'Down').
- **Flags** — `change` → 1 if regimen changed; `diabetesMed` → 1 if on any
  diabetes medication.

### 2.4 What is deliberately NOT done here

Categorical columns are saved **as strings, not one-hot encoded**. Encoding
belongs inside the model pipeline so that it is fitted on the training fold
only — the same rule that will apply to scaling and any resampling (SMOTE /
class weights). This keeps the frozen artefacts model-agnostic and
leakage-safe.

### 2.5 The frozen split

Stratified 80/20 with the global seed (`RANDOM_SEED = 42`,
`TEST_SIZE = 0.2` in `src/config.py`). One row per patient means this is a
**patient-level split by construction**; the script asserts zero patient
overlap.

| Set | Patients | Positive rate |
|---|---|---|
| train | 55,983 | 9.0% |
| test | 13,996 | 9.0% |

**The test set is now untouchable** until final evaluation. All model
selection and tuning happens by cross-validation inside the training set.

**Frozen feature set: 44 features** — full list with types and cardinalities
in `reports/feature_dictionary.csv`.

---

## What this phase decided for the next one

1. Models consume `data/processed/train.csv`; `target` is the label,
   `patient_nbr` is excluded from features.
2. Encoding/scaling/resampling go inside an sklearn `Pipeline`, fitted per
   fold — never on the test set.
3. The 9.0% positive rate confirms the evaluation plan: AUPRC alongside
   AUROC, class weighting, threshold tuning.
4. Benchmarks to beat (same data, Emi-Johnson & Nkrumah 2025): LR 0.642,
   RF 0.630, XGBoost 0.667, DNN 0.579 — noting their encounter-level split
   when comparing.

## Reproduce everything

```bash
conda activate readmission
python -m src.features.cohort           # Step 1: cohort.csv
python -m src.features.build_features   # Step 2: train/test + dictionary
```
