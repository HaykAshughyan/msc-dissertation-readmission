# Step-by-step guide: Data Acquisition & Exploratory Data Analysis

**CRISP-DM phase:** Data Understanding
**Dataset:** UCI "Diabetes 130-US Hospitals for years 1999–2008"
**Status:** complete. This document explains *what we did, why, and what each
finding means for the dissertation.* Every number below is reproducible by
running the scripts named in each step.

---

## Why this phase matters

Before building any model you must understand the data: its size, its target,
what is missing, and which records don't belong. Skipping this is how projects
end up with silent data leakage or a mis-defined outcome — exactly the kind of
flaw the past dissertation we reviewed was criticised for. Everything here feeds
directly into the next phase (cohort definition and feature engineering).

---

## Step 1 — Data acquisition

### 1.1 Which dataset, and why

We use the **UCI Diabetes 130-US Hospitals** dataset. The decision path:

- **MIMIC-IV** was the original first choice but requires PhysioNet
  credentialing (CITI training + a signed Data Use Agreement + a waiting
  period). We chose not to take on that friction for this project.
- No *better* freely accessible, patient-level readmission dataset exists:
  government sources (CMS/data.gov) are hospital-level aggregates, HCUP's
  Nationwide Readmissions Database is paid, and Kaggle "readmission" datasets
  are either synthetic or re-uploads of this same UCI data.
- **UCI Diabetes 130 is the documented contingency from the portfolio**, it is
  fully open (no credentialing), and — decisively — it is the *exact* dataset
  used by our closest reference paper, **Emi-Johnson & Nkrumah (2025)**. That
  gives us peer-reviewed precedent and directly comparable benchmarks.

> **Write-up note for the dissertation:** frame this in Methodology as a
> deliberate, reasoned dataset selection (open, reproducible, peer-validated),
> and record the switch from MIMIC-IV in the meetings log as *activating a
> pre-planned contingency*, not an unplanned deviation.

### 1.2 Provenance

- Source: UCI Machine Learning Repository, dataset #296.
- Original data descriptor: **Strack et al. (2014)** — add to the reference list.
- Coverage: 130 US hospitals, admissions from **1999–2008**, diabetic
  inpatients aged 18+.
- Licence: open (UCI), freely redistributable — so, unlike MIMIC, there are no
  Data Use Agreement constraints.

### 1.3 How it was downloaded (reproducible)

Script: `src/data/download_uci.py`. It fetches the official UCI zip and extracts
two files into `data/raw/uci_diabetes/`:

- `diabetic_data.csv` — the encounters (the data we model on).
- `IDS_mapping.csv` — lookups decoding the numeric admission/discharge codes.

Raw data is **git-ignored** (never committed) — good practice we adopt now so
the habit is in place regardless of dataset.

---

## Step 2 — Exploratory Data Analysis

Script: `src/eda.py` (run with `python -m src.eda`). It prints a written summary
and saves four figures to `reports/figures/`. Findings below.

### 2.1 Shape and the repeat-patient problem

- **101,766 encounters × 50 columns.**
- **71,518 unique patients** — meaning **30,248 rows (29.7%) are repeat visits
  by a patient already in the data.**

**Why this matters (a key methodological point):** if we split into train/test
at the *encounter* level, the same patient can land in both sets, and the model
can "recognise" them — inflating the score. This is a subtle **data leakage**
that Emi-Johnson & Nkrumah did *not* control for. Our plan to **de-duplicate to
one encounter per patient** is therefore both a correctness fix and a genuine
methodological contribution over the prior work.
→ Figure: none (reported numerically).

### 2.2 The target: 30-day readmission

The raw `readmitted` column has three values:

| Value | Meaning | Count |
|-------|---------|-------|
| `NO`  | not readmitted | 54,864 |
| `>30` | readmitted after 30 days | 35,545 |
| `<30` | **readmitted within 30 days (our positive class)** | 11,357 |

We define the **binary target = 1 if `<30`, else 0**. This gives a **positive
rate of 11.2%** — a strongly **imbalanced** problem.

**Consequences we carry forward:**
- Plain accuracy is misleading (predicting "never readmitted" scores ~89%).
- We will report **AUPRC alongside AUROC**, and address imbalance explicitly
  (class weights / SMOTE on the training fold only, plus threshold tuning).

→ Figure: `01_target_balance.png`

### 2.3 Missing values

Missingness is coded as `?` in the raw file (we read it as proper `NaN`):

| Column | % missing | Planned handling |
|--------|-----------|------------------|
| `weight` | 96.9% | **Drop** — too sparse to be useful |
| `max_glu_serum` | 94.7% | Treat "not measured" as its own category (the absence is itself informative) |
| `A1Cresult` | 83.3% | Same — "not tested" is a meaningful signal |
| `medical_specialty` | 49.1% | Explicit **"Unknown"** category, not imputed |
| `payer_code` | 39.6% | Explicit "Unknown" (and possibly dropped as non-clinical) |
| `race` | 2.2% | "Unknown" category |
| `diag_1/2/3` | 0–1.4% | Drop the few rows missing the primary diagnosis |

**Principle:** for clinical data, *the fact that something wasn't measured is
often informative* — so we prefer an explicit "missing" category over blind
mean/mode imputation. This reasoning belongs in the Methodology chapter.

→ Figure: `02_missingness.png`

### 2.4 Records to exclude (cohort hygiene)

Using `discharge_disposition_id`, **2,423 encounters (2.4%)** ended in **death
or transfer to hospice** (codes 11, 13, 14, 19, 20, 21). These patients
*cannot* be readmitted, so including them would distort the label. They will be
**removed in the cohort step** — a standard, defensible exclusion also used by
Strack et al. and Emi-Johnson.

→ Figure: none (reported numerically).

### 2.5 Numeric features — sanity check

All eight numeric features have sensible, non-corrupt ranges:

| Feature | mean | min | max | Reading |
|---------|------|-----|-----|---------|
| `time_in_hospital` | 4.4 | 1 | 14 | length of stay in days — plausible |
| `num_lab_procedures` | 43.1 | 1 | 132 | |
| `num_procedures` | 1.3 | 0 | 6 | |
| `num_medications` | 16.0 | 1 | 81 | |
| `number_outpatient` | 0.37 | 0 | 42 | prior-year utilisation (right-skewed) |
| `number_emergency` | 0.20 | 0 | 76 | prior-year utilisation (right-skewed) |
| `number_inpatient` | 0.64 | 0 | 21 | prior-year utilisation (right-skewed) |
| `number_diagnoses` | 7.4 | 1 | 16 | comorbidity burden |

The utilisation counts are heavily right-skewed (most patients 0, a few very
high) — worth noting for scaling decisions later.

→ Figure: `03_numeric_distributions.png`

### 2.6 A real predictive signal (validation)

We checked 30-day readmission rate against **prior inpatient visits**:

| Prior inpatient visits | 0 | 1 | 2 | 3 | 4+ |
|------------------------|---|---|---|---|-----|
| Readmission rate | 8.4% | 12.9% | 17.4% | 20.3% | **30.7%** |

A clean **monotonic rise** — patients with more past admissions are far more
likely to be readmitted. This confirms the literature's finding that **prior
utilisation is among the strongest predictors**, and reassures us the data
carries genuine signal before we model anything.

→ Figure: `04_readmission_by_prior_inpatient.png`

---

## What this phase decided for the next one

The EDA directly sets up the **cohort definition** (next step):

1. **De-duplicate** to one encounter per patient (fixes leakage — §2.1).
2. **Exclude** death/hospice discharges (§2.4).
3. **Binary label** = readmitted `<30` days (§2.2).
4. **Missing-data plan** as tabled in §2.3.
5. **Imbalance-aware evaluation** (AUROC + AUPRC + threshold tuning) because of
   the 11.2% positive rate (§2.2).

## Reproduce everything

```bash
conda activate readmission
python -m src.data.download_uci   # Step 1
python -m src.eda                 # Step 2 (prints summary, writes figures)
```
