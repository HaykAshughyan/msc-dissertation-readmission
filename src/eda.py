"""Exploratory data analysis for the UCI Diabetes 130-US Hospitals dataset.

CRISP-DM: Data Understanding. Produces a written summary to stdout and saves
figures to reports/figures/. Nothing here modifies the raw data; this stage is
purely for understanding what we have before defining the cohort.

Run:
    python -m src.eda
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: save figures, do not open windows

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, RAW_DIR

sns.set_theme(style="whitegrid")

RAW_CSV = RAW_DIR / "uci_diabetes" / "diabetic_data.csv"
MAPPING_CSV = RAW_DIR / "uci_diabetes" / "IDS_mapping.csv"

# Discharge disposition codes that must be EXCLUDED from a readmission cohort:
# a patient who died or was sent to hospice cannot be "readmitted", so leaving
# them in would bias the label. (Codes per the dataset's IDS_mapping.)
EXPIRED_HOSPICE_DISPOSITIONS = {11, 13, 14, 19, 20, 21}


def _section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load() -> pd.DataFrame:
    # '?' is the dataset's missing-value marker; read it as a real NaN.
    # low_memory=False avoids mixed-dtype chunk warnings on the ICD code cols.
    return pd.read_csv(RAW_CSV, na_values="?", low_memory=False)


def summarise_shape(df: pd.DataFrame) -> None:
    _section("1. DATASET SHAPE")
    print(f"Rows (encounters): {len(df):,}")
    print(f"Columns:           {df.shape[1]}")
    print(f"Unique patients:   {df['patient_nbr'].nunique():,}")
    dup = len(df) - df["patient_nbr"].nunique()
    print(f"Repeat encounters: {dup:,} rows are additional visits by an "
          f"already-seen patient ({dup / len(df) * 100:.1f}%)")
    print("  -> These repeats are why we must de-duplicate to one encounter per")
    print("     patient before splitting, or the same person leaks across")
    print("     train and test sets (a flaw in some prior work on this data).")


def summarise_target(df: pd.DataFrame) -> None:
    _section("2. TARGET: 30-DAY READMISSION")
    print("Raw 'readmitted' values:")
    print(df["readmitted"].value_counts().to_string())

    y = (df["readmitted"] == "<30").astype(int)
    rate = y.mean()
    print(f"\nBinary target (<30 days = positive): {y.sum():,} positive of "
          f"{len(y):,}")
    print(f"Positive rate: {rate * 100:.1f}%  -> strong class imbalance, so we "
          f"will report AUPRC alongside AUROC and address imbalance explicitly.")

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = pd.Series({"Not readmitted <30d": (y == 0).sum(),
                        "Readmitted <30d": (y == 1).sum()})
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
                legend=False, ax=ax, palette="Blues_d")
    ax.set_xlabel("")
    ax.set_ylabel("Encounters")
    ax.set_title(f"Target class balance (positive = {rate * 100:.1f}%)")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_target_balance.png", dpi=150)
    plt.close(fig)


def summarise_missingness(df: pd.DataFrame) -> None:
    _section("3. MISSING VALUES")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    pct = (miss / len(df) * 100).round(1)
    report = pd.DataFrame({"missing": miss, "percent": pct})
    print(report.to_string())
    print("\nGuidance: 'weight' (~97% missing) will be dropped; "
          "'medical_specialty' and 'payer_code' are high-missing and will be "
          "treated as an explicit 'Unknown' category rather than imputed.")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=pct.values, y=pct.index, hue=pct.index, legend=False,
                ax=ax, palette="Reds_r")
    ax.set_xlabel("% missing")
    ax.set_title("Missingness by column")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_missingness.png", dpi=150)
    plt.close(fig)


def summarise_exclusions(df: pd.DataFrame) -> None:
    _section("4. DISCHARGE DISPOSITIONS (cohort exclusions)")
    to_exclude = df["discharge_disposition_id"].isin(EXPIRED_HOSPICE_DISPOSITIONS)
    print(f"Encounters ending in death/hospice (codes "
          f"{sorted(EXPIRED_HOSPICE_DISPOSITIONS)}): {to_exclude.sum():,} "
          f"({to_exclude.mean() * 100:.1f}%)")
    print("These will be removed in the cohort step: such patients cannot be "
          "readmitted, so keeping them would distort the label.")


def summarise_numeric(df: pd.DataFrame) -> None:
    _section("5. NUMERIC FEATURES")
    numeric = ["time_in_hospital", "num_lab_procedures", "num_procedures",
               "num_medications", "number_outpatient", "number_emergency",
               "number_inpatient", "number_diagnoses"]
    print(df[numeric].describe().T.to_string())

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), numeric):
        sns.histplot(df[col], ax=ax, bins=30, color="steelblue")
        ax.set_title(col)
    fig.suptitle("Distributions of numeric features")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_numeric_distributions.png", dpi=150)
    plt.close(fig)


def readmission_vs_prior_utilisation(df: pd.DataFrame) -> None:
    _section("6. READMISSION vs PRIOR UTILISATION (key predictor)")
    y = (df["readmitted"] == "<30").astype(int)
    tmp = df.copy()
    tmp["y"] = y
    # Prior inpatient visits: literature's single strongest predictor family.
    bins = [-0.1, 0, 1, 2, 3, 100]
    labels = ["0", "1", "2", "3", "4+"]
    tmp["prior_inpatient"] = pd.cut(tmp["number_inpatient"], bins=bins,
                                    labels=labels)
    rate = tmp.groupby("prior_inpatient", observed=True)["y"].mean() * 100
    print("30-day readmission rate by number of prior inpatient visits:")
    print(rate.round(1).to_string())
    print("Monotonic rise here is the sanity check that prior utilisation "
          "carries real signal, matching the literature.")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=rate.index, y=rate.values, hue=rate.index, legend=False,
                ax=ax, palette="Greens_d")
    ax.set_xlabel("Prior inpatient visits")
    ax.set_ylabel("Readmission rate (%)")
    ax.set_title("Readmission rate rises with prior admissions")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_readmission_by_prior_inpatient.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = load()
    summarise_shape(df)
    summarise_target(df)
    summarise_missingness(df)
    summarise_exclusions(df)
    summarise_numeric(df)
    readmission_vs_prior_utilisation(df)
    _section("DONE")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
