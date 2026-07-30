"""Shared utilities for the modelling phase.

CRISP-DM: Modeling. Every model in src/models/ is evaluated the same way:
stratified 5-fold cross-validation on data/processed/train.csv, reporting
AUROC and AUPRC as mean +/- std across folds.

The frozen test set (data/processed/test.csv) is NOT touched here. It is
used exactly once, in the final evaluation phase (src/evaluation/), after
all model and threshold choices are locked.

All preprocessing (one-hot encoding, scaling) lives inside an sklearn
Pipeline, so it is fitted on each training fold only — no information from
a validation fold ever reaches the transformers.
"""
from __future__ import annotations

import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR

TRAIN_CSV = PROCESSED_DIR / "train.csv"
RESULTS_CSV = REPORTS_DIR / "model_results.csv"

ID_AND_LABEL_COLS = ["patient_nbr", "target"]

CV_FOLDS = 5
SCORING = {"auroc": "roc_auc", "auprc": "average_precision"}

# Rare one-hot categories (e.g. the ~70-level medical_specialty) are pooled
# into an infrequent bucket so folds always see the same columns.
MIN_CATEGORY_FREQUENCY = 50


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) from the frozen training set."""
    df = pd.read_csv(TRAIN_CSV, low_memory=False)
    X = df.drop(columns=ID_AND_LABEL_COLS)
    y = df["target"]
    return X, y


def column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split feature names into (categorical, numeric) lists."""
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return categorical, numeric


def make_preprocessor(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    """One-hot encode categoricals; optionally standardise numerics.

    scale=True for linear models; tree ensembles do not need scaling.
    """
    categorical, numeric = column_types(X)
    encoder = OneHotEncoder(
        handle_unknown="ignore", min_frequency=MIN_CATEGORY_FREQUENCY,
        sparse_output=True,
    )
    numeric_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("cat", encoder, categorical), ("num", numeric_step, numeric)],
        verbose_feature_names_out=False,
    )


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)


def evaluate_cv(name: str, estimator, X: pd.DataFrame,
                y: pd.Series) -> dict:
    """Cross-validate an estimator and return a results row."""
    start = time.perf_counter()
    scores = cross_validate(
        estimator, X, y, cv=cv_splitter(), scoring=SCORING, n_jobs=-1)
    elapsed = time.perf_counter() - start
    row = {
        "model": name,
        "auroc_mean": scores["test_auroc"].mean(),
        "auroc_std": scores["test_auroc"].std(),
        "auprc_mean": scores["test_auprc"].mean(),
        "auprc_std": scores["test_auprc"].std(),
        "cv_seconds": round(elapsed, 1),
    }
    print(f"{name}: AUROC {row['auroc_mean']:.3f} +/- {row['auroc_std']:.3f}"
          f" | AUPRC {row['auprc_mean']:.3f} +/- {row['auprc_std']:.3f}"
          f" ({elapsed:.0f}s)")
    return row


def save_results(rows: list[dict]) -> None:
    """Merge rows into reports/model_results.csv (one row per model name)."""
    new = pd.DataFrame(rows)
    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        old = old[~old["model"].isin(new["model"])]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(RESULTS_CSV, index=False)
    print(f"\nResults table -> {RESULTS_CSV}")
    print(new.to_string(index=False))
