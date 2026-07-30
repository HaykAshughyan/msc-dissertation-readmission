"""Baseline models: chance floor, LACE-like clinical score, logistic regression.

CRISP-DM: Modeling (tier 1). Three reference points every later model must
justify itself against:

1. Chance floor — a DummyClassifier predicting the prevalence. AUROC 0.5 by
   construction; its AUPRC equals the positive rate (~0.09), which is the
   number the real models' AUPRC must be read against.
2. LACE-like clinical score — a transparent, zero-training points score in
   the spirit of the LACE index (van Walraven et al., 2010), built from the
   closest available UCI columns. This is the "what a hospital could do with
   a pocket card" baseline that pure-ML papers (including Emi-Johnson &
   Nkrumah, 2025) omit.
3. Logistic regression — the standard interpretable ML baseline:
   one-hot + scaling inside the pipeline, class_weight='balanced' for the
   ~10:1 imbalance.

Run:
    python -m src.models.baseline
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import RANDOM_SEED
from src.models.common import (
    cv_splitter,
    evaluate_cv,
    load_train,
    make_preprocessor,
    save_results,
)


def lace_like_score(X: pd.DataFrame) -> pd.Series:
    """Transparent LACE-like score from the closest UCI analogues.

    LACE components -> UCI proxies:
      L  length of stay        -> time_in_hospital (LACE point bands)
      A  acute/emergent entry  -> admission_type in {Emergency, Urgent} (+3)
      C  comorbidity burden    -> number_diagnoses (proxy for Charlson bands)
      E  recent ED use         -> number_emergency, capped at 4 (1 pt/visit)
    """
    los = X["time_in_hospital"]
    l_pts = pd.cut(los, bins=[0, 1, 2, 3, 6, 13, np.inf],
                   labels=[1, 2, 3, 4, 5, 7]).astype(int)
    a_pts = X["admission_type"].isin(["Emergency", "Urgent"]) * 3
    c_pts = pd.cut(X["number_diagnoses"], bins=[0, 4, 5, 6, 7, np.inf],
                   labels=[0, 1, 2, 3, 5]).astype(int)
    e_pts = X["number_emergency"].clip(upper=4)
    return l_pts + a_pts + c_pts + e_pts


def evaluate_lace(X: pd.DataFrame, y: pd.Series) -> dict:
    """Score the untrained LACE-like index on the same CV validation folds."""
    score = lace_like_score(X)
    aurocs, auprcs = [], []
    for _, val_idx in cv_splitter().split(X, y):
        aurocs.append(roc_auc_score(y.iloc[val_idx], score.iloc[val_idx]))
        auprcs.append(
            average_precision_score(y.iloc[val_idx], score.iloc[val_idx]))
    row = {
        "model": "LACE-like clinical score",
        "auroc_mean": np.mean(aurocs), "auroc_std": np.std(aurocs),
        "auprc_mean": np.mean(auprcs), "auprc_std": np.std(auprcs),
        "cv_seconds": 0.0,
    }
    print(f"{row['model']}: AUROC {row['auroc_mean']:.3f} +/- "
          f"{row['auroc_std']:.3f} | AUPRC {row['auprc_mean']:.3f} +/- "
          f"{row['auprc_std']:.3f}")
    return row


def main() -> None:
    X, y = load_train()
    print(f"Training set: {len(X):,} patients, {X.shape[1]} features, "
          f"{y.mean() * 100:.1f}% positive\n")

    rows = [
        evaluate_cv(
            "Chance (prevalence)",
            DummyClassifier(strategy="prior"), X, y),
        evaluate_lace(X, y),
        evaluate_cv(
            "Logistic regression",
            Pipeline([
                ("prep", make_preprocessor(X, scale=True)),
                ("clf", LogisticRegression(
                    class_weight="balanced", max_iter=2000,
                    random_state=RANDOM_SEED)),
            ]),
            X, y),
    ]
    save_results(rows)


if __name__ == "__main__":
    main()
