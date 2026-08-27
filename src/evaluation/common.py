"""Shared pieces for the evaluation phase.

CRISP-DM: Evaluation. This phase touches the frozen test set for the FIRST
AND ONLY time. Both final models (logistic regression comparator, tuned
XGBoost primary) are refitted once on the full training set by
`src.evaluation.evaluate`; the fitted pipelines and the test-set
predictions are persisted under data/processed/ (git-ignored) so the SHAP
and fairness scripts reuse them instead of re-touching the models.

Bootstrap CIs: 2,000 resamples of the test set, percentile 95% interval —
the standard way to put uncertainty on a single held-out evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RANDOM_SEED

TEST_CSV = PROCESSED_DIR / "test.csv"
PREDICTIONS_CSV = PROCESSED_DIR / "test_predictions.csv"
LR_MODEL = PROCESSED_DIR / "final_logreg.joblib"
XGB_MODEL = PROCESSED_DIR / "final_xgboost.joblib"

N_BOOTSTRAP = 2000

# Figure palette (validated for colour-vision deficiency): primary model
# blue, comparator red.
COLOR_XGB = "#3a78c2"
COLOR_LR = "#b04a4a"


def load_test() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(TEST_CSV, low_memory=False)
    return df.drop(columns=["patient_nbr", "target"]), df["target"]


def load_predictions() -> pd.DataFrame:
    """Predictions saved by src.evaluation.evaluate (run it first)."""
    if not PREDICTIONS_CSV.exists():
        raise SystemExit("Run `python -m src.evaluation.evaluate` first.")
    return pd.read_csv(PREDICTIONS_CSV)


def bootstrap_ci(metric, y: np.ndarray, p: np.ndarray,
                 n_boot: int = N_BOOTSTRAP) -> tuple[float, float, float]:
    """Return (point, ci_low, ci_high) for metric(y, p), percentile 95%."""
    rng = np.random.default_rng(RANDOM_SEED)
    y, p = np.asarray(y), np.asarray(p)
    point = metric(y, p)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():  # resample lost one class
            continue
        stats.append(metric(y[idx], p[idx]))
    low, high = np.percentile(stats, [2.5, 97.5])
    return point, low, high
