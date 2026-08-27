"""Fairness / subgroup analysis of the final model, as promised in the
portfolio ethics section.

For each subgroup (sex, race, age band) of the frozen test set, reports:
  - n and observed readmission rate (base-rate differences are themselves
    a finding, not a model flaw)
  - subgroup AUROC with bootstrap 95% CI (does the model rank equally well
    within each group?)
  - alert rate at the global top-decile operating point (does a fixed
    threshold screen groups at very different rates?). The cut-off is the
    train-derived top-decile threshold from reports/threshold_analysis.csv,
    NOT a test-set quantile, mirroring how a deployed screen is configured.

Small subgroups are pooled so every row has roughly n >= 300 and both
classes (Hispanic, the smallest kept group, has n = 299).

Output: reports/fairness_subgroups.csv

Run (after src.evaluation.evaluate):
    python -m src.evaluation.fairness
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import REPORTS_DIR
from src.evaluation.common import bootstrap_ci, load_predictions, load_test

FAIRNESS_CSV = REPORTS_DIR / "fairness_subgroups.csv"
THRESHOLD_CSV = REPORTS_DIR / "threshold_analysis.csv"
ALERT_RATE = 0.10  # the top-decile operating point from threshold analysis

RACE_POOL = {"Caucasian": "Caucasian", "AfricanAmerican": "AfricanAmerican",
             "Hispanic": "Hispanic"}  # others pooled below


def age_band(age_midpoint: pd.Series) -> pd.Series:
    return pd.cut(age_midpoint, bins=[0, 49, 69, 200],
                  labels=["<50", "50-69", "70+"])


def subgroup_rows(name: str, groups: pd.Series, y: pd.Series,
                  p: np.ndarray, cut: float) -> list[dict]:
    rows = []
    for level in groups.dropna().unique():
        mask = (groups == level).to_numpy()
        y_g, p_g = y[mask], p[mask]
        auroc, lo, hi = bootstrap_ci(roc_auc_score, y_g, p_g)
        rows.append({
            "attribute": name, "group": str(level), "n": int(mask.sum()),
            "readmission_rate": round(y_g.mean(), 3),
            "auroc": round(auroc, 3),
            "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
            "alert_rate_at_global_top_decile": round(
                (p_g >= cut).mean(), 3),
        })
    return sorted(rows, key=lambda r: -r["n"])


def main() -> None:
    X_test, y_test = load_test()
    preds = load_predictions()
    assert (preds["target"].to_numpy() == y_test.to_numpy()).all(), \
        "Predictions out of alignment with test.csv"
    p = preds["p_xgboost"].to_numpy()
    thresholds = pd.read_csv(THRESHOLD_CSV)
    cut = thresholds.loc[
        thresholds["alert_rate_design"] == ALERT_RATE,
        "threshold_from_train"].item()

    race = X_test["race"].map(RACE_POOL).fillna("Other/Unknown")
    subgroups = [
        ("sex", X_test["gender"]),
        ("race", race),
        ("age_band", age_band(X_test["age"])),
    ]
    rows = []
    for name, groups in subgroups:
        rows.extend(subgroup_rows(name, groups, y_test, p, cut))

    table = pd.DataFrame(rows)
    table.to_csv(FAIRNESS_CSV, index=False)
    print(f"Subgroup analysis (XGBoost, global top-decile cut "
          f"{cut:.3f}) -> {FAIRNESS_CSV}\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
