"""Final evaluation on the frozen test set — run ONCE.

Refits the two final models on the full training set (55,983 patients):
  - Logistic regression (interpretable comparator, class_weight='balanced')
  - Tuned XGBoost (primary; exact configuration from
    reports/xgboost_best_params.json, selected by CV in the modelling phase)

then evaluates them a single time on the 13,996 frozen test patients:
  - AUROC / AUPRC / Brier score with bootstrap 95% CIs
  - ROC + precision-recall curves (figure 06)
  - Calibration curve, quantile-binned (figure 07)
  - Threshold analysis at fixed alert rates (top 5/10/15/20/30% of risk),
    since a probability cut-off is not meaningful for probabilities shifted
    by class weighting; the alert-rate framing is also how a hospital would
    deploy a screen ("review the top decile of discharges"). The cut-off
    for each alert rate is derived from the TRAINING-set risk distribution
    and then applied unchanged to the test set — a deployed threshold must
    be fixed before new patients are seen, so deriving it from test-set
    quantiles would flatter the operating characteristics.

Outputs:
    reports/test_results.csv, reports/threshold_analysis.csv
    reports/figures/06_roc_pr_curves.png, 07_calibration.png
    data/processed/test_predictions.csv, final_*.joblib  (for SHAP/fairness)

Run:
    python -m src.evaluation.evaluate
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from src.evaluation.common import (
    COLOR_LR,
    COLOR_XGB,
    LR_MODEL,
    PREDICTIONS_CSV,
    XGB_MODEL,
    bootstrap_ci,
    load_test,
)
from src.models.common import load_train, make_preprocessor

BEST_PARAMS_JSON = REPORTS_DIR / "xgboost_best_params.json"
TEST_RESULTS_CSV = REPORTS_DIR / "test_results.csv"
THRESHOLD_CSV = REPORTS_DIR / "threshold_analysis.csv"
ROC_PR_PNG = FIGURES_DIR / "06_roc_pr_curves.png"
CALIBRATION_PNG = FIGURES_DIR / "07_calibration.png"

ALERT_RATES = [0.05, 0.10, 0.15, 0.20, 0.30]


def fit_final_models() -> dict[str, Pipeline]:
    X, y = load_train()
    pos_weight = (y == 0).sum() / (y == 1).sum()
    params = json.loads(BEST_PARAMS_JSON.read_text())
    models = {
        "Logistic regression": Pipeline([
            ("prep", make_preprocessor(X, scale=True)),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=2000,
                random_state=RANDOM_SEED)),
        ]),
        "XGBoost (tuned)": Pipeline([
            ("prep", make_preprocessor(X, scale=False)),
            ("clf", XGBClassifier(
                tree_method="hist", eval_metric="logloss",
                scale_pos_weight=pos_weight, random_state=RANDOM_SEED,
                n_jobs=-1, **params)),
        ]),
    }
    for name, pipe in models.items():
        pipe.fit(X, y)
        print(f"Refitted on full training set: {name}")
    joblib.dump(models["Logistic regression"], LR_MODEL)
    joblib.dump(models["XGBoost (tuned)"], XGB_MODEL)
    return models


def metric_table(y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        for metric_name, fn in (("AUROC", roc_auc_score),
                                ("AUPRC", average_precision_score),
                                ("Brier", brier_score_loss)):
            point, lo, hi = bootstrap_ci(fn, y, p)
            rows.append({"model": name, "metric": metric_name,
                         "value": round(point, 4),
                         "ci95_low": round(lo, 4),
                         "ci95_high": round(hi, 4)})
            print(f"{name:22s} {metric_name}: {point:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]")
    return pd.DataFrame(rows)


def threshold_table(y, p: np.ndarray, p_train: np.ndarray) -> pd.DataFrame:
    """Operating points at fixed alert rates for the primary model.

    Cut-offs come from the TRAINING risk distribution (p_train); the test
    set only reports what happens when those pre-fixed cut-offs are applied.
    """
    y = np.asarray(y)
    rows = []
    for rate in ALERT_RATES:
        cut = np.quantile(p_train, 1 - rate)
        flag = p >= cut
        tp = (flag & (y == 1)).sum()
        rows.append({
            "alert_rate_design": rate,
            "threshold_from_train": round(cut, 3),
            "test_flag_rate": round(flag.mean(), 3),
            "flagged_per_1000": round(flag.mean() * 1000),
            "sensitivity": round(tp / (y == 1).sum(), 3),
            "specificity": round(
                ((~flag) & (y == 0)).sum() / (y == 0).sum(), 3),
            "ppv": round(tp / flag.sum(), 3),
        })
    table = pd.DataFrame(rows)
    print("\nThreshold analysis (XGBoost, train-derived cut-offs):")
    print(table.to_string(index=False))
    return table


def plot_roc_pr(y, preds: dict[str, np.ndarray], aucs: pd.DataFrame) -> None:
    colors = {"XGBoost (tuned)": COLOR_XGB, "Logistic regression": COLOR_LR}
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10, 4.5))
    for name, p in preds.items():
        def get(m: str) -> pd.Series:
            return aucs[(aucs["model"] == name)
                        & (aucs["metric"] == m)].iloc[0]
        a, ap = get("AUROC"), get("AUPRC")
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, color=colors[name], linewidth=2,
                    label=f"{name} — {a['value']:.3f} "
                          f"[{a['ci95_low']:.3f}, {a['ci95_high']:.3f}]")
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.plot(rec, prec, color=colors[name], linewidth=2,
                   label=f"{name} — {ap['value']:.3f} "
                         f"[{ap['ci95_low']:.3f}, {ap['ci95_high']:.3f}]")
    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC — AUROC [95% CI]")
    ax_pr.axhline(np.mean(y), color="gray", linestyle=":", linewidth=1)
    ax_pr.annotate(f"prevalence {np.mean(y):.3f}", (0.02, np.mean(y)),
                   textcoords="offset points", xytext=(0, 4),
                   fontsize=8, color="gray")
    ax_pr.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)",
              title="Precision–recall — AUPRC [95% CI]")
    for ax in (ax_roc, ax_pr):
        ax.legend(loc="lower right" if ax is ax_roc else "upper right",
                  fontsize=8)
        ax.grid(alpha=0.25, linewidth=0.5)
    fig.suptitle("Final test-set evaluation (n = 13,996, single run)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(ROC_PR_PNG, dpi=150)
    print(f"Figure -> {ROC_PR_PNG}")


def plot_calibration(y, preds: dict[str, np.ndarray]) -> None:
    colors = {"XGBoost (tuned)": COLOR_XGB, "Logistic regression": COLOR_LR}
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, p in preds.items():
        frac, mean_pred = calibration_curve(
            y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", color=colors[name], linewidth=2,
                markersize=5, label=name)
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1,
            label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability (bin)",
           ylabel="Observed readmission rate (bin)",
           title="Calibration, quantile bins — class weighting shifts\n"
                 "probabilities upward by design (see documentation)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(CALIBRATION_PNG, dpi=150)
    print(f"Figure -> {CALIBRATION_PNG}")


def main() -> None:
    models = fit_final_models()
    X_test, y_test = load_test()
    print(f"\nFROZEN TEST SET — first and only use: {len(y_test):,} "
          f"patients, {y_test.mean() * 100:.1f}% positive\n")
    preds = {name: pipe.predict_proba(X_test)[:, 1]
             for name, pipe in models.items()}

    results = metric_table(y_test, preds)
    results.to_csv(TEST_RESULTS_CSV, index=False)
    print(f"\nMetrics -> {TEST_RESULTS_CSV}")

    X_train, _ = load_train()
    p_train = models["XGBoost (tuned)"].predict_proba(X_train)[:, 1]
    threshold_table(y_test, preds["XGBoost (tuned)"], p_train).to_csv(
        THRESHOLD_CSV, index=False)
    print(f"Threshold table -> {THRESHOLD_CSV}")

    plot_roc_pr(y_test, preds, results)
    plot_calibration(y_test, preds)

    out = pd.read_csv(PREDICTIONS_CSV.parent / "test.csv",
                      usecols=["patient_nbr", "target"])
    assert (out["target"].to_numpy() == y_test.to_numpy()).all(), \
        "Prediction rows out of alignment with test.csv"
    out["p_logreg"] = preds["Logistic regression"]
    out["p_xgboost"] = preds["XGBoost (tuned)"]
    out.to_csv(PREDICTIONS_CSV, index=False)
    print(f"Predictions (for SHAP/fairness) -> {PREDICTIONS_CSV}")


if __name__ == "__main__":
    main()
