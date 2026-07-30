"""Tree-ensemble models: random forest, LightGBM, and tuned XGBoost.

CRISP-DM: Modeling (tier 2). Mirrors the model family of Emi-Johnson &
Nkrumah (2025) — LR / RF / XGBoost — so results are directly comparable,
while fixing their protocol (patient-level split, no leakage).

- Class imbalance (~10:1) is handled with scale_pos_weight / balanced class
  weights, not resampling, so predicted probabilities stay usable for the
  calibration analysis in the evaluation phase.
- XGBoost is tuned with RandomizedSearchCV (30 draws, stratified 5-fold,
  AUROC objective) on the training set only; the winning configuration is
  saved to reports/xgboost_best_params.json for exact refitting later.
- The tuned row's CV score is the search's best mean — slightly optimistic
  by selection; the honest final number comes from the frozen test set in
  the evaluation phase.

Run:
    python -m src.models.xgboost_model
"""
from __future__ import annotations

import json

import numpy as np
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import RANDOM_SEED, REPORTS_DIR
from src.models.common import (
    cv_splitter,
    evaluate_cv,
    load_train,
    make_preprocessor,
    save_results,
)

BEST_PARAMS_JSON = REPORTS_DIR / "xgboost_best_params.json"
N_SEARCH_ITER = 30

XGB_SEARCH_SPACE = {
    "clf__n_estimators": randint(200, 800),
    "clf__learning_rate": loguniform(0.01, 0.3),
    "clf__max_depth": randint(3, 9),
    "clf__min_child_weight": randint(1, 11),
    "clf__subsample": uniform(0.6, 0.4),
    "clf__colsample_bytree": uniform(0.6, 0.4),
    "clf__reg_lambda": loguniform(0.1, 10),
    "clf__gamma": uniform(0, 5),
}


def tree_pipeline(X, clf) -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor(X, scale=False)),
        ("clf", clf),
    ])


def main() -> None:
    X, y = load_train()
    pos_weight = (y == 0).sum() / (y == 1).sum()
    print(f"Training set: {len(X):,} patients, {X.shape[1]} features, "
          f"scale_pos_weight = {pos_weight:.1f}\n")

    rows = [
        evaluate_cv(
            "Random forest",
            tree_pipeline(X, RandomForestClassifier(
                n_estimators=500, min_samples_leaf=10,
                class_weight="balanced", n_jobs=-1,
                random_state=RANDOM_SEED)),
            X, y),
        evaluate_cv(
            "LightGBM (default)",
            tree_pipeline(X, LGBMClassifier(
                scale_pos_weight=pos_weight, random_state=RANDOM_SEED,
                verbose=-1, n_jobs=-1)),
            X, y),
        evaluate_cv(
            "XGBoost (default)",
            tree_pipeline(X, XGBClassifier(
                tree_method="hist", eval_metric="logloss",
                scale_pos_weight=pos_weight, random_state=RANDOM_SEED,
                n_jobs=-1)),
            X, y),
    ]

    print(f"\nRandomizedSearchCV: {N_SEARCH_ITER} configurations x "
          f"{cv_splitter().get_n_splits()} folds ...")
    search = RandomizedSearchCV(
        tree_pipeline(X, XGBClassifier(
            tree_method="hist", eval_metric="logloss",
            scale_pos_weight=pos_weight, random_state=RANDOM_SEED,
            n_jobs=-1)),
        XGB_SEARCH_SPACE, n_iter=N_SEARCH_ITER, cv=cv_splitter(),
        scoring="roc_auc", random_state=RANDOM_SEED, n_jobs=-1, verbose=1,
    )
    search.fit(X, y)

    best = {k.removeprefix("clf__"): (v.item() if isinstance(v, np.generic)
                                      else v)
            for k, v in search.best_params_.items()}
    BEST_PARAMS_JSON.write_text(json.dumps(best, indent=2) + "\n")
    print(f"Best AUROC {search.best_score_:.3f} with {best}")
    print(f"Best parameters -> {BEST_PARAMS_JSON}")

    rows.append(evaluate_cv("XGBoost (tuned)", search.best_estimator_, X, y))
    save_results(rows)


if __name__ == "__main__":
    main()
