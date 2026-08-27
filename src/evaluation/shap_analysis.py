"""SHAP interpretability for the final tuned XGBoost model.

Uses exact TreeSHAP (Lundberg & Lee, 2017) on the fitted pipeline saved by
src.evaluation.evaluate, explaining the frozen test set (explaining
predictions does not re-tune anything, so this is not a second test-set
evaluation). Produces:

  - reports/figures/08_shap_summary.png — beeswarm of the top features
  - reports/shap_top_features.csv — mean |SHAP| ranking (global importance)

Sanity expectation from the EDA: prior utilisation (number_inpatient) and
discharge destination should dominate; if they do not, something is wrong.

Ranking metric: features are ranked by the DISPERSION of their SHAP values
(mean |SHAP - column mean|), not by raw mean |SHAP|. Path-dependent
TreeSHAP smears the model's intercept across columns as near-constant
offsets — e.g. medical_specialty_Pediatrics-Endocrinology carried a
constant -0.82 for every patient (members and non-members alike, spread
+/-0.01), topping the raw ranking with zero discriminative content; even
number_inpatient's raw 0.32 was mostly offset (dispersion 0.03). Raw
mean |SHAP| is kept as a second CSV column for transparency. The
interventional perturbation mode would avoid this by construction, but it
returns exactly 0 for every one-hot column under shap 0.51 + XGBoost 3.2
(library interop bug), so it cannot be used here. For the same reason the
beeswarm displays offset-centred values (per-feature constant offsets
removed), which is stated on the axis label.

Run (after src.evaluation.evaluate):
    python -m src.evaluation.shap_analysis
"""
from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import FIGURES_DIR, REPORTS_DIR
from src.evaluation.common import XGB_MODEL, load_test

SHAP_PNG = FIGURES_DIR / "08_shap_summary.png"
TOP_FEATURES_CSV = REPORTS_DIR / "shap_top_features.csv"
TOP_N = 20


def main() -> None:
    pipe = joblib.load(XGB_MODEL)
    X_test, _ = load_test()

    prep = pipe.named_steps["prep"]
    feature_names = prep.get_feature_names_out()
    X_dense = pd.DataFrame(
        np.asarray(prep.transform(X_test).todense()), columns=feature_names)

    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    shap_values = explainer.shap_values(X_dense)
    print(f"TreeSHAP on {X_dense.shape[0]:,} test patients x "
          f"{X_dense.shape[1]} encoded columns")

    centred = shap_values - shap_values.mean(axis=0)
    ranking = (pd.DataFrame({
        "feature": feature_names,
        "shap_dispersion": np.abs(centred).mean(axis=0),
        "raw_mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("shap_dispersion", ascending=False)
      .reset_index(drop=True))
    ranking.head(TOP_N).to_csv(TOP_FEATURES_CSV, index=False)
    print(f"\nTop {TOP_N} features by SHAP dispersion -> {TOP_FEATURES_CSV}")
    print(ranking.head(TOP_N).to_string(index=False))

    top = ranking.head(TOP_N)["feature"].tolist()
    idx = [list(feature_names).index(f) for f in top]
    shap.summary_plot(centred[:, idx], X_dense.iloc[:, idx],
                      max_display=TOP_N, sort=False, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 7)
    ax = plt.gca()
    ax.set_xlabel("SHAP value (log-odds), constant offset removed")
    fig.suptitle("SHAP summary — tuned XGBoost, frozen test set", y=0.99)
    fig.tight_layout()
    fig.savefig(SHAP_PNG, dpi=150, bbox_inches="tight")
    print(f"Figure -> {SHAP_PNG}")


if __name__ == "__main__":
    main()
