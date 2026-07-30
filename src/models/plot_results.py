"""Model comparison figure: our CV results vs published benchmarks.

Reads reports/model_results.csv and draws a horizontal bar chart of AUROC
(with fold-std whiskers) next to the test-set AUCs published by
Emi-Johnson & Nkrumah (2025) on the same dataset. Their numbers come from
an encounter-level split (possible same-patient leakage), so they are shown
as reference lines, not as rows of the same experiment.

Run:
    python -m src.models.plot_results
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR, REPORTS_DIR

RESULTS_CSV = REPORTS_DIR / "model_results.csv"
FIGURE_PNG = FIGURES_DIR / "05_model_comparison.png"

BENCHMARKS = {  # Emi-Johnson & Nkrumah (2025), encounter-level test AUC
    "LR 0.642": 0.642,
    "XGBoost 0.667": 0.667,
}


def main() -> None:
    df = pd.read_csv(RESULTS_CSV).sort_values("auroc_mean")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(df["model"], df["auroc_mean"], xerr=df["auroc_std"],
            color="#4878a8", edgecolor="black", height=0.6, capsize=3)
    for label, value in BENCHMARKS.items():
        ax.axvline(value, linestyle="--", color="#b04a4a", linewidth=1)
        ax.text(value, ax.get_ylim()[0], f" {label}", color="#b04a4a",
                fontsize=8, ha="right", va="bottom", rotation=90)
    for _, row in df.iterrows():
        ax.text(row["auroc_mean"] + row["auroc_std"] + 0.004, row["model"],
                f"{row['auroc_mean']:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.45, 0.75)
    ax.set_xlabel("AUROC (5-fold CV on training set, mean ± std)")
    ax.set_title("Model comparison vs Emi-Johnson & Nkrumah (2025) "
                 "benchmarks")
    fig.tight_layout()
    fig.savefig(FIGURE_PNG, dpi=150)
    print(f"Figure -> {FIGURE_PNG}")


if __name__ == "__main__":
    main()
