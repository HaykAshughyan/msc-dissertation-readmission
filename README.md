# Predicting 30-Day All-Cause Hospital Readmission from EHR

MSc dissertation project (CCS6910, MSc in Artificial Intelligence and Data Science,
University of York Europe Campus / City College).

**Task.** Binary classification: given data available at (or up to) the moment of
discharge from an index admission, predict whether an unplanned all-cause hospital
readmission occurs within 30 days.

## Process

The project follows **CRISP-DM**. Each phase maps to a stage of this repository:

| CRISP-DM phase        | Where it lives                                   |
|-----------------------|--------------------------------------------------|
| Business Understanding| `docs/` (problem framing, carried from portfolio)|
| Data Understanding    | `notebooks/01_*`, `src/data/`                    |
| Data Preparation      | `src/features/`, `data/interim`, `data/processed`|
| Modeling              | `src/models/`, `notebooks/03_*`                  |
| Evaluation            | `src/evaluation/`, `reports/`                    |
| Deployment            | Discussed in the dissertation (not implemented)  |

## Datasets

- **UCI Diabetes 130-US hospitals** — the project's dataset: fully open (no
  credentialing), and the exact dataset of the closest benchmark paper
  (Emi-Johnson & Nkrumah, 2025). Download: `src/data/download_uci.py`.
- **MIMIC-IV** — the portfolio's original first choice; requires PhysioNet
  credentialing + CITI training + a signed DUA. The documented UCI contingency was
  activated instead (July 2026). Raw clinical data is **never** committed to this
  repository (see `.gitignore`).

## Reproducibility

- Environment pinned in `environment.yml` (conda).
- Global random seed and all paths centralised in `src/config.py`.
- Raw data is git-ignored; only code and derived reports are versioned.

## Setup

```bash
conda env create -f environment.yml
conda activate readmission
python -m pip install -e .               # put `src` on the import path (once)
python -m src.data.download_uci          # fetch the open UCI dataset
python -m src.eda                        # EDA summary + figures
python -m src.features.cohort            # cohort definition (one row/patient)
python -m src.features.build_features    # frozen features + train/test split
python -m src.models.baseline            # chance / LACE-like / logistic regression (5-fold CV)
python -m src.models.xgboost_model       # RF, LightGBM, XGBoost + RandomizedSearchCV tuning
python -m src.models.plot_results        # model comparison figure vs published benchmarks
python -m src.evaluation.evaluate        # FINAL frozen-test-set evaluation (run once)
python -m src.evaluation.shap_analysis   # SHAP interpretability of the final model
python -m src.evaluation.fairness        # fairness / subgroup analysis
```

Every script prints its results to stdout and writes tables to `reports/` and
figures to `reports/figures/`. Paths are resolved from `src/config.py`, so scripts
produce identical output regardless of the directory they are launched from.

## Running everything at once

`notebooks/00_run_full_pipeline.ipynb` runs the whole project end to end with every
figure and table displayed inline, in numbered sections matching
`docs/Project_Documentation.docx`. Select the **Python (readmission)** kernel and choose
*Run All Cells* (~10–12 minutes). The notebook calls the modules in `src/` rather than
duplicating their code, so there is only ever one version of the pipeline.

## Running from an editor

After the one-time `pip install -e .` above, any script can be launched with the
editor's Run button — no working-directory or `PYTHONPATH` juggling.

- **PyCharm** — set the project interpreter to the `readmission` conda environment
  (Settings → Project → Python Interpreter → Add → Conda Environment → existing
  `/opt/anaconda3/envs/readmission`). Open any file under `src/` and press Run.
- **VS Code / Cursor** — open this folder as the workspace and select the
  `readmission` interpreter (Cmd+Shift+P → "Python: Select Interpreter"). The
  interpreter path is pre-set in `.vscode/settings.json`.

For notebooks, pick the **Python (readmission)** kernel — registered with
`python -m ipykernel install --user --name readmission`. The default `python3` kernel
points at a system Python that lacks this project's packages.

**Caution — `pip` in this conda environment is not the environment's pip.** On this
machine `pip` resolves to a system Python 3.13, so a plain `pip install X` inside
the activated environment silently installs into the wrong Python. Always use
`python -m pip install X`, which is guaranteed to target the interpreter you are
running.

Project progress, phase-by-phase documentation, and the remaining roadmap are
kept in a single editable document: `docs/Project_Documentation.docx`.
A new section is appended there as each phase completes.

## Repository layout

```
data/            raw / interim / processed  (git-ignored)
notebooks/       exploratory and narrative notebooks, numbered by stage
src/
  config.py      paths, random seed, constants
  data/          data acquisition and loading
  features/      cleaning, feature engineering, leakage control
  models/        baseline and advanced model definitions
  evaluation/    metrics, calibration, SHAP, fairness
reports/figures/ generated plots and tables
docs/            project documentation
```
