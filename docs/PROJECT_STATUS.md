# Project Status — Code Progress & Roadmap

**Last updated:** 17 July 2026
**Project:** Predicting 30-Day All-Cause Hospital Readmission from EHR (CCS6910 MSc dissertation)
**Dataset:** UCI Diabetes 130-US Hospitals (the portfolio's documented contingency, activated 9 July 2026 in place of MIMIC-IV — confirm with supervisor and record in the meeting log).

---

## 1. What has been built so far

### Phase 0 — Repository & environment (done, 9 Jul)
- CRISP-DM-shaped repo: `src/{data,features,models,evaluation}`, `data/{raw,interim,processed}` (git-ignored), `notebooks/`, `reports/figures/`, `docs/`.
- Reproducibility: conda env `readmission` pinned in `environment.yml` (python 3.11, sklearn, xgboost, lightgbm, shap, imbalanced-learn); global seed and all paths centralised in `src/config.py`; local git history (no remote, by decision).

### Phase 1 — Data acquisition (done, 9 Jul)
- `src/data/download_uci.py` — fetches the official UCI zip, extracts `diabetic_data.csv` (101,766 encounters × 50 cols) and `IDS_mapping.csv` into `data/raw/uci_diabetes/`.

### Phase 2 — Data understanding / EDA (done, 9 Jul)
- `src/eda.py` — prints a written summary and saves 4 figures to `reports/figures/`.
- Key findings (full detail in `docs/01_data_understanding.md`): 29.7% of rows are repeat patients (→ leakage risk, must dedupe); target `<30` gives 11.2% positives (imbalance → AUPRC + class weights); `weight` 96.9% missing (drop), lab results' missingness is informative (keep as category); 2,423 death/hospice discharges to exclude; readmission rate rises monotonically with prior inpatient visits 8.4% → 30.7% (signal confirmed).

### Phase 3 — Cohort & feature engineering (done, 17 Jul — **end-of-July milestone met early**)
- `src/features/cohort.py` — raw encounters → clean cohort: exclude death/hospice (−2,423), missing primary diagnosis (−20), invalid gender (−3), then **dedupe to one (earliest) encounter per patient** (−29,341). Result: **69,979 patients, 9.0% positive** → `data/interim/cohort.csv`.
- `src/features/build_features.py` — the **frozen feature set (44 features)**: drops `weight`/`payer_code`/constant drug columns; explicit 'None'/'Unknown' categories instead of imputation; age brackets → midpoints; ICD-9 codes → Strack et al. 9 clinical groups; admission/discharge/source IDs → named groups; medication aggregates (`n_active_meds`, `n_med_dose_changes`). Stratified **patient-level 80/20 split** (seed 42, zero-overlap asserted): train 55,983 / test 13,996, both 9.0% positive → `data/processed/{train,test}.csv` + `reports/feature_dictionary.csv`.
- Full rationale: `docs/02_cohort_and_features.md`.

**Rule now in force: the test set is frozen and untouchable until final evaluation.**

---

## 2. What remains (mapped to the portfolio time plan)

### Phase 4 — Modelling (due end-August) — NEXT
- [ ] `src/models/baseline.py` — logistic regression in an sklearn `Pipeline` (one-hot + scaling fitted per fold), class weights; 5-fold stratified CV on train.
- [ ] Clinical-score-style baseline (LACE-like from available variables) — the transparent floor the portfolio promises.
- [ ] `src/models/xgboost_model.py` — XGBoost with tuned hyperparameters (CV on train only), `scale_pos_weight` for imbalance.
- [ ] Optional third tier: LightGBM and/or a small feed-forward DNN (matches Emi-Johnson & Nkrumah's ladder; UCI data is flat tabular, so DNN replaces the portfolio's LSTM idea).
- [ ] Benchmarks to beat (same dataset, Emi-Johnson & Nkrumah 2025): LR 0.642 · RF 0.630 · **XGBoost 0.667** · DNN 0.579.

### Phase 5 — Evaluation & interpretability (due end-September)
- [ ] `src/evaluation/metrics.py` — AUROC + AUPRC with bootstrap 95% CIs, calibration curve + Brier score, threshold analysis (sensitivity/specificity at operating points).
- [ ] SHAP on the best model — global importance + example-level explanations; check clinical plausibility (prior utilisation should dominate).
- [ ] Fairness/subgroup analysis (age, sex, race) — promised in the portfolio ethics section.
- [ ] One final, single evaluation on the frozen test set.

### Phase 6 — Writing (August–October, in parallel)
- [ ] Chapters 3–5 draw directly from `docs/01_*.md` and `docs/02_*.md` (they were written as dissertation source material).
- [ ] Add Strack et al. (2014) to the reference list; keep the MIMIC-IV → UCI switch documented as the pre-planned contingency.
- [ ] Full draft to supervisor: **mid-October**.

### Phase 7 — Finalise & submit (November)
- [ ] Format, appendices (feature dictionary, cohort diagram), final proofread, submission.

---

## 3. Milestone tracker

| Milestone (portfolio plan) | Due | Status |
|---|---|---|
| Data access secured | end Jun | ✅ (UCI contingency activated) |
| Data acquisition & EDA | Jul | ✅ 9 Jul |
| **Feature set frozen** | **end Jul** | ✅ **17 Jul** |
| Baseline + XGBoost results | end Aug | ⬜ next |
| Full evaluation complete | end Sep | ⬜ |
| Full draft to supervisor | mid Oct | ⬜ |
| Submission | Nov | ⬜ |

## 4. Pipeline (reproduce end-to-end)

```bash
conda activate readmission
python -m src.data.download_uci          # 1. fetch raw data
python -m src.eda                        # 2. EDA summary + figures
python -m src.features.cohort            # 3. cohort definition
python -m src.features.build_features    # 4. features + frozen split
# next: python -m src.models.baseline    # 5. (to be built)
```
