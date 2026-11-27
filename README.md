# Reproducibility package — version 2 (revision)

Code and data supporting:

S. Hajighasemi, "A Post-Hoc Explanation Layer for Quantum Logic Decision
Trees", manuscript inventions-4587964 (MDPI *Inventions*), revised version.

**Zenodo DOI of this version (2.0):** https://doi.org/10.5281/zenodo.23161535

The manuscript was originally submitted under the title "Confidence-Aware
Explanation of Quantum Logic Decision Trees". Version 1 of this package
accompanied the original submission. The files `qldt_plus.py`, `run_cv.py`,
`run_seed_robustness.py` and the three data files are byte-identical to
version 1. `README.md` has been rewritten and `requirements.txt` extended.
Version 2 adds the analyses of the revised manuscript in separate scripts.

The header comments of `qldt_plus.py` and the table labels printed by
`run_cv.py` are retained verbatim from version 1 to preserve byte identity.
They refer to the original submission and do not describe the revised
analysis protocol.

## Contents

| File | Description |
|---|---|
| `qldt_plus.py` | Independent reference implementation of the QLDT+ induction heuristic. It includes rank-position normalization, the evidence masses E_p/N_p, the reliability ratio rho_p, the discrimination score, the stopping bounds, sibling-merge pruning and threshold selection. It was built from Schmitt, "QLDT+: Efficient Construction of a Quantum Logic Decision Tree", ICMLT 2023. Unchanged from version 1. |
| `run_cv.py` | Original single-seed stratified 5-fold cross-validation harness (theta_rho = 0.55, seed 42) and the explanation-layer components. Unchanged from version 1. Its printed "Table II–VII" labels refer to the tables of the **original** submission. |
| `run_seed_robustness.py` | Original repeated-seed check (seeds {42, 1, ..., 9}). Unchanged from version 1. |
| `revision_experiments.py` | **New.** All analyses of the revised manuscript, including the Holm adjustment of Table 6. It imports the unchanged `qldt_plus.py` and `run_cv.py`. |
| `fig_riskcov.py` | **New.** Draws Figure 2 (risk–coverage and predicted-class composition) from the out-of-fold files. |
| `check_blood.py` | **New.** Data check cited in the Blood Transfusion illustration: Monetary = 250 × Frequency for all 748 records. |
| `results/summary.json` | **New.** All summary numbers of the revised manuscript, as produced by `revision_experiments.py`. |
| `results/oof_Diabetes_theta0.55.csv`, `results/oof_Banknote_theta0.55.csv` | **New.** Out-of-fold predictions and component values for every instance, fold and seed at theta_rho = 0.55. |
| `results/fig_risk_coverage.pdf` / `.png` | **New.** Figure 2. |
| `diabetes.csv`, `banknote.csv`, `blood.csv` | Data files, unchanged from version 1. |

## Protocol of the revised analyses (`revision_experiments.py`)

The analysis settings, the comparison scores and the five inferential
paired comparisons listed below were fixed before the revision analyses
were run. An additional paired comparison of mu_final with mu_rule was
added afterwards; it is reported separately and is not included in the Holm
adjustment.

- **Cross-validation:** ten repeated stratified five-fold cross-validation runs with seeds {42, 1, 2, ..., 9}. The primary reliability threshold is theta_rho = 0.55.
- **Leakage control:** normalization, tree induction, leaf statistics and threshold selection use the training part of each fold only.
- **Scores compared:**
  - mu_final, the equal-weight aggregate;
  - its components delta, r and mu_rule;
  - (delta + r) / 2 and (mu_rule + r) / 2;
  - a soft-path score;
  - an isotonic-calibrated score, fitted by inner cross-validation on the training part.
- **Evaluation:**
  - AURC;
  - selective risk, balanced accuracy and predicted-class composition at 20/40/60/80/100 % coverage;
  - within-predicted-class AUROC of correct vs. incorrect predictions.
- **Paired tests:**
  - corrected resampled t-test (Nadeau–Bengio / Bouckaert–Frank) on the 50 fold-level AURC differences;
  - five pre-specified comparisons of mu_final with delta, r, (delta + r) / 2, the soft-path score and the isotonic score, Holm-adjusted per dataset (`p_holm`, `comparison_status = "pre-specified"`);
  - the additional comparison mu_final vs. mu_rule is reported with its unadjusted corrected p-value only (`p_holm = null`, `comparison_status = "additional"`);
  - instance-level cluster bootstrap with B = 2000 and generator seed 12345.
- **Independent reliability re-estimation:** auxiliary trees are fitted on one half of each outer training part, and rho_p is re-estimated for the same leaves on the other half.
- **Sensitivity analyses:**
  - theta_rho in {0.50, 0.525, 0.55, 0.575, 0.60};
  - 66-point grid on the weight simplex.
- **Worked examples:** out-of-fold objects of the seed-42 run, selected by a fixed rule. Object A is the correctly classified class-1 object with the median mu_final. Object B is the misclassified object closest to the threshold.

## Correspondence to the revised manuscript

| Manuscript item | Source |
|---|---|
| Table 1 (accuracy, F1, tau, leaves) and Section 3.1 | `summary.json`: `acc_mean_sd`, `f1_mean_sd`, `acc_per_seed`, `f1_per_seed`, `seed42_z_acc_f1_sampleSD`, `tau_mean_sd`, `n_leaves_range` |
| Proposition 1 check (partition of unity, evidence masses) | `max_partition_dev`, `evidence_mass_sum_equals_ntrain`, `evidence_mass_min` |
| Table 2 (Spearman correlations) | `correlations_mu_r_delta` |
| Table 3 (correct vs. incorrect AUROC) | `error_separation` |
| Figure 2 | `fig_riskcov.py` → `results/fig_risk_coverage.pdf` |
| Table 4 (mu_final at fixed coverage) | `coverage`, `base_share_pred0` |
| Table 5 (AURC of all scores) | `AURC` |
| Table 6 (paired AURC comparisons) | `paired_AURC`: `mean_fold_dAURC`, `p_corrected`, `p_holm`, `cluster_boot_CI95` |
| Class-dependent geometry (Section 2.3) | `asym_equal_delta_max`, `asym_equal_D` |
| Table 7 (independent reliability re-estimation) | `honest` |
| Table 8 and the weight analysis (Section 3.7) | `theta_sweep`, `weight_grid` |
| Table 9 and the worked examples (Section 3.8) | `worked_examples` |
| Blood Transfusion illustration (Section 3.9) | `check_blood.py` |

The Blood Transfusion illustration reproduces the tree published by Schmitt
(QLDT+, ICMLT 2023) as a worked example of rule extraction. It is not
re-fitted in this package; `blood.csv` is used only for the data check
above.

## Requirements

Python ≥ 3.10 with numpy, scipy, scikit-learn, pandas and matplotlib (see
`requirements.txt`). The results in `results/` were produced with:

- Python 3.13
- numpy 2.5.3
- scipy 1.18.1
- scikit-learn 1.9.1
- pandas 3.0.5
- matplotlib 3.11.2

## Reproducing the results

```bash
pip install -r requirements.txt
python revision_experiments.py   # writes results/summary.json and results/oof_*.csv
python fig_riskcov.py            # writes results/fig_risk_coverage.pdf/.png
python check_blood.py            # Blood Transfusion data check
python run_cv.py                 # original submission, single seed (unchanged)
python run_seed_robustness.py    # original submission, repeated seeds (unchanged)
```

`revision_experiments.py` is deterministic: with the library versions
listed above, a clean rerun reproduces `results/summary.json` and
`results/oof_*.csv` exactly.

Class-specific recall is stored as NaN when a retained subset contains no
observations of the corresponding true class (in the stored results: the
isotonic score on Banknote at 20% coverage, recall of class 1). NumPy may
therefore emit a mean-of-empty-slice `RuntimeWarning`; this does not affect
any defined quantity.

## Data provenance

- **Diabetes:** Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases), distributed via Kaggle: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- **Banknote Authentication:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/267/banknote+authentication
- **Blood Transfusion Service Center:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/176/blood+transfusion+service+center

These public datasets are redistributed unmodified, apart from column selection, solely to make the experiments reproducible.
