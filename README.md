# QLDT Explainable AI

### Post-Hoc Explanations for Quantum Logic Decision Trees

[![Publication](https://img.shields.io/badge/Publication-Inventions%202026-blue)](https://doi.org/10.3390/inventions11050112)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23161535.svg)](https://doi.org/10.5281/zenodo.23161535)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Research](https://img.shields.io/badge/Research-Explainable%20AI-green)

## Author

**Saeide Hajighasemi, PhD in Applied Mathematics**

Research areas: Artificial Intelligence, Machine Learning,
Explainable AI, Mathematical Modeling, and Scientific Computing.

## Published Article

S. Hajighasemi, **A Post-Hoc Explanation Layer for Quantum Logic
Decision Trees Constructed with QLDT+**,
*Inventions*, 2026, 11(5), 112.

- [Published article](https://doi.org/10.3390/inventions11050112)
- [Original reproducibility package on Zenodo](https://doi.org/10.5281/zenodo.23161535)

## Project Overview

This repository provides Python implementations, experimental scripts,
benchmark datasets, and numerical results accompanying the published
research.

The proposed post-hoc explanation layer provides decision-level
explanations for classifiers constructed with QLDT+, without modifying
the underlying classifier or its predictions.

The framework combines three complementary components:

- Rule activation (mu_rule)
- Path-based reliability (r)
- Decision margin (delta)

These components are combined into an equal-weight aggregate
explanation score (mu_final).

The experimental evaluation investigates the relationship between
explanation scores, prediction correctness, and selective classification.

## Research Areas

- Explainable Artificial Intelligence (XAI)
- Interpretable Machine Learning
- Quantum Logic Decision Trees (QLDT+)
- Classification
- Decision-Level Explanations
- Confidence Estimation
- Selective Classification
- Applied Mathematics
- Statistical Evaluation
- Reproducible Research

## Repository Structure

```text
QLDT-Explainable-AI/
├── README.md
├── requirements.txt
├── .gitignore
├── qldt_plus.py
├── revision_experiments.py
├── run_cv.py
├── run_seed_robustness.py
├── fig_riskcov.py
├── check_blood.py
├── banknote.csv
├── diabetes.csv
├── blood.csv
└── results/
    ├── fig_risk_coverage.pdf
    ├── fig_risk_coverage.png
    ├── oof_Banknote_theta0.55.csv
    ├── oof_Diabetes_theta0.55.csv
    └── summary.json
```

## Contents

| File | Description |
|---|---|
| `qldt_plus.py` | Reference implementation of the QLDT+ classifier |
| `revision_experiments.py` | Experimental evaluation for the revised manuscript |
| `run_cv.py` | Original single-seed cross-validation experiments |
| `run_seed_robustness.py` | Original repeated-seed robustness experiments |
| `fig_riskcov.py` | Risk-coverage figure generation |
| `check_blood.py` | Blood Transfusion dataset check |
| `requirements.txt` | Python dependencies |
| `banknote.csv` | Banknote Authentication dataset |
| `diabetes.csv` | Pima Indians Diabetes dataset |
| `blood.csv` | Blood Transfusion Service Center dataset |
| `results/` | Stored numerical results and figures |

## Reproducibility Package

The original archived reproducibility package is available at:

https://doi.org/10.5281/zenodo.23161535

The original submission was entitled "Confidence-Aware Explanation
of Quantum Logic Decision Trees".

The revised reproducibility package extends the original experiments
with additional analyses and evaluation protocols.

## Experimental Protocol

- **Cross-validation:** ten repeated stratified five-fold
  cross-validation runs with seeds {42, 1, 2, ..., 9}.
  The primary reliability threshold is theta_rho = 0.55.

- **Leakage control:** normalization, tree induction, leaf statistics
  and threshold selection use the training part of each fold only.

- **Scores compared:**
  - mu_final, the equal-weight aggregate;
  - its components delta, r and mu_rule;
  - (delta + r) / 2 and (mu_rule + r) / 2;
  - a soft-path score;
  - an isotonic-calibrated score, fitted by inner
    cross-validation on the training part.

- **Evaluation:**
  - AURC;
  - selective risk, balanced accuracy and predicted-class
    composition at 20/40/60/80/100% coverage;
  - within-predicted-class AUROC of correct vs. incorrect
    predictions.

- **Paired tests:**
  - corrected resampled t-test (Nadeau–Bengio / Bouckaert–Frank)
    on the 50 fold-level AURC differences;
  - five pre-specified comparisons of mu_final with delta,
    r, (delta + r) / 2, the soft-path score and the isotonic
    score, Holm-adjusted per dataset
    (`p_holm`, `comparison_status = "pre-specified"`);
  - the additional comparison mu_final vs. mu_rule is reported
    with its unadjusted corrected p-value only
    (`p_holm = null`, `comparison_status = "additional"`);
  - instance-level cluster bootstrap with B = 2000 and
    generator seed 12345.

- **Independent reliability re-estimation:** auxiliary trees
  are fitted on one half of each outer training part, and
  rho_p is re-estimated for the same leaves on the other half.

- **Sensitivity analyses:**
  - theta_rho in {0.50, 0.525, 0.55, 0.575, 0.60};
  - 66-point grid on the weight simplex.

- **Worked examples:** out-of-fold objects of the seed-42 run,
  selected by a fixed rule. Object A is the correctly classified
  class-1 object with the median mu_final. Object B is the
  misclassified object closest to the threshold.

## Correspondence to the Revised Manuscript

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

The Blood Transfusion illustration reproduces the tree published
by Schmitt (QLDT+, ICMLT 2023) as a worked example of rule
extraction. It is not re-fitted in this package; `blood.csv`
is used only for the data check.

## Requirements

Python >= 3.10 with numpy, scipy, scikit-learn, pandas and
matplotlib (see `requirements.txt`).

The results in `results/` were produced with:

- Python 3.13
- numpy 2.5.3
- scipy 1.18.1
- scikit-learn 1.9.1
- pandas 3.0.5
- matplotlib 3.11.2

## Installation

From the repository directory, install the required Python
libraries:

```bash
pip install -r requirements.txt
```

## Reproducing the Results

Run the revised experiments:

```bash
python revision_experiments.py
```

This script writes:

- `results/summary.json`
- `results/oof_*.csv`

Generate the risk-coverage figure:

```bash
python fig_riskcov.py
```

Check the Blood Transfusion dataset:

```bash
python check_blood.py
```

Run the original submission experiments:

```bash
python run_cv.py
python run_seed_robustness.py
```

The original reproducibility documentation states that
`revision_experiments.py` is deterministic: with the library
versions listed above, a clean rerun reproduces
`results/summary.json` and `results/oof_*.csv` exactly.

Class-specific recall is stored as NaN when a retained subset
contains no observations of the corresponding true class
(in the stored results: the isotonic score on Banknote at
20% coverage, recall of class 1).

NumPy may therefore emit a mean-of-empty-slice
`RuntimeWarning`; this does not affect any defined quantity.

## Experimental Results

The stored experimental results are available in the
`results/` directory.

### Risk-Coverage Analysis

![Risk-Coverage Analysis](results/fig_risk_coverage.png)

- [Risk-coverage figure (PDF)](results/fig_risk_coverage.pdf)
- [Numerical summary](results/summary.json)
- [Banknote out-of-fold predictions](results/oof_Banknote_theta0.55.csv)
- [Diabetes out-of-fold predictions](results/oof_Diabetes_theta0.55.csv)

## Data Provenance

### Pima Indians Diabetes

National Institute of Diabetes and Digestive and Kidney Diseases,
distributed via Kaggle.

https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

### Banknote Authentication

UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/267/banknote+authentication

### Blood Transfusion Service Center

UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/176/blood+transfusion+service+center

According to the original reproducibility documentation,
these datasets are redistributed unmodified, apart from
column selection, to make the experiments reproducible.

The original dataset attribution and applicable licensing
conditions must be respected.

## Citation

If you use this research, please cite the published article:

S. Hajighasemi, "A Post-Hoc Explanation Layer for Quantum Logic
Decision Trees Constructed with QLDT+",
Inventions, 2026, 11(5), 112.

https://doi.org/10.3390/inventions11050112

Please also cite the archived reproducibility package
when using the accompanying software or experimental data:

https://doi.org/10.5281/zenodo.23161535

## Acknowledgment

The underlying QLDT and QLDT+ methods were introduced by
Professor Ingo Schmitt.

This repository focuses on the accompanying post-hoc
explanation framework and its experimental evaluation.

## License

Please refer to the licensing information of the original
Zenodo record and the respective dataset providers.
