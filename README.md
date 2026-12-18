# mcdivae-clinical-uncertainty
Clinical Uncertainty
# Prior-Informed MCDI-VAE: Epistemic Uncertainty Calibration Across Clinical Tabular, Neuroimaging, and Longitudinal Cohorts

**Author:** Mohamed K. Sheriff, MSc  
**Preprint:** `Sheriff_2027_Clinical_Uncertainty_Manuscript.pdf` (included in repository)

## Overview
This repository provides the reproducible PyTorch implementation accompanying our study on calibrated epistemic uncertainty in clinical missing-data imputation and post-deployment safety monitoring across four public benchmarks:
1. `01_tabular_calibration.py` — 5-fold cross-validation of **Prior-Informed MCDI-VAE** vs. zero-prior and mean baselines on the UCI Cleveland Heart Disease cohort (RMSE, Gaussian NLL, 95% PICP, Spearman $\rho_s$, and AUSE sparsification curves).
2. `02_shift_safety_monitor.py` — Dual-signal post-deployment hospital covariate shift detection combining epistemic variance ($\hat{\sigma}^2$) and regularized Mahalanobis distance ($D_M$).
3. `03_brain_mri_uncertainty.py` — Patch-based variational reconstruction and voxel-level epistemic uncertainty mapping on noisy, undersampled low-field brain MRI slices.
4. `04_longitudinal_trajectory_uncertainty.py` — Time-aware recurrent uncertainty dynamics across irregular oncology follow-up gaps ($\Delta\tau$).

## Quickstart
```bash
pip install numpy scipy scikit-learn scikit-image matplotlib torch
python 01_tabular_calibration.py
```
