# mcdivae-clinical-uncertainty
Clinical Uncertainty
# Prior-Informed MCDI-VAE: Epistemic Uncertainty Calibration Across Clinical Tabular, Neuroimaging, and Longitudinal Cohorts

**Author:** Mohamed K. Sheriff, MSc  
**Preprint:** `Sheriff_2027_Clinical_Uncertainty_Manuscript.pdf` (included in repository)
**Preprint:** [Zenodo Preprint (DOI: 10.5281/zenodo.25451725)](https://doi.org) | `Sheriff_2027_Clinical_Uncertainty_Manuscript.pdf`


## Overview

Reproducible PyTorch suite for calibrated epistemic uncertainty across five clinical benchmarks:

1. `01_tabular_calibration.py` — 5-fold cross-validation on clinical tabular covariates.
2. `02_covariate_shift.py` — External hospital shift telemetry and Mahalanobis deferral gate.
3. `03_brain_mri.py` — Patch-based low-field brain MRI voxel uncertainty mapping.
4. `04_longitudinal_gru.py` — Time-aware recurrent dynamics across irregular follow-up gaps.
5. `05_tumor_evolution_uncertainty.py` — Treatment-conditioned tumor evolution and resistance drift uncertainty.
6. `06_physionet_icu_uncertainty.py` — Real-world irregular ICU time-series calibration on the open PhysioNet/CinC 2012 clinical cohort.


## Quickstart
```bash
pip install -r requirements.txt
python src/experiments/01_tabular_calibration.py
```
