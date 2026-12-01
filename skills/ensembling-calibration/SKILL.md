---
name: ensembling-calibration
description: Prediction-space ensembling, OOF orthogonality selection, nested CV weight optimization, probability calibration, and threshold tuning using mlrescurix.sdk.ensemble_math.
---

# Ensembling & Calibration Playbook

## 1. Diversity Before Weight Optimization
- Select candidates from **Apex** (`APEX.md`) spanning distinct model families and modalities, prioritizing high `orthogonality_score` (low OOF residual correlation via `compute_oof_orthogonality`).
- Never optimize blend weights on holdout; perform all selection and weight fitting strictly on OOF predictions aligned on `__mlr_row_id`.

## 2. Leak-Free Blending Methods (`mlrescurix.sdk.ensemble_math`)
- **`nested_cv_blend(..., folds=folds)`**: fits blend weights (`slsqp` or `nelder_mead`) inside each CV fold and scores the out-of-fold nested blend to prevent blend overfitting.
- **`caruana_hill_climbing`**: greedy ensemble selection with optional replacement — strong when many correlated candidates exist.
- **`rank_average`**: scale-invariant blending ideal for rank metrics (`roc_auc`, `spearman`, `pr_auc`) when candidate probability scales differ.
- Compare all strategies on authoritative Rust `evaluate_predictions(..., split_kind="oof")` and keep only blends that strictly beat the best single Apex model on OOF CV (and improve or maintain `fold_std`).

## 3. Post-Processing & Calibration
- For log-loss / probability calibration, apply fold-isolated `calibrate_probabilities(..., method="platt"|"isotonic"|"temperature", folds=folds)`.
- For binary classification metrics (`f1`, `mcc`, `accuracy`), tune thresholds via leak-free `optimize_binary_threshold(..., folds=folds)`.
