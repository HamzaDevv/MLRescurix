---
name: tabular-gbdt-fe
description: Best practices for tabular feature engineering, leak-free out-of-fold encodings, and gradient-boosted decision trees (LightGBM, XGBoost, CatBoost) under the MLRescurix Candidate v3 contract.
---

# Tabular GBDT & Leak-Free Feature Engineering Playbook

## 1. Fold-Isolation Invariants
- Fit **all** statistics (scalers, imputers, PCA/SVD, frequency maps, target encodings, quantile bins) **strictly on `ctx.train_df`** inside `fit_fold(ctx)`.
- Use `mlrescurix.sdk.fe_primitives.FoldIsolatedPipeline` and `OutOfFoldTargetEncoder` for smoothed inner-OOF target encoding without target leakage.
- Never include `target`, `fold`, or raw `__mlr_row_id` as model features unless explicitly verified as non-leaking.

## 2. High-Leverage Feature Engineering Patterns
- **Numeric interactions**: domain ratios, differences, products, log1p/Box-Cox transforms for skewed positive quantities, rank/quantile transforms.
- **Group aggregations**: compute group mean/std/min/max/count/skew on `ctx.train_df` only, then left-join onto `val_features_df` and `holdout_features_df` with safe fallback to global priors for unseen groups.
- **Missingness signals**: explicit binary `is_na_<col>` indicators and per-row missingness counts when missingness is informative.
- **High-cardinality categoricals**: frequency encoding + smoothed `OutOfFoldTargetEncoder` + rare-category bucketing.

## 3. Model Diversity Within & Beyond GBDTs
- Combine complementary tree builders: leaf-wise (`lightgbm`), depth-wise/exact (`xgboost`), oblivious symmetric trees (`catboost`), plus `HistGradientBoosting` or linear/MLP/TabNet-style residuals.
- Tune regularization (`min_child_samples`, `colsample_bytree`, `subsample`, `reg_alpha`, `reg_lambda`) whenever `train_val_gap` widens or `fold_std` spikes.
- Use `ctx.cancel_sentinel.check()` between folds/iterations and obey `ctx.threads`.
