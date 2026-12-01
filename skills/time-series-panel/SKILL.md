---
name: time-series-panel
description: Leakage-free temporal, forecasting, and panel data engineering (rolling/lag features, purge gaps, entity normalization, and temporal validation discipline).
---

# Time-Series & Panel Modeling Playbook

## 1. Temporal Integrity & Leakage Prevention
- Respect `cv_contract.json` `strategy` (`time_series` or `panel`) and `purge_gap`; **never** compute future-looking rolling windows, global target means across future timestamps, or backward-filled missing values across split boundaries.
- Construct lag, rolling mean/std/ewma, and time-since-event features causally (sorted by entity + timestamp, `shift(1)` before rolling if target-derived or contemporaneous).

## 2. Calendar, Periodic & Entity Features
- Extract cyclical encodings (`sin`/`cos` of hour, day-of-week, day-of-year), elapsed time since entity start, and inter-arrival deltas.
- Compute entity-level baseline statistics exclusively inside `ctx.train_df` for each fold; test cold-start entities safely.

## 3. Modeling & Validation Checks
- Compare fold-by-fold drift in `fold_scores` and `fold_std`; rising error on later folds indicates non-stationarity or covariate shift (consider recency sample weighting or predicting target deltas/residuals).
- Combine gradient-boosted lag models with sequence/MLP or linear autoregressive baselines for ensemble diversity.
