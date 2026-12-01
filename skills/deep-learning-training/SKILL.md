---
name: deep-learning-training
description: Device-safe PyTorch training patterns (CUDA, Apple Silicon MPS, CPU), AMP autocast, OOM batch-size backoff, gradient accumulation, and fold-safe normalization under MLRescurix SDK.
---

# Deep Learning Training & Hardware Guard Playbook

## 1. Device Selection & Memory Safety
- Use `mlrescurix.sdk.oom_guard.select_device(ctx.device)` (`cuda` > `mps` > `cpu`) and `configure_torch_threads(ctx.threads)`.
- Wrap training step/epoch loops with `run_with_oom_backoff` or `probe_max_batch_size` so batch sizes step down cleanly on MPS/CUDA OOM instead of crashing.
- Use `amp_autocast_context(device)` and `train_torch_epochs(...)` for gradient accumulation, `max_grad_norm` clipping, and cooperative `ctx.cancel_sentinel` checks.

## 2. Optimization & Generalization
- Standardize numeric inputs and tokenize/normalize text or media strictly using parameters learned on `ctx.train_df`.
- Pair AdamW (`weight_decay` 1e-4 to 1e-2) with cosine annealing + warmup, early stopping on `ctx.val_features_df` (never on holdout), and label smoothing or dropout/mixup when `train_val_gap` grows.
- Set deterministic seeds per fold (`ctx.seed + ctx.fold`) and clear device cache (`clear_device_cache(device)`) between folds.

## 3. Custom Architectures
- Write custom `torch.nn.Module` architectures directly in candidate Python modules: residual MLPs with LayerNorm + SiLU, entity embeddings for categoricals, 1D-CNN/Transformer encoders, or multimodal fusion heads.
- Save fold checkpoints into `ctx.artifact_dir` and return lightweight predictions via `predict(model, features_df, ctx)`.
