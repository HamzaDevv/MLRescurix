---
name: vision-multimodal
description: Vision and multimodal feature extraction, augmentation, pretrained backbones (timm/torchvision), and cross-modal fusion inside isolated CV folds.
---

# Vision & Multimodal Pipelines Playbook

## 1. Companion Asset & Path Discipline
- Resolve image/media paths relative to `ctx.dev_dir` (never access `lockbox/`).
- Validate missing or corrupt files gracefully inside `fit_fold` and `predict` with deterministic zero/mean fallback embeddings plus an explicit `has_media` indicator.

## 2. Feature Extraction & Fine-Tuning
- For fast local CPU/MPS iteration, extract frozen pretrained backbone embeddings (`timm` or `torchvision`) with `torch.no_grad()` + `amp_autocast_context` and cache fold-independent embeddings safely (without target labels) or combine with tabular features.
- For heavy end-to-end fine-tuning or multi-epoch ViT/ConvNeXt training, route to Kaggle GPU when configured, applying fold-only augmentations (random crop/flip/color jitter on `train_df` only; deterministic resize/center-crop on validation/holdout).

## 3. Multimodal Fusion
- Combine vision embeddings (PCA/SVD compressed or projected via learned linear head) with tabular/text features.
- Keep separate unimodal and multimodal candidates in `APEX.md` so `GrandmasterEnsembler` can leverage OOF orthogonality across modalities.
