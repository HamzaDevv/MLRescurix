---
name: nlp-text-encoders
description: Text representation and modeling strategies ranging from character/word TF-IDF + linear/SVD pipelines to pretrained Transformer encoders and multimodal text+tabular fusion.
---

# NLP & Text Encoders Playbook

## 1. Fast Complementary Baselines
- Build multi-scale sparse representations (`TfidfVectorizer` word 1-3 ngrams + char_wb 3-5 ngrams, `sublinear_tf=True`) fitted strictly on `ctx.train_df` text columns.
- Pair sparse TF-IDF with regularized linear models (`Ridge`, `LogisticRegression`, `SGDClassifier`) or truncated SVD components feeding GBDTs — these provide strong orthogonal signal to neural encoders.

## 2. Pretrained Transformer Encoders
- Load compact or domain-appropriate `transformers` backbones (check local cache / offline availability or Kaggle GPU pool for large backbones).
- Extract pooled embeddings (`mean` + `CLS`/attention pooling) or fine-tune end-to-end with discriminative learning rates and layer-wise decay.
- Concatenate structured numeric/categorical features via an MLP fusion head or stack out-of-fold text encoder probabilities/logits into downstream GBDTs (never leak validation text targets).

## 3. Text Hygiene & Error Forensics
- Inspect `error_forensics.json` slice diagnostics for text length regimes, missing/empty text, or rare tokens causing large residuals.
- Clip extreme sequence lengths dynamically (e.g., 95th percentile on `ctx.train_df`) to balance memory and throughput.
