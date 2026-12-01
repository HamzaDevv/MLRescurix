# AGENT.md — MLRescurix Cross-Session Engineering & Architecture Guide

> **For AI Coding Agents (Antigravity, Claude Code, Codex, Cursor)**:
> This file is the authoritative multi-session memory entrypoint for **MLRescurix v4**. Always read this file and the linked persistent docs at the start of every session before making changes.

---

## 1. Mission & Product Identity

**MLRescurix** is a frontier autonomous machine learning engineering harness whose sole purpose is to research, engineer, validate, ensemble, and **hand off Kaggle-Grandmaster-caliber, ready-to-publish ML models** across any data modality or problem formulation (tabular, text, vision, audio, time-series, panel, graphs, survival, ranking, or multimodal).

It replaces rigid AutoML templates with:
1. **Lean Rust Control Spine (`crates/harness`)**: Deterministic SQLite WAL state, data/split sealing & leakage guards, system resource admission (host RAM/CPU/MPS safety), rate-limited LLM & web search gateway, Kaggle cloud GPU pool, authoritative OOF/holdout scorer, and tamper-proof bundle verification.
2. **Two-Tier ReAct Coding-Agent ML Team (`python/src/mlrescurix`)**: Interactive `MainOrchestrator` + parallel `GrandmasterDirector`s and fresh-context specialist subagents (`DataDetective`, `KaggleResearcher`, `MLEngineerSubagent`s, zero-bias `IndependentCritic`, `GrandmasterEnsembler`) working inside isolated workspaces.
3. **Agent-Authored Pipelines + Web Research (Zero Hardcoded Model Zoos)**: Agents inspect the problem, query DeepSeek Web Search + load `SKILL.md` playbooks on demand when needed, and **write custom Python code directly** using any appropriate libraries (PyTorch, HuggingFace, `timm`, `torchaudio`, GBDTs, custom losses, etc.) backed by strictly modality-agnostic SDK safety/verifier/ensemble math utilities.
4. **Hybrid Compute Routing**: Fast parallel local iteration (Apple Silicon MPS / CPU under strict RAM & thread caps) paired with asynchronous Kaggle Cloud GPU/TPU execution.

---

## 2. Session Startup Protocol (Do This Every Session)

1. Read these persistent memory documents in order:
   - [`docs/REFACTOR_STATUS.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/REFACTOR_STATUS.md) — **Exact current phase, completed milestones, active blockers, and next step to execute.**
   - [`docs/ARCHITECTURE_V4.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/ARCHITECTURE_V4.md) — Target Rust/Python module map, contracts, and data flows.
   - [`docs/CONTINUATION_GUIDE.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/CONTINUATION_GUIDE.md) — Verification workflows & historical archive rules.
2. Inspect local repository health:
   ```sh
   git status --short
   cargo test --workspace
   PYTHONPATH=python/src python3 -m pytest python/tests -q
   ```
3. Do **NOT** revert to legacy v1–v3 designs (preserved only for reference on git branch `archive/v3-legacy`).

---

## 3. Non-Negotiable Engineering & ML Invariants

1. **Agent-First Generalism & Code-First Execution (Zero Hardcoding Rule)**:
   - Never embed dataset-specific, domain-specific, modality-specific model wrappers, or closed-set preset AutoML zoos into the Rust spine or Python SDK.
   - The harness supplies **only** problem-agnostic infrastructure (data sealing, compute leases, rate-limited gateway/search, OOF/holdout evaluation, OOM/device guards, fold-isolation wrappers, OOF ensemble math, and bundle verification).
   - Agents inspect *any* dataset/problem/modality, **use DeepSeek Web Search and on-demand `SKILL.md` playbooks when unfamiliar or seeking SOTA methods**, and **author bespoke Python pipelines directly** inside isolated workspaces under the universal `fit_fold` + `predict` contract.
2. **Zero Data Leakage & Holdout Sealing**:
   - Holdout lockbox labels (`y_holdout`) are physically withheld from all agents, feature transformers, and training workers.
   - Fold preprocessing (scaling, imputation, target encoding, projections, embeddings) must fit strictly on `train_idx` only.
   - Detect entity/group columns (`GroupKFold`/`StratifiedGroupKFold`) and temporal columns (`TimeSeriesSplit` / purge gap) automatically.
3. **Authoritative Evaluation Only**:
   - Candidate scripts never grade themselves. Only Rust/trusted `evaluator` computes official CV and holdout scores from persisted OOF prediction files.
4. **Unbiased Fresh-Context Critic**:
   - The Critic subagent starts with a clean context and receives only `DataDossier`, `CVContract`, code diff, authoritative fold metrics, train-val gap, and error-slice forensics — **never** the engineer's or director's persuasive rationale.
5. **Anti-Monoculture & Paradigm Diversity**:
   - Never default to single-family baselines when rich modalities, nonlinear structure, or diverse architectures can add signal; explore distinct model families via custom agent code and web research before finalizing.
6. **Host Resource Protection**:
   - Respect the Rust `ResourceGuardian` RAM/CPU/MPS caps (never saturate host RAM or spawn unbounded worker processes). Offload heavy CUDA/deep-learning workloads to Kaggle GPU asynchronously while iterating locally in parallel.
7. **Kaggle Anti-Ban Isolation**:
   - Only the single designated anchor account submits to competitions; compute-only accounts run strictly private kernels (`is_private=true`). Scrub staged payloads for secrets before every upload.
8. **Secret Hygiene**:
   - Never commit `.config/`, `.env`, API keys, tokens, SQLite state, raw datasets, or model weights to Git.
   - Primary LLM endpoint loads from env / `.config/deploy.env` (`M2_PROVIDER=deploy`, `M2_BASE_URL=https://api-cdn.deploy.com/api/v1`, `M2_MODEL_NAME=deepseek-ai/deepseek-v4.1-flash-1017`, `M2_REQUESTS_PER_SECOND=5`).
   - Web search loads `.config/deepseek.key` (or `DEEPSEEK_API_KEY`).
9. **Preserved Historical Archive**:
   - Never delete or mutate `docs/evidence/`, `docs/v2/`, or `data/official/`.
10. **Authorized Live Smoke Verification**:
   - Coding agents are explicitly pre-authorized to execute minimal live API and compute smoke tests against configured `.config/` endpoints (Deploy/DeepSeek LLM `tool_calls`, DeepSeek Web Search `/v1/tools/search`, and private Kaggle dataset/GPU kernel smoke runs) without stopping to ask for confirmation, provided `is_private=true`, secret scrubbing is enforced, no competition submission is made unless explicitly requested, and secrets are never printed.

---

## 4. Session Handoff Protocol (Mandatory Before Ending Any Session)

Before finishing any work session:
1. Run `cargo test --workspace`, `PYTHONPATH=python/src python3 -m pytest python/tests -q`, and `python3 -m compileall python/src python/tests`.
2. Verify `git status` shows no leaked secrets, `.config/`, `.sqlite`, or large artifacts staged.
3. Update [`docs/REFACTOR_STATUS.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/REFACTOR_STATUS.md) with:
   - What was completed and verified (with exact test counts and command results).
   - Any open issues or live checks remaining.
   - Exact starting instructions for the next session.
