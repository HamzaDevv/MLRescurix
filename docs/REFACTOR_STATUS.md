# MLRescurix v4 Refactor Status & Multi-Session Memory

> **Last Updated**: 2026-12-01 (End of Session 5)
> **Active Phase**: Session 5 COMPLETE -> Ready for **Session 6**
> **Legacy Reference Branch**: `archive/v3-legacy` (commit `ee20b9f`)

---

## Session Progress Tracker

| Session | Scope | Status | Verified Checks |
|---|---|---|---|
| **Session 1** | Clean-slate v4 archive (`archive/v3-legacy`) & legacy prototype deletion, `AGENT.md` + `AGENTS.md` + `ARCHITECTURE_V4.md` + `REFACTOR_STATUS.md`, Rust `schema_v4` + `db` + `gateway` (`deploy` @ 5 RPS, base64 keys, `OutboundFilter`, `tool_calls`) + `web_search` (`.config/deepseek.key` `/v1/tools/search`) + `resource_guard`, Python `mlrescurix.config` & `rust_bridge` | `DONE` | `cargo test --locked --offline --workspace` (`19 unit + 3 CLI` passed), `pytest python/tests -v`, `python3 -m compileall`, live Deploy DeepSeek v4.1 Flash `tool_calls` smoke (`2130ms`), live DeepSeek Web Search `/v1/tools/search` smoke |
| **Session 2** | Rust `data_sealer.rs` (streaming CSV/Parquet/dir, SHA-256 lockbox, Stratified/KFold/Group/TimeSeries+purge/Panel CV + leak audit), `evaluator.rs` (16 Kaggle metrics + isolated custom Python metric + SQLite persistence), `kaggle_pool.rs` + `kaggle_runner.py` (`.config/kaggle*` discovery, single-anchor anti-ban, secret scrub, `mlr-dev-<sha[:12]>` cache, Nov 6 CLI quirks, async GPU) | `DONE` | `cargo test --locked --offline --workspace` (`19 unit + 3 CLI` passed), `PYTHONPATH=python/src python3 -m pytest python/tests -v` (`4` passed), `python3 -m compileall`, live Deploy DeepSeek v4.1 Flash `tool_calls` (`1595ms`), live DeepSeek Web Search (`2` results), live Kaggle private dataset upload+cache (`ahkhan786/mlr-dev-67b8329e1a29`) & kernel `wait_and_collect` + `manifest.json` SHA-256 + `roc_auc` OOF/holdout eval (`0.996` / `1.0`) |
| **Session 3** | Central `config/mlrescurix.json` loader + Universal Candidate v3 (`fit_fold`/`predict`, `kfold_bag` / `full_refit`, isolated subprocess `verifier.py` with `ProgressSink` JSONL telemetry, `CancelSentinel`, `peak_rss_bytes`, OOF-only `extract_error_forensics`) + Modality-Agnostic SDK (`oom_guard` + generic PyTorch/device helpers, fold-isolation `fe_primitives`, `ensemble_math` + OOF orthogonality) — 100% code-first, zero hardcoded models/modalities | `DONE` | `cargo test --locked --offline --workspace` (`19 unit + 3 CLI` passed), `PYTHONPATH=python/src python3 -m pytest python/tests -v` (`11` passed), `python3 -m compileall -q python/src python/tests` |
| **Session 4** | SQLite v5 control-plane tables (`directors`, `director_directives`, `agent_events`, `checkpoints`, `artifacts`, `experiment_lineage`, `apex_entries`) & `control_plane.rs` + CLI/bridge extensions; two-tier async `MainOrchestrator` (LLM decides `1..=max_parallel_directors`, user preemption) ↔ parallel `GrandmasterDirector`s (SQLite `turn_epoch`-fenced steering); ReAct `tool_calls` engine + fresh-context roles (`DataDetective`, `KaggleResearcher`, `MLEngineerSubagent`, zero-rationale `IndependentCritic`, `GrandmasterEnsembler`); progressive-disclosure `skills/*/SKILL.md` + `MEMORY.md` + `artifacts/INDEX.md` + `LINEAGE.md` + QD `APEX.md` (`compute_oof_orthogonality`) + checkpoints/crash recovery + Apex-protected `gc_prune` | `DONE` | `cargo test --locked --offline --workspace` (`21 unit + 4 CLI` passed), `PYTHONPATH=python/src python3 -m pytest python/tests -v` (`14` passed), `python3 -m compileall -q python/src python/tests`, live Deploy DeepSeek v4.1 Flash `tool_calls` + DeepSeek Web Search smoke via `MainOrchestrator` (`2` turns, `3` tool calls, `6964ms`) |
| **Session 5** | Micro-pilot fidelity gate & Hybrid Compute Router (Local Apple Silicon MPS/CPU vs Async Kaggle Cloud GPU) + `mlrescurix.bundle.v3` packager + Rust `verify-bundle` + interactive CLI `mlrescurix` | `DONE` | `cargo test --locked --offline --workspace` (`23 unit + 5 CLI` passed), `PYTHONPATH=python/src python3 -m pytest python/tests -v` (`19` passed), `python3 -m compileall -q python/src python/tests`, live PyTorch MPS micro-pilot (`460.02 MB` RSS) + `mlrescurix.bundle.v3` (`13` files verified) + live Deploy DeepSeek v4.1 Flash `MainOrchestrator` smoke (`2` turns, `1` tool call, `9005ms`) |
| **Session 6** | End-to-End Kaggle-Grandmaster Benchmarks (Amazon 2025 pricing beat `64.82` SMAPE + multi-modality suite), `README.md`, publish readiness | `NEXT_UP` | - |

---

## Verified Session 1–4 Details

- **Rust Spine (`crates/harness/src/`)**:
  - **Session 1**: `schema_v4.sql`, `db.rs`, `gateway.rs`, `web_search.rs`, `resource_guard.rs`, `lib.rs`, `main.rs`
  - **Session 2**: `data_sealer.rs`, `evaluator.rs`, `kaggle_pool.rs`, `main.rs`
  - **Session 4**: `schema_v4.sql` (v5 control-plane tables: `directors`, `director_directives`, `agent_events`, `checkpoints`, `artifacts`, `experiment_lineage`, `apex_entries`), `control_plane.rs`, `main.rs` (CLI CRUD + `reap-leases` + `recover-state`)
  - **Session 5**: `bundler.rs` (`verify_bundle` + `list_bundles` enforcing `mlrescurix.bundle.v3`, SHA-256 tamper manifest, symlink refusal, unlisted/missing file fail-closed checks, and SQLite `bundles` persistence), `main.rs` (`verify-bundle` + `list-bundles` + `Capabilities`), `resource_guard.rs` & `control_plane.rs` (PID+nanos+atomic-seq unique lease/event IDs)
- **Central Config (`config/mlrescurix.json`) & Python Layer (`python/src/mlrescurix/`)**:
  - `config.py`: Loads `config/mlrescurix.json` (`orchestrator`, `compute`, `data_sealer`, `apex_and_gc`, `skills_and_memory`, `privacy`, `llm` non-secret defaults) + `.config/` secret files + `env` overrides (`MLR_*`, `M2_*`), preserving backward compatibility when `config/mlrescurix.json` is absent.
  - `rust_bridge.py` & `kaggle_runner.py`: Typed Rust spine wrapper (including Session 4 control-plane CRUD/recovery and Session 5 `verify_bundle`/`list_bundles`) & `AsyncKaggleRunner` (`write_output_manifest`, `resolve_kaggle_input_dir`, `validate_output_url`).
  - **Session 3 Modality-Agnostic SDK (`python/src/mlrescurix/sdk/`)**:
    - `candidate.py`: Universal Candidate v3 (`BaseCandidate`, `CandidateMetadata`, `FoldContext`, `FoldFitResult`, `load_candidate`, `format_predictions_df`, `bag_predictions`) supporting class-based and function-based (`fit_fold`/`predict`) pipelines in `kfold_bag` and `full_refit` modes with open-ended `family`/`modality` metadata and deterministic SHA-256 module names.
    - `telemetry.py`: Bounded JSONL `ProgressSink` (`stage_started`, `fold_completed`, `oom_backoff`, `artifact_written`, `verified`), cooperative `CancelSentinel` (`CancelledError`), and OOF-only `extract_error_forensics(...)` (refusing `holdout_labels`, emitting residual quantiles, calibration bins/ECE, confusion pairs, worst rows, and feature-slice diagnostics).
    - `verifier.py`: `IsolatedVerifier` executing candidates in isolated subprocesses seeing only `dev/` (never `lockbox/`), acquiring/releasing Rust `ResourceGuardian` leases, enforcing `OMP_NUM_THREADS`/`torch.set_num_threads` caps, physically stripping `target_column` during validation and holdout `predict()`, auto-persisting fold/refit `model.joblib`/`model.pt` artifacts, capturing `latency_ms` + child `peak_rss_bytes`, invoking Rust `evaluate_predictions` (holdout evaluation strictly gated by `evaluate_holdout=True`), and optionally writing Kaggle `manifest.json`.
    - `oom_guard.py`: `select_device()` (`cuda` > `mps` > `cpu`), `clear_device_cache()`, `get_process_rss_bytes()`, `is_oom_error()`, `run_with_oom_backoff()`, `probe_max_batch_size()`, `amp_autocast_context()`, and generic `train_torch_epochs()` with gradient accumulation, grad clipping, and cooperative `CancelSentinel` checks.
    - `fe_primitives.py`: Strictly train-fold-only `assert_disjoint_indices`, `FoldSafeTransformer`, `FoldIsolatedPipeline`, and smoothed inner-OOF `OutOfFoldTargetEncoder`.
    - `ensemble_math.py`: Prediction-space `score_predictions`, `rank_average`, `caruana_hill_climbing`, `optimize_blend_weights` (`slsqp` / `nelder_mead`), leak-free `nested_cv_blend`, fold-aware `calibrate_probabilities` (`platt` / `isotonic` / `temperature`), `optimize_binary_threshold`, and `compute_oof_orthogonality` (residual Pearson/Spearman, prediction correlation, disagreement rate, per-candidate orthogonality score).
  - **Session 4 Two-Tier ReAct Control Plane, Knowledge & Specialist Roles (`python/src/mlrescurix/agent/`, `roles/`, `skills/*/SKILL.md`)**:
    - `agent/react_loop.py`: Native `tool_calls` ReAct engine over `RustHarnessBridge.chat(...)` with bounded output truncation, `context_compaction_trigger_ratio` history compaction preserving tool call/result pairs, turn-boundary hooks, and `ScriptedChatMockRouter`.
    - `agent/skills.py` & `skills/*/SKILL.md`: Progressive-disclosure `SkillLoader` + 6 problem-agnostic playbooks (`tabular-gbdt-fe`, `deep-learning-training`, `nlp-text-encoders`, `vision-multimodal`, `time-series-panel`, `ensembling-calibration`) + leak-guarded `ProjectMemoryManager` (`MEMORY.md`).
    - `agent/artifacts.py`, `lineage.py`, `apex.py`, `checkpoints.py`, `gc.py`: Open-ended `ArtifactRegistry` (`artifacts/INDEX.md` + SHA-256), `LineageGraph` (`LINEAGE.md` + unified diff SHA-256), Quality-Diversity `ApexTable` (`APEX.md`, Global Top-K + open-ended Per-Family Champions + `compute_stability_score` + `compute_oof_orthogonality`), `CheckpointManager` (snapshots + crash recovery reaping stale leases and surfacing running `kaggle_jobs`), and Apex-protected `gc_prune`.
    - `agent/director.py` & `orchestrator.py`: Async `MainOrchestrator` (LLM decides `1..=max_parallel_directors`, interactive `asyncio.Queue` preemption during `await_directors`, OOF-only leaderboard, end-to-end `certify_and_bundle` wiring gated holdout eval -> `package_bundle` -> Rust `verify_bundle`) ↔ parallel `GrandmasterDirector` tracks with SQLite `turn_epoch`-fenced turn-boundary steering.
    - `roles/`: `DataDetective` (`data_detective.py`), `KaggleResearcher` (`kaggle_researcher.py`), `MLEngineerSubagent` (`engineer.py` -> `HybridComputeRouter` + `run_micro_pilot` + `IsolatedVerifier`), zero-rationale fresh-context `IndependentCritic` (`critic.py` -> `evaluations.critic_json`), and `GrandmasterEnsembler` (`ensembler.py` -> `ensemble_math` + authoritative Rust OOF eval).
  - **Session 5 Hybrid Compute, Bundle v3 & Interactive CLI (`python/src/mlrescurix/compute/`, `bundle/`, `cli.py`)**:
    - `compute/micro_pilot.py` & `compute/router.py`: Bounded problem-agnostic micro-pilot probe (`run_micro_pilot`) measuring empirical throughput, `peak_rss_bytes`, device (`cuda`/`mps`/`cpu`), OOM behavior, and full-CV estimates; `HybridComputeRouter` routing between Local MPS/CPU (`ResourceGuardian` caps) and non-blocking async Kaggle Cloud GPU/TPU (`sync_dev_dataset` -> `submit_async` -> async polling -> `collect` + `manifest.json` SHA-256 -> Rust OOF eval) plus `reattach_running_jobs` crash recovery.
    - `bundle/packager.py`: Generates self-contained `mlrescurix.bundle.v3` directories for both single champions and `GrandmasterEnsembler` blends (`model/artifacts`, standalone target-stripping `predict.py`, HTTP `/health` + `/predict` `serve.py`, `Dockerfile`, `requirements.lock`, `model_card.md`, `eval_receipt.json`, optional `submission.csv`, and SHA-256 `manifest.json`), verified by Rust `verify_bundle`.
    - `cli.py` & `python/pyproject.toml`: Registered `mlrescurix = "mlrescurix.cli:main"` console script supporting `init`, `run` (interactive async stdin preemption + `--once`/`--auto`/`--mock`), `resume` (crash recovery + `--reattach-kaggle`), `status`, `steer`, `pause`, `cancel`, `verify-bundle`, and `gc`.
- **Tests**:
  - Rust: 23 unit tests (`cargo test --locked --offline --workspace --lib`) + 5 CLI integration tests (`session1_cli`, `session2_cli`, `session4_cli`, `session5_cli`).
  - Python: 19 integration/unit tests (`test_session1_foundation.py`, `test_session2_pipeline.py`, `test_session3_sdk.py`, `test_session4_orchestration.py`, `test_session5_compute_and_bundle.py`), plus `python3 -m compileall -q python/src python/tests`.

---

## Starting Instructions for Session 6

1. Read [`AGENT.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/AGENT.md), [`docs/ARCHITECTURE_V4.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/ARCHITECTURE_V4.md), and this file.
2. Execute **Session 6**:
   - Run End-to-End Kaggle-Grandmaster Benchmarks (including Amazon 2025 pricing benchmark beating `64.82` SMAPE + multi-modality suite) using the finalized v4 Rust spine, two-tier ReAct orchestrator, hybrid MPS/Kaggle compute router, and `mlrescurix.bundle.v3` certification pipeline.
   - Author/update `README.md` with architecture overview, installation, CLI usage, and benchmark results, and verify publish readiness.
3. Keep all Session 1–5 Rust and Python tests passing and update this ledger before concluding.

---

## Notes & Key Discoveries Carried Forward

- **Host Hardware**: Apple Silicon `arm64`, 8 CPU cores, 16 GB RAM, PyTorch `2.11.0` with **MPS available (`mps_available: True`, `cuda_available: False`)**, `transformers 5.9.0`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `optuna 5.0.0`, `pyarrow 23.0.0`, `safetensors 0.7.0`, `kaggle 2.2.4`.
- **macOS `/var` Symlink & `ru_maxrss` Notes**:
  - On macOS, `/var` is a symlink to `/private/var`, so symlink checks must inspect dataset roots/entries rather than ancestor system directories.
  - `resource.getrusage(RUSAGE_SELF).ru_maxrss` reports **bytes** on macOS (`sys.platform == "darwin"`) and **kilobytes** on Linux; `verifier.py` and `oom_guard.py` normalize accordingly.
- **Live Kaggle 2026 Runtime Quirks**:
  - Kaggle mounts private datasets under `/kaggle/input/datasets/<owner>/<slug>/` (in addition to legacy `/kaggle/input/<slug>/`); use `mlrescurix.kaggle_runner.resolve_kaggle_input_dir(...)` in remote scripts.
  - Kaggle's `www.kaggleusercontent.com` CDN can lag 1–3s behind `KernelWorkerStatus.COMPLETE`; `LiveKaggleCliTransport::download_kernel_output` retries cleanly until `manifest.json` is published.
- **Preserved Historical Assets**: `docs/evidence/`, `docs/v2/`, `data/official/`, and `.config/` remain untouched.
