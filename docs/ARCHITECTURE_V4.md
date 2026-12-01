# MLRescurix v4 Architecture Specification

> **Status**: Finalized V4 Blueprint (Supersedes v1–v3 prototypes archived on git branch `archive/v3-legacy`).

---

## 1. Design Philosophy

MLRescurix v4 solves the core flaw of automated ML harnesses: **rigid fixed-action loops, tabular-only bias, and single-threaded blocking orchestration**. It separates:

1. **Deterministic Rust Control Spine (`crates/harness`)**: Owns SQLite WAL state, data/split sealing & anti-leakage audits, system resource protection (host RAM/CPU/MPS), rate-limited LLM & web-search transport with privacy scrubbing, Kaggle multi-account GPU pool scheduling, authoritative OOF/holdout scoring, and tamper-evident bundle verification.
2. **Two-Tier Interactive ReAct Agent Control Plane (`python/src/mlrescurix`)**:
   - **Top-Level `MainOrchestrator`**: Always-active interactive agent owning the user conversation, problem framing, initial data sealing, non-blocking spawning/steering of `1..=max_parallel_directors` `GrandmasterDirector` tracks (LLM-decided), cross-track `GrandmasterEnsembler`, artifact/lineage browsing, and final bundle certification.
   - **`GrandmasterDirector` & Specialist Subagents**: Native OpenAI-style `tool_calls` coding agents operating in isolated workspaces with clean fresh contexts (`DataDetective`, `KaggleResearcher`, parallel `MLEngineerSubagent`s, unbiased `IndependentCritic`, `GrandmasterEnsembler`).
3. **Modality-Agnostic ML SDK (`mlrescurix.sdk`)**: Provides **only** universal, problem-agnostic infrastructure: Universal Candidate v3 (`fit_fold` + `predict`), isolated `verifier.py`, JSONL telemetry & OOF error-slice forensics, `oom_guard` + generic PyTorch hardware/loop utilities, strictly fold-isolated transform/encoding wrappers (`fe_primitives`), and pure prediction-space `ensemble_math` (blending, calibration, OOF residual orthogonality). **Zero** hardcoded model architectures or modality wrappers — agents author bespoke Python code directly using any libraries and consult DeepSeek Web Search + `SKILL.md` playbooks on demand.
4. **Knowledge, Memory & Lifecycle Hygiene**:
   - Central unified config (`config/mlrescurix.json` + `.config/` secret overlay).
   - Progressive-disclosure skills (`skills/<name>/SKILL.md`) loaded on demand + persistent global `AGENT.md` & per-project `MEMORY.md`.
   - Open-ended Artifact Registry (`.md`, `.png`, `.json`, `.parquet`, etc. with auto-maintained `artifacts/INDEX.md`), Experiment Lineage Graph (`LINEAGE.md`), Quality-Diversity **Apex Table** (`APEX.md`), persistent resumable checkpoints, and Apex-protected dead-code/checkpoint pruning (`gc_prune`).

### Core Architectural Rule: Agent-First Generalism & Code-First Execution
- **Zero Use-Case or Model Hardcoding**: Neither the Rust spine nor Python runtime/SDK may embed competition-specific regexes, column assumptions, fixed track counts, closed-set model wrappers (`tabular_nn`, `transfer_text`, `transfer_vision`, etc.), or closed-set artifact/transform registries.
- Agents dynamically inspect each dataset's modalities, relational schema, and metric, **query DeepSeek Web Search (`web_search`) and load modular `SKILL.md` playbooks on demand when needed**, decide track parallelism up to configured `max` limits, and **write custom Python pipelines directly**; the harness enforces **structural invariants** (zero leakage, host RAM safety, universal `fit_fold` + `predict` contract, authoritative OOF/holdout scoring, unbiased critic isolation, and tamper-proof bundling).

---

## 2. Repository Layout

```text
MLRescurix/
├── AGENT.md / AGENTS.md           # Global cross-session agent guide & invariants
├── Cargo.toml                     # Rust workspace
├── config/
│   ├── mlrescurix.json            # Central unified non-secret config (orchestrator max, compute, apex/gc, skills)
│   ├── default_policy.json        # Legacy-compatible policy defaults
│   └── provider.example.json      # Example non-secret provider config
├── skills/                        # [Session 4] Progressive-disclosure ML SKILL.md playbooks (loaded on demand)
├── crates/harness/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs                 # Public crate modules & shared types
│       ├── main.rs                # `mlrescurix-harness` CLI entrypoint
│       ├── schema_v4.sql          # Unified SQLite WAL schema (+ v5 orchestrator/lineage/apex/artifact tables)
│       ├── db.rs                  # Connection, migration, atomic transactional helpers
│       ├── gateway.rs             # Multi-provider HTTP (Deploy/DeepSeek/OpenRouter), 5 RPS rate limiter, OutboundFilter
│       ├── web_search.rs          # DeepSeek Search (/v1/tools/search + fallback) + privacy/injection filters
│       ├── resource_guard.rs      # Host RAM/CPU/MPS probe, worker leases, safe concurrency capping
│       ├── data_sealer.rs         # Lockbox carving, Stratified/KFold/Group/Time/Panel CV, leak audit
│       ├── kaggle_pool.rs         # Multi-account pool, dataset hash cache, secret scrub, async GPU jobs
│       ├── evaluator.rs           # Authoritative OOF & holdout scorer (16 metrics + isolated custom Python)
│       └── bundler.rs             # [Session 5] mlrescurix.bundle.v3 verification & tamper checks
├── python/
│   ├── pyproject.toml             # `mlrescurix` Python package + CLI
│   ├── src/mlrescurix/
│   │   ├── config.py              # Loads config/mlrescurix.json + .config/* secrets + env overrides
│   │   ├── rust_bridge.py         # Typed bridge to `mlrescurix-harness`
│   │   ├── kaggle_runner.py       # AsyncKaggleRunner, resolve_kaggle_input_dir, write_output_manifest
│   │   ├── sdk/                   # [Session 3] Candidate v3, verifier, telemetry, oom_guard + generic device helpers, fold-isolation wrappers, ensemble_math
│   │   ├── agent/                 # [Session 4] MainOrchestrator, ReAct loop, tool registry, skills, checkpoints, artifacts, lineage, apex, GC
│   │   ├── roles/                 # [Session 4] Detective, Researcher, Director, Engineer, Critic, Ensembler
│   │   ├── compute/               # [Session 5] Micro-pilot router: Local MPS/CPU vs Async Kaggle GPU
│   │   └── bundle/                # [Session 5] Publishable mlrescurix.bundle.v3 generator & server
│   └── tests/                     # Clean, fast v4 unit & integration tests
├── docs/
│   ├── ARCHITECTURE_V4.md         # This specification
│   ├── REFACTOR_STATUS.md         # Live multi-session progress checkpoint
│   ├── CONTINUATION_GUIDE.md      # Workflow & preserved historical rules
│   ├── evidence/                  # Preserved historical Oct–Nov 2026 campaign records
│   └── v2/                        # Preserved frozen benchmark contracts
└── data/official/                 # Preserved benchmark datasets
```

---

## 3. Core Subsystems & Contracts

### 3.1 Rust Control Spine (`crates/harness`)
- **Multi-Provider Gateway (`gateway.rs`)**: `deploy` (`deepseek-ai/deepseek-v4.1-flash-1017`), `deepseek`, `openrouter`, `openai_compatible`; base64 key support; SQLite sliding-window `M2_REQUESTS_PER_SECOND` (`5 RPS`) rate limiter; `OutboundFilter` privacy redaction; idempotent `request_id` replay fencing.
- **DeepSeek Web Search (`web_search.rs`)**: `.config/deepseek.key` `/v1/tools/search` + fallback, strict privacy query scrubber, prompt-injection sanitization.
- **Host System Resource Guardian (`resource_guard.rs`)**: Dynamic macOS/Linux RAM + CPU + MPS probing, 30% host RAM safety reserve, active SQLite `worker_leases` with dead-PID reaping & thread capping.
- **Data Sealer & Lockbox (`data_sealer.rs`)**: Streaming CSV/Parquet/directory ingestion with symlink refusal, physical separation of `lockbox/holdout_labels.csv` + `lockbox/dev_labels.csv` from `dev/`, deterministic `stratified`, `kfold`, `group`, `time_series` (+ `purge_gap`), and `panel` splits, plus automated cross-split/CV duplicate, group-overlap, and future-lookahead probes.
- **Authoritative Evaluator (`evaluator.rs`)**: Evaluates persisted OOF & holdout predictions against sealed lockbox labels across 16 standard metrics + isolated `-I` `python3` custom metric execution, computing fold dispersion and `train_val_gap`.
- **Kaggle Cloud Pool (`kaggle_pool.rs` + `kaggle_runner.py`)**: Multi-account discovery (`.config/kaggle.json`, `.config/kaggle-primary.token`, `.config/kaggle-secondary.token`), single-anchor competition submission isolation, secret/lockbox scrubbing, content-addressed private dataset cache (`mlr-dev-<sha256[:12]>`), dual `KAGGLE_KEY`/`KAGGLE_API_TOKEN`, `optimization-job-` slug fallback, multi-line `KernelWorkerStatus.<STATE>` parsing, `/kaggle/input/datasets/<owner>/<slug>` path resolution, CDN propagation retry, and `manifest.json` SHA-256 verification.

### 3.2 Central Configuration (`config/mlrescurix.json`)
All non-secret harness parameters and ceilings reside in one central config file (`config/mlrescurix.json`, with env/CLI overrides; secrets remain strictly in `.config/` / env):
- `orchestrator`: `max_parallel_directors` (ceiling — `MainOrchestrator` LLM decides `1..=max_parallel_directors` dynamically), `max_engineers_per_director`, `max_director_turns`, `max_engineer_turns`, `max_critic_turns`, `checkpoint_interval_turns`, `context_compaction_trigger_ratio`.
- `compute`: `host_ram_reserve_fraction`, `max_concurrent_local_workers`, `default_local_worker_timeout_seconds`, `kaggle_mode` (`auto|local_only|kaggle_prefer`), `kaggle_enable_secondary_accounts`.
- `data_sealer`: `default_n_folds`, `default_holdout_fraction`, `fail_on_leakage`, `max_dataset_mb`.
- `apex_and_gc`: `apex_top_k`, `apex_per_paradigm_k`, `fold_std_penalty_lambda`, `prune_interval_turns`, `max_workspace_disk_gb`, `keep_failed_checkpoints`.
- `skills_and_memory`: `skills_dir` (`"skills"`), `project_memory_filename` (`"MEMORY.md"`), `artifacts_index_filename` (`"artifacts/INDEX.md"`), `lineage_filename` (`"LINEAGE.md"`).

### 3.3 Two-Tier Interactive Control Plane (`MainOrchestrator` ↔ `GrandmasterDirector`)
- **`MainOrchestrator` (User-Facing Always-Active Control Plane)**:
  - Runs an async event loop where user input always preempts background waiting.
  - Tools: `invoke_data_detective`, `invoke_researcher`, `seal_data`, `inspect_resources`, `inspect_leaderboard` (OOF only during iteration), `inspect_artifacts` / `inspect_lineage` / `inspect_apex`, `load_skill`, `spawn_director`, `director_status`, `steer_director`, `request_report`, `pause_director` / `cancel_director`, `restore_checkpoint`, `gc_prune`, `invoke_ensembler`, `certify_and_bundle`.
  - Reads `DataDossier`, resource capacity, and `max_parallel_directors` and **decides via LLM reasoning** how many parallel `GrandmasterDirector` tracks to spawn and how to partition modalities/paradigms.
  - **Lockbox Guard**: Holdout evaluation is gated strictly to final certification (`certify_and_bundle`); iterative steering uses only OOF CV scores, fold dispersion, and error forensics.
- **`GrandmasterDirector` (Track Execution Campaign)**:
  - Runs inside its own isolated track workspace and budget slice.
  - **Turn-Boundary Steering + Epoch Fencing**: Maintains `turn_epoch` in SQLite (`directors` table). Between ReAct turns (never mid-tool-call or aborting active training), atomically consumes `director_directives` matching `(director_id, min_epoch <= turn_epoch)` and adapts without restarting ongoing jobs.
  - Emits concise structured `DirectorReport` snapshots and `agent_events` back to `MainOrchestrator` so `MainOrchestrator`'s context never fills with raw engineer logs.
- **Unbiased Fresh-Context `IndependentCritic` Wall**:
  - Always spawns with clean context receiving **only** `DataDossier`, `CVContract`, code diff, authoritative fold metrics, `train_val_gap`, and OOF error-slice forensics — never `MainOrchestrator` or `GrandmasterDirector` rationale.

### 3.4 Persistent Checkpoints, Artifacts, Lineage, Apex & GC
1. **Persistent Checkpoints & Recovery (`checkpoints` + SQLite WAL)**:
   - Periodic and milestone snapshots of orchestrator/director conversation state (`turn_epoch`, compacted history, active branch, pending directives, active `kaggle_jobs`) plus candidate artifact snapshots (`checkpoint_id`, `source_sha256`, `eval_id`).
   - Supports full process crash recovery (reaping dead `worker_leases`, reattaching running `kaggle_jobs`, resuming directors at `turn_epoch`) and explicit rollback/forking from any historical verified experiment.
2. **Open-Ended Artifact Registry (`artifacts/` + `artifacts/INDEX.md`)**:
   - Extensible registry without closed category enums: agents register any `.md`, `.png`, `.svg`, `.json`, `.html`, `.parquet` output (EDA reports, leakage audits, learning curves, residual plots, feature importance charts, model cards, error forensics, research briefs) with arbitrary `kind` tags, summary, producer, and SHA-256. Auto-updates `artifacts/INDEX.md`.
3. **Progressive-Disclosure `SKILL.md` + Web Research + `MEMORY.md`**:
   - Modular `skills/<name>/SKILL.md` playbooks covering techniques across arbitrary ML domains (loaded on demand via `load_skill(name)` — never hardcoded into Python wrappers or stuffed into every prompt), paired with live DeepSeek Web Search (`web_search`) whenever agents need fresh SOTA ideas, library patterns, or architecture guidance.
   - Per-project `MEMORY.md` persists verified dataset/hardware lessons across turns/resumes (zero holdout info).
4. **Experiment Lineage Graph (`LINEAGE.md`) & Error-Slice Forensics**:
   - Every candidate links `(candidate_id, parent_candidate_id, mutation_kind, hypothesis_summary, diff_sha, delta_cv_score, verdict)` into `LINEAGE.md` and SQLite, preventing blind retries.
   - Every verified OOF run automatically extracts compact OOF residual/confusion error slices (`error_forensics.json`) for surgical next iterations and critic inspection.
5. **Quality-Diversity Apex Table (`APEX.md`) + OOF Orthogonality**:
   - Tracks both **Global Top-K** (ranked by stability-adjusted CV `score - λ * fold_std`) AND **Per-Family Champions** grouped by open-ended agent-supplied family/paradigm tags (never a closed hardcoded list) plus pairwise **OOF residual correlation** so diverse, complementary ensemble models are preserved even when not #1 individually.
6. **Apex-Protected Dead-Code & Artifact Garbage Collection (`gc_prune`)**:
   - Periodically prunes failed/superseded workspace branches, temporary scripts, and heavy non-Apex weights (`*.pt`, `*.safetensors`, `*.bin`), keeping lightweight SQLite failure tombstones (`lineage` + `critic_json`), while **strictly protecting** all Apex champions, ancestor diffs, active jobs/leases, `.md` reports, plots, and `INDEX.md` / `LINEAGE.md` / `APEX.md`.

### 3.5 Universal Candidate v3, Telemetry & Bundle v3 (`Sessions 3 & 5`)
- Candidates implement `fit_fold` + `predict` (`kfold_bag` or `full_refit`) inside isolated subprocesses receiving **only** `dev/` (never `lockbox/`).
- Session 3's `verifier.py` and `oom_guard.py` / DL loops expose:
  - Bounded JSONL `ProgressSink` (`progress.jsonl` emitting `stage_started`, `fold_completed`, `oom_backoff`, `artifact_written`, `verified`).
  - `VerificationReceipt` recording `latency_ms`, `peak_rss_bytes`, authoritative Rust `eval_id`/`cv_score`/`fold_std`/`train_val_gap`, and OOF error-slice summary.
  - Cooperative cancellation sentinel checked cleanly between folds/epochs.
- Publishable `mlrescurix.bundle.v3` includes `manifest.json` (SHA-256 tamper manifest), trained artifacts, standalone `predict.py`, HTTP `serve.py`, `Dockerfile`, `requirements.lock`, `model_card.md`, `eval_receipt.json`, and verified `submission.csv` when test data is supplied.
