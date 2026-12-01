PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    problem_json TEXT NOT NULL,
    data_sha256 TEXT,
    status TEXT NOT NULL DEFAULT 'initialized',
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS rate_limit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider_key TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rate_limit_provider_ts
    ON rate_limit_events(provider_key, timestamp_ms);

CREATE TABLE IF NOT EXISTS provider_requests (
    request_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    role TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    request_sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    response_json TEXT,
    error TEXT,
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_provider_requests_project
    ON provider_requests(project_id, created_ms);

CREATE TABLE IF NOT EXISTS search_queries (
    attempt_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    sanitized_query TEXT NOT NULL,
    provider TEXT NOT NULL,
    status TEXT NOT NULL,
    result_count INTEGER NOT NULL DEFAULT 0,
    summary_text TEXT,
    sources_json TEXT,
    error TEXT,
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_search_queries_project
    ON search_queries(project_id, created_ms);

CREATE TABLE IF NOT EXISTS worker_leases (
    lease_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    role TEXT NOT NULL,
    pid INTEGER,
    memory_mb INTEGER NOT NULL,
    threads INTEGER NOT NULL,
    device TEXT NOT NULL,
    status TEXT NOT NULL,
    created_ms INTEGER NOT NULL,
    expires_ms INTEGER NOT NULL,
    released_ms INTEGER
);

CREATE INDEX IF NOT EXISTS idx_worker_leases_status
    ON worker_leases(status, expires_ms);

CREATE TABLE IF NOT EXISTS kaggle_accounts (
    username TEXT PRIMARY KEY,
    credential_ref TEXT NOT NULL,
    is_anchor INTEGER NOT NULL DEFAULT 0,
    gpu_hours_remaining REAL NOT NULL DEFAULT 30.0,
    tpu_hours_remaining REAL NOT NULL DEFAULT 20.0,
    last_dispatched_at_ms INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS kaggle_datasets (
    dataset_sha256 TEXT NOT NULL,
    account_username TEXT NOT NULL,
    dataset_slug TEXT NOT NULL,
    created_ms INTEGER NOT NULL,
    PRIMARY KEY (dataset_sha256, account_username)
);

CREATE TABLE IF NOT EXISTS kaggle_jobs (
    job_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    account_username TEXT NOT NULL,
    kernel_slug TEXT NOT NULL,
    state TEXT NOT NULL,
    accelerator TEXT NOT NULL,
    lease_token TEXT NOT NULL,
    manifest_sha256 TEXT,
    output_dir TEXT,
    error TEXT,
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    family TEXT NOT NULL,
    modality TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    oof_path TEXT,
    oof_sha256 TEXT,
    status TEXT NOT NULL DEFAULT 'registered',
    created_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluations (
    eval_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    split_kind TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    cv_score REAL,
    fold_scores_json TEXT,
    train_score REAL,
    train_val_gap REAL,
    latency_ms INTEGER,
    peak_rss_bytes INTEGER,
    critic_status TEXT,
    critic_json TEXT,
    created_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS bundles (
    bundle_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    bundle_dir TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 0,
    created_ms INTEGER NOT NULL
);

-- Session 4 / v5 Control-Plane Tables (idempotent extension)

CREATE TABLE IF NOT EXISTS directors (
    director_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    track_name TEXT NOT NULL,
    paradigm_focus TEXT NOT NULL,
    workspace_dir TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    turn_epoch INTEGER NOT NULL DEFAULT 0,
    budget_json TEXT NOT NULL DEFAULT '{}',
    last_report_json TEXT,
    updated_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_directors_project_status
    ON directors(project_id, status);

CREATE TABLE IF NOT EXISTS director_directives (
    directive_id TEXT PRIMARY KEY,
    director_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    min_epoch INTEGER NOT NULL DEFAULT 0,
    directive_text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_ms INTEGER NOT NULL,
    consumed_ms INTEGER
);

CREATE INDEX IF NOT EXISTS idx_director_directives_lookup
    ON director_directives(director_id, status, min_epoch);

CREATE TABLE IF NOT EXISTS agent_events (
    event_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    director_id TEXT,
    role TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_events_project
    ON agent_events(project_id, created_ms);

CREATE INDEX IF NOT EXISTS idx_agent_events_director
    ON agent_events(director_id, created_ms);

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    director_id TEXT,
    turn_epoch INTEGER NOT NULL DEFAULT 0,
    candidate_id TEXT,
    eval_id TEXT,
    source_sha256 TEXT,
    state_json TEXT NOT NULL,
    workspace_snapshot_dir TEXT,
    created_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_project_director
    ON checkpoints(project_id, director_id, created_ms);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    director_id TEXT,
    candidate_id TEXT,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    summary TEXT NOT NULL,
    producer TEXT NOT NULL,
    created_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_project_kind
    ON artifacts(project_id, kind, created_ms);

CREATE TABLE IF NOT EXISTS experiment_lineage (
    candidate_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    director_id TEXT,
    parent_candidate_id TEXT,
    mutation_kind TEXT NOT NULL,
    hypothesis_summary TEXT NOT NULL,
    diff_sha256 TEXT NOT NULL,
    eval_id TEXT,
    cv_score REAL,
    delta_cv_score REAL,
    verdict TEXT NOT NULL DEFAULT 'pending',
    created_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_experiment_lineage_project
    ON experiment_lineage(project_id, created_ms);

CREATE TABLE IF NOT EXISTS apex_entries (
    candidate_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    family TEXT NOT NULL,
    modality TEXT NOT NULL,
    eval_id TEXT NOT NULL,
    cv_score REAL NOT NULL,
    fold_std REAL NOT NULL DEFAULT 0.0,
    stability_score REAL NOT NULL,
    orthogonality_score REAL NOT NULL DEFAULT 1.0,
    is_global_top INTEGER NOT NULL DEFAULT 0,
    is_family_champion INTEGER NOT NULL DEFAULT 0,
    oof_path TEXT NOT NULL,
    source_path TEXT NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_apex_entries_project_score
    ON apex_entries(project_id, stability_score);
