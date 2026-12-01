use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    db::{now_ms, sha256_hex, StateStore},
    resource_guard::reap_stale_leases,
    Result,
};

static CP_SEQ: AtomicU64 = AtomicU64::new(1);

fn gen_id(prefix: &str, seed: &str) -> String {
    let now = now_ms();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = CP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let hash = sha256_hex(format!("{prefix}:{seed}:{now}:{nanos}:{pid}:{seq}").as_bytes());
    format!("{prefix}-{now}-{}", &hash[..12])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterCandidateInput {
    pub candidate_id: String,
    pub project_id: String,
    #[serde(default = "default_branch")]
    pub branch_id: String,
    pub family: String,
    pub modality: String,
    pub source_sha256: String,
    #[serde(default = "default_json_obj")]
    pub spec_json: Value,
    #[serde(default)]
    pub oof_path: Option<String>,
    #[serde(default)]
    pub oof_sha256: Option<String>,
    #[serde(default = "default_registered")]
    pub status: String,
}

fn default_branch() -> String {
    "main".into()
}
fn default_registered() -> String {
    "registered".into()
}
fn default_json_obj() -> Value {
    json!({})
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRecord {
    pub candidate_id: String,
    pub project_id: String,
    pub branch_id: String,
    pub family: String,
    pub modality: String,
    pub source_sha256: String,
    pub spec_json: Value,
    pub oof_path: Option<String>,
    pub oof_sha256: Option<String>,
    pub status: String,
    pub created_ms: i64,
}

pub fn register_candidate(store: &StateStore, input: &RegisterCandidateInput) -> Result<CandidateRecord> {
    let conn = store.connect()?;
    let now = now_ms();
    let spec_str = serde_json::to_string(&input.spec_json).map_err(|e| e.to_string())?;
    conn.execute(
        "INSERT INTO candidates(
            candidate_id, project_id, branch_id, family, modality, source_sha256,
            spec_json, oof_path, oof_sha256, status, created_ms
         ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
         ON CONFLICT(candidate_id) DO UPDATE SET
            branch_id=excluded.branch_id,
            family=excluded.family,
            modality=excluded.modality,
            source_sha256=excluded.source_sha256,
            spec_json=excluded.spec_json,
            oof_path=COALESCE(excluded.oof_path, candidates.oof_path),
            oof_sha256=COALESCE(excluded.oof_sha256, candidates.oof_sha256),
            status=excluded.status",
        params![
            input.candidate_id,
            input.project_id,
            input.branch_id,
            input.family,
            input.modality,
            input.source_sha256,
            spec_str,
            input.oof_path,
            input.oof_sha256,
            input.status,
            now
        ],
    )
    .map_err(|e| format!("failed registering candidate: {e}"))?;

    Ok(CandidateRecord {
        candidate_id: input.candidate_id.clone(),
        project_id: input.project_id.clone(),
        branch_id: input.branch_id.clone(),
        family: input.family.clone(),
        modality: input.modality.clone(),
        source_sha256: input.source_sha256.clone(),
        spec_json: input.spec_json.clone(),
        oof_path: input.oof_path.clone(),
        oof_sha256: input.oof_sha256.clone(),
        status: input.status.clone(),
        created_ms: now,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationRow {
    pub eval_id: String,
    pub project_id: String,
    pub candidate_id: String,
    pub split_kind: String,
    pub metric_name: String,
    pub cv_score: Option<f64>,
    pub fold_scores: Value,
    pub train_score: Option<f64>,
    pub train_val_gap: Option<f64>,
    pub latency_ms: Option<i64>,
    pub peak_rss_bytes: Option<i64>,
    pub critic_status: Option<String>,
    pub critic_json: Option<Value>,
    pub created_ms: i64,
}

pub fn list_evaluations(
    store: &StateStore,
    project_id: &str,
    split_kind: Option<&str>,
    limit: usize,
) -> Result<Vec<EvaluationRow>> {
    let conn = store.connect()?;
    let lim = limit.clamp(1, 500) as i64;
    let sql = if split_kind.is_some() {
        "SELECT eval_id, project_id, candidate_id, split_kind, metric_name, cv_score,
                fold_scores_json, train_score, train_val_gap, latency_ms, peak_rss_bytes,
                critic_status, critic_json, created_ms
         FROM evaluations
         WHERE project_id=?1 AND split_kind=?2
         ORDER BY created_ms DESC LIMIT ?3"
    } else {
        "SELECT eval_id, project_id, candidate_id, split_kind, metric_name, cv_score,
                fold_scores_json, train_score, train_val_gap, latency_ms, peak_rss_bytes,
                critic_status, critic_json, created_ms
         FROM evaluations
         WHERE project_id=?1
         ORDER BY created_ms DESC LIMIT ?2"
    };
    let mut stmt = conn.prepare(sql).map_err(|e| e.to_string())?;
    let map_row = |r: &rusqlite::Row| -> rusqlite::Result<EvaluationRow> {
        let fs_raw: Option<String> = r.get(6)?;
        let cj_raw: Option<String> = r.get(12)?;
        Ok(EvaluationRow {
            eval_id: r.get(0)?,
            project_id: r.get(1)?,
            candidate_id: r.get(2)?,
            split_kind: r.get(3)?,
            metric_name: r.get(4)?,
            cv_score: r.get(5)?,
            fold_scores: fs_raw
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_else(|| json!([])),
            train_score: r.get(7)?,
            train_val_gap: r.get(8)?,
            latency_ms: r.get(9)?,
            peak_rss_bytes: r.get(10)?,
            critic_status: r.get(11)?,
            critic_json: cj_raw.and_then(|s| serde_json::from_str(&s).ok()),
            created_ms: r.get(13)?,
        })
    };
    let rows = if let Some(sk) = split_kind {
        stmt.query_map(params![project_id, sk, lim], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?
    } else {
        stmt.query_map(params![project_id, lim], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?
    };
    Ok(rows)
}

pub fn update_evaluation_critic(
    store: &StateStore,
    eval_id: &str,
    critic_status: &str,
    critic_json: &Value,
) -> Result<bool> {
    let conn = store.connect()?;
    let cj_str = serde_json::to_string(critic_json).map_err(|e| e.to_string())?;
    let updated = conn
        .execute(
            "UPDATE evaluations SET critic_status=?2, critic_json=?3 WHERE eval_id=?1",
            params![eval_id, critic_status, cj_str],
        )
        .map_err(|e| format!("failed updating evaluation critic: {e}"))?;
    if updated == 0 {
        return Err(format!("evaluation '{eval_id}' not found"));
    }
    Ok(true)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertDirectorInput {
    pub director_id: String,
    pub project_id: String,
    pub track_name: String,
    pub paradigm_focus: String,
    pub workspace_dir: String,
    #[serde(default = "default_running")]
    pub status: String,
    #[serde(default)]
    pub turn_epoch: i64,
    #[serde(default = "default_json_obj")]
    pub budget_json: Value,
    #[serde(default)]
    pub last_report_json: Option<Value>,
}

fn default_running() -> String {
    "running".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectorRecord {
    pub director_id: String,
    pub project_id: String,
    pub track_name: String,
    pub paradigm_focus: String,
    pub workspace_dir: String,
    pub status: String,
    pub turn_epoch: i64,
    pub budget_json: Value,
    pub last_report_json: Option<Value>,
    pub updated_ms: i64,
}

pub fn upsert_director(store: &StateStore, input: &UpsertDirectorInput) -> Result<DirectorRecord> {
    let conn = store.connect()?;
    let now = now_ms();
    let budget_str = serde_json::to_string(&input.budget_json).map_err(|e| e.to_string())?;
    let report_str = input
        .last_report_json
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|e| e.to_string())?;

    conn.execute(
        "INSERT INTO directors(
            director_id, project_id, track_name, paradigm_focus, workspace_dir,
            status, turn_epoch, budget_json, last_report_json, updated_ms
         ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(director_id) DO UPDATE SET
            track_name=excluded.track_name,
            paradigm_focus=excluded.paradigm_focus,
            workspace_dir=excluded.workspace_dir,
            status=excluded.status,
            turn_epoch=excluded.turn_epoch,
            budget_json=excluded.budget_json,
            last_report_json=COALESCE(excluded.last_report_json, directors.last_report_json),
            updated_ms=excluded.updated_ms",
        params![
            input.director_id,
            input.project_id,
            input.track_name,
            input.paradigm_focus,
            input.workspace_dir,
            input.status,
            input.turn_epoch,
            budget_str,
            report_str,
            now
        ],
    )
    .map_err(|e| format!("failed upserting director: {e}"))?;

    get_director(store, &input.director_id)?
        .ok_or_else(|| "director disappeared after upsert".into())
}

pub fn get_director(store: &StateStore, director_id: &str) -> Result<Option<DirectorRecord>> {
    let conn = store.connect()?;
    conn.query_row(
        "SELECT director_id, project_id, track_name, paradigm_focus, workspace_dir,
                status, turn_epoch, budget_json, last_report_json, updated_ms
         FROM directors WHERE director_id=?1",
        params![director_id],
        |r| {
            let b_str: String = r.get(7)?;
            let lr_str: Option<String> = r.get(8)?;
            Ok(DirectorRecord {
                director_id: r.get(0)?,
                project_id: r.get(1)?,
                track_name: r.get(2)?,
                paradigm_focus: r.get(3)?,
                workspace_dir: r.get(4)?,
                status: r.get(5)?,
                turn_epoch: r.get(6)?,
                budget_json: serde_json::from_str(&b_str).unwrap_or_else(|_| json!({})),
                last_report_json: lr_str.and_then(|s| serde_json::from_str(&s).ok()),
                updated_ms: r.get(9)?,
            })
        },
    )
    .optional()
    .map_err(|e| format!("failed querying director: {e}"))
}

pub fn list_directors(store: &StateStore, project_id: &str) -> Result<Vec<DirectorRecord>> {
    let conn = store.connect()?;
    let mut stmt = conn
        .prepare(
            "SELECT director_id, project_id, track_name, paradigm_focus, workspace_dir,
                    status, turn_epoch, budget_json, last_report_json, updated_ms
             FROM directors WHERE project_id=?1 ORDER BY updated_ms DESC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![project_id], |r| {
            let b_str: String = r.get(7)?;
            let lr_str: Option<String> = r.get(8)?;
            Ok(DirectorRecord {
                director_id: r.get(0)?,
                project_id: r.get(1)?,
                track_name: r.get(2)?,
                paradigm_focus: r.get(3)?,
                workspace_dir: r.get(4)?,
                status: r.get(5)?,
                turn_epoch: r.get(6)?,
                budget_json: serde_json::from_str(&b_str).unwrap_or_else(|_| json!({})),
                last_report_json: lr_str.and_then(|s| serde_json::from_str(&s).ok()),
                updated_ms: r.get(9)?,
            })
        })
        .map_err(|e| e.to_string())?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnqueueDirectiveInput {
    #[serde(default)]
    pub directive_id: Option<String>,
    pub director_id: String,
    pub project_id: String,
    #[serde(default)]
    pub min_epoch: i64,
    pub directive_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectiveRecord {
    pub directive_id: String,
    pub director_id: String,
    pub project_id: String,
    pub min_epoch: i64,
    pub directive_text: String,
    pub status: String,
    pub created_ms: i64,
    pub consumed_ms: Option<i64>,
}

pub fn enqueue_directive(store: &StateStore, input: &EnqueueDirectiveInput) -> Result<DirectiveRecord> {
    let conn = store.connect()?;
    let now = now_ms();
    let directive_id = input
        .directive_id
        .clone()
        .unwrap_or_else(|| gen_id("dir", &format!("{}:{}", input.director_id, input.min_epoch)));
    conn.execute(
        "INSERT INTO director_directives(
            directive_id, director_id, project_id, min_epoch, directive_text, status, created_ms
         ) VALUES(?1, ?2, ?3, ?4, ?5, 'pending', ?6)",
        params![
            directive_id,
            input.director_id,
            input.project_id,
            input.min_epoch,
            input.directive_text,
            now
        ],
    )
    .map_err(|e| format!("failed enqueuing directive: {e}"))?;

    Ok(DirectiveRecord {
        directive_id,
        director_id: input.director_id.clone(),
        project_id: input.project_id.clone(),
        min_epoch: input.min_epoch,
        directive_text: input.directive_text.clone(),
        status: "pending".into(),
        created_ms: now,
        consumed_ms: None,
    })
}

pub fn consume_directives(
    store: &StateStore,
    director_id: &str,
    current_epoch: i64,
) -> Result<Vec<DirectiveRecord>> {
    let mut conn = store.connect()?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| format!("failed starting consume_directives tx: {e}"))?;
    let now = now_ms();

    let mut rows: Vec<DirectiveRecord> = {
        let mut stmt = tx
            .prepare(
                "SELECT directive_id, director_id, project_id, min_epoch, directive_text, status, created_ms, consumed_ms
                 FROM director_directives
                 WHERE director_id=?1 AND status='pending' AND min_epoch <= ?2
                 ORDER BY created_ms ASC",
            )
            .map_err(|e| e.to_string())?;
        let mapped = stmt
            .query_map(params![director_id, current_epoch], |r| {
                Ok(DirectiveRecord {
                    directive_id: r.get(0)?,
                    director_id: r.get(1)?,
                    project_id: r.get(2)?,
                    min_epoch: r.get(3)?,
                    directive_text: r.get(4)?,
                    status: r.get(5)?,
                    created_ms: r.get(6)?,
                    consumed_ms: r.get(7)?,
                })
            })
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        mapped
    };

    for row in &mut rows {
        tx.execute(
            "UPDATE director_directives SET status='consumed', consumed_ms=?2 WHERE directive_id=?1",
            params![row.directive_id, now],
        )
        .map_err(|e| e.to_string())?;
        row.status = "consumed".into();
        row.consumed_ms = Some(now);
    }

    tx.commit().map_err(|e| format!("failed committing consume_directives: {e}"))?;
    Ok(rows)
}

pub fn list_directives(store: &StateStore, director_id: &str) -> Result<Vec<DirectiveRecord>> {
    let conn = store.connect()?;
    let mut stmt = conn
        .prepare(
            "SELECT directive_id, director_id, project_id, min_epoch, directive_text, status, created_ms, consumed_ms
             FROM director_directives WHERE director_id=?1 ORDER BY created_ms ASC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![director_id], |r| {
            Ok(DirectiveRecord {
                directive_id: r.get(0)?,
                director_id: r.get(1)?,
                project_id: r.get(2)?,
                min_epoch: r.get(3)?,
                directive_text: r.get(4)?,
                status: r.get(5)?,
                created_ms: r.get(6)?,
                consumed_ms: r.get(7)?,
            })
        })
        .map_err(|e| e.to_string())?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordAgentEventInput {
    #[serde(default)]
    pub event_id: Option<String>,
    pub project_id: String,
    #[serde(default)]
    pub director_id: Option<String>,
    pub role: String,
    pub event_type: String,
    #[serde(default = "default_json_obj")]
    pub payload_json: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEventRecord {
    pub event_id: String,
    pub project_id: String,
    pub director_id: Option<String>,
    pub role: String,
    pub event_type: String,
    pub payload_json: Value,
    pub created_ms: i64,
}

pub fn record_agent_event(store: &StateStore, input: &RecordAgentEventInput) -> Result<AgentEventRecord> {
    let conn = store.connect()?;
    let now = now_ms();
    let event_id = input
        .event_id
        .clone()
        .unwrap_or_else(|| gen_id("evt", &format!("{}:{}:{}", input.project_id, input.role, input.event_type)));
    let payload_str = serde_json::to_string(&input.payload_json).map_err(|e| e.to_string())?;
    conn.execute(
        "INSERT INTO agent_events(event_id, project_id, director_id, role, event_type, payload_json, created_ms)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            event_id,
            input.project_id,
            input.director_id,
            input.role,
            input.event_type,
            payload_str,
            now
        ],
    )
    .map_err(|e| format!("failed recording agent_event: {e}"))?;

    Ok(AgentEventRecord {
        event_id,
        project_id: input.project_id.clone(),
        director_id: input.director_id.clone(),
        role: input.role.clone(),
        event_type: input.event_type.clone(),
        payload_json: input.payload_json.clone(),
        created_ms: now,
    })
}

pub fn list_agent_events(
    store: &StateStore,
    project_id: &str,
    director_id: Option<&str>,
    limit: usize,
) -> Result<Vec<AgentEventRecord>> {
    let conn = store.connect()?;
    let lim = limit.clamp(1, 500) as i64;
    let map_row = |r: &rusqlite::Row| -> rusqlite::Result<AgentEventRecord> {
        let p_str: String = r.get(5)?;
        Ok(AgentEventRecord {
            event_id: r.get(0)?,
            project_id: r.get(1)?,
            director_id: r.get(2)?,
            role: r.get(3)?,
            event_type: r.get(4)?,
            payload_json: serde_json::from_str(&p_str).unwrap_or_else(|_| json!({})),
            created_ms: r.get(6)?,
        })
    };
    if let Some(did) = director_id {
        let mut stmt = conn
            .prepare(
                "SELECT event_id, project_id, director_id, role, event_type, payload_json, created_ms
                 FROM agent_events WHERE project_id=?1 AND director_id=?2
                 ORDER BY created_ms DESC LIMIT ?3",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![project_id, did, lim], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    } else {
        let mut stmt = conn
            .prepare(
                "SELECT event_id, project_id, director_id, role, event_type, payload_json, created_ms
                 FROM agent_events WHERE project_id=?1
                 ORDER BY created_ms DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![project_id, lim], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveCheckpointInput {
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    pub project_id: String,
    #[serde(default)]
    pub director_id: Option<String>,
    #[serde(default)]
    pub turn_epoch: i64,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub eval_id: Option<String>,
    #[serde(default)]
    pub source_sha256: Option<String>,
    #[serde(default = "default_json_obj")]
    pub state_json: Value,
    #[serde(default)]
    pub workspace_snapshot_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub checkpoint_id: String,
    pub project_id: String,
    pub director_id: Option<String>,
    pub turn_epoch: i64,
    pub candidate_id: Option<String>,
    pub eval_id: Option<String>,
    pub source_sha256: Option<String>,
    pub state_json: Value,
    pub workspace_snapshot_dir: Option<String>,
    pub created_ms: i64,
}

pub fn save_checkpoint(store: &StateStore, input: &SaveCheckpointInput) -> Result<CheckpointRecord> {
    let conn = store.connect()?;
    let now = now_ms();
    let checkpoint_id = input
        .checkpoint_id
        .clone()
        .unwrap_or_else(|| gen_id("ckpt", &format!("{}:{}", input.project_id, input.turn_epoch)));
    let state_str = serde_json::to_string(&input.state_json).map_err(|e| e.to_string())?;
    conn.execute(
        "INSERT INTO checkpoints(
            checkpoint_id, project_id, director_id, turn_epoch, candidate_id,
            eval_id, source_sha256, state_json, workspace_snapshot_dir, created_ms
         ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(checkpoint_id) DO UPDATE SET
            turn_epoch=excluded.turn_epoch,
            candidate_id=excluded.candidate_id,
            eval_id=excluded.eval_id,
            source_sha256=excluded.source_sha256,
            state_json=excluded.state_json,
            workspace_snapshot_dir=excluded.workspace_snapshot_dir",
        params![
            checkpoint_id,
            input.project_id,
            input.director_id,
            input.turn_epoch,
            input.candidate_id,
            input.eval_id,
            input.source_sha256,
            state_str,
            input.workspace_snapshot_dir,
            now
        ],
    )
    .map_err(|e| format!("failed saving checkpoint: {e}"))?;

    get_checkpoint(store, &checkpoint_id)?
        .ok_or_else(|| "checkpoint disappeared after save".into())
}

pub fn get_checkpoint(store: &StateStore, checkpoint_id: &str) -> Result<Option<CheckpointRecord>> {
    let conn = store.connect()?;
    conn.query_row(
        "SELECT checkpoint_id, project_id, director_id, turn_epoch, candidate_id,
                eval_id, source_sha256, state_json, workspace_snapshot_dir, created_ms
         FROM checkpoints WHERE checkpoint_id=?1",
        params![checkpoint_id],
        |r| {
            let st_str: String = r.get(7)?;
            Ok(CheckpointRecord {
                checkpoint_id: r.get(0)?,
                project_id: r.get(1)?,
                director_id: r.get(2)?,
                turn_epoch: r.get(3)?,
                candidate_id: r.get(4)?,
                eval_id: r.get(5)?,
                source_sha256: r.get(6)?,
                state_json: serde_json::from_str(&st_str).unwrap_or_else(|_| json!({})),
                workspace_snapshot_dir: r.get(8)?,
                created_ms: r.get(9)?,
            })
        },
    )
    .optional()
    .map_err(|e| format!("failed querying checkpoint: {e}"))
}

pub fn list_checkpoints(
    store: &StateStore,
    project_id: &str,
    director_id: Option<&str>,
) -> Result<Vec<CheckpointRecord>> {
    let conn = store.connect()?;
    let map_row = |r: &rusqlite::Row| -> rusqlite::Result<CheckpointRecord> {
        let st_str: String = r.get(7)?;
        Ok(CheckpointRecord {
            checkpoint_id: r.get(0)?,
            project_id: r.get(1)?,
            director_id: r.get(2)?,
            turn_epoch: r.get(3)?,
            candidate_id: r.get(4)?,
            eval_id: r.get(5)?,
            source_sha256: r.get(6)?,
            state_json: serde_json::from_str(&st_str).unwrap_or_else(|_| json!({})),
            workspace_snapshot_dir: r.get(8)?,
            created_ms: r.get(9)?,
        })
    };
    if let Some(did) = director_id {
        let mut stmt = conn
            .prepare(
                "SELECT checkpoint_id, project_id, director_id, turn_epoch, candidate_id,
                        eval_id, source_sha256, state_json, workspace_snapshot_dir, created_ms
                 FROM checkpoints WHERE project_id=?1 AND director_id=?2
                 ORDER BY created_ms DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![project_id, did], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    } else {
        let mut stmt = conn
            .prepare(
                "SELECT checkpoint_id, project_id, director_id, turn_epoch, candidate_id,
                        eval_id, source_sha256, state_json, workspace_snapshot_dir, created_ms
                 FROM checkpoints WHERE project_id=?1
                 ORDER BY created_ms DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![project_id], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterArtifactInput {
    #[serde(default)]
    pub artifact_id: Option<String>,
    pub project_id: String,
    #[serde(default)]
    pub director_id: Option<String>,
    #[serde(default)]
    pub candidate_id: Option<String>,
    pub kind: String,
    pub path: String,
    pub sha256: String,
    pub summary: String,
    pub producer: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub artifact_id: String,
    pub project_id: String,
    pub director_id: Option<String>,
    pub candidate_id: Option<String>,
    pub kind: String,
    pub path: String,
    pub sha256: String,
    pub summary: String,
    pub producer: String,
    pub created_ms: i64,
}

pub fn register_artifact(store: &StateStore, input: &RegisterArtifactInput) -> Result<ArtifactRecord> {
    let conn = store.connect()?;
    let now = now_ms();
    let artifact_id = input
        .artifact_id
        .clone()
        .unwrap_or_else(|| gen_id("art", &format!("{}:{}", input.project_id, input.path)));
    conn.execute(
        "INSERT INTO artifacts(
            artifact_id, project_id, director_id, candidate_id, kind, path, sha256, summary, producer, created_ms
         ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(artifact_id) DO UPDATE SET
            kind=excluded.kind,
            path=excluded.path,
            sha256=excluded.sha256,
            summary=excluded.summary,
            producer=excluded.producer",
        params![
            artifact_id,
            input.project_id,
            input.director_id,
            input.candidate_id,
            input.kind,
            input.path,
            input.sha256,
            input.summary,
            input.producer,
            now
        ],
    )
    .map_err(|e| format!("failed registering artifact: {e}"))?;

    Ok(ArtifactRecord {
        artifact_id,
        project_id: input.project_id.clone(),
        director_id: input.director_id.clone(),
        candidate_id: input.candidate_id.clone(),
        kind: input.kind.clone(),
        path: input.path.clone(),
        sha256: input.sha256.clone(),
        summary: input.summary.clone(),
        producer: input.producer.clone(),
        created_ms: now,
    })
}

pub fn list_artifacts(
    store: &StateStore,
    project_id: &str,
    kind: Option<&str>,
) -> Result<Vec<ArtifactRecord>> {
    let conn = store.connect()?;
    let map_row = |r: &rusqlite::Row| -> rusqlite::Result<ArtifactRecord> {
        Ok(ArtifactRecord {
            artifact_id: r.get(0)?,
            project_id: r.get(1)?,
            director_id: r.get(2)?,
            candidate_id: r.get(3)?,
            kind: r.get(4)?,
            path: r.get(5)?,
            sha256: r.get(6)?,
            summary: r.get(7)?,
            producer: r.get(8)?,
            created_ms: r.get(9)?,
        })
    };
    if let Some(k) = kind {
        let mut stmt = conn
            .prepare(
                "SELECT artifact_id, project_id, director_id, candidate_id, kind, path, sha256, summary, producer, created_ms
                 FROM artifacts WHERE project_id=?1 AND kind=?2 ORDER BY created_ms ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![project_id, k], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    } else {
        let mut stmt = conn
            .prepare(
                "SELECT artifact_id, project_id, director_id, candidate_id, kind, path, sha256, summary, producer, created_ms
                 FROM artifacts WHERE project_id=?1 ORDER BY created_ms ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![project_id], map_row)
            .map_err(|e| e.to_string())?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordLineageInput {
    pub candidate_id: String,
    pub project_id: String,
    #[serde(default)]
    pub director_id: Option<String>,
    #[serde(default)]
    pub parent_candidate_id: Option<String>,
    pub mutation_kind: String,
    pub hypothesis_summary: String,
    pub diff_sha256: String,
    #[serde(default)]
    pub eval_id: Option<String>,
    #[serde(default)]
    pub cv_score: Option<f64>,
    #[serde(default)]
    pub delta_cv_score: Option<f64>,
    #[serde(default = "default_pending")]
    pub verdict: String,
}

fn default_pending() -> String {
    "pending".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageRecord {
    pub candidate_id: String,
    pub project_id: String,
    pub director_id: Option<String>,
    pub parent_candidate_id: Option<String>,
    pub mutation_kind: String,
    pub hypothesis_summary: String,
    pub diff_sha256: String,
    pub eval_id: Option<String>,
    pub cv_score: Option<f64>,
    pub delta_cv_score: Option<f64>,
    pub verdict: String,
    pub created_ms: i64,
}

pub fn record_lineage(store: &StateStore, input: &RecordLineageInput) -> Result<LineageRecord> {
    let conn = store.connect()?;
    let now = now_ms();
    conn.execute(
        "INSERT INTO experiment_lineage(
            candidate_id, project_id, director_id, parent_candidate_id, mutation_kind,
            hypothesis_summary, diff_sha256, eval_id, cv_score, delta_cv_score, verdict, created_ms
         ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
         ON CONFLICT(candidate_id) DO UPDATE SET
            director_id=COALESCE(excluded.director_id, experiment_lineage.director_id),
            parent_candidate_id=COALESCE(excluded.parent_candidate_id, experiment_lineage.parent_candidate_id),
            mutation_kind=excluded.mutation_kind,
            hypothesis_summary=excluded.hypothesis_summary,
            diff_sha256=excluded.diff_sha256,
            eval_id=COALESCE(excluded.eval_id, experiment_lineage.eval_id),
            cv_score=COALESCE(excluded.cv_score, experiment_lineage.cv_score),
            delta_cv_score=COALESCE(excluded.delta_cv_score, experiment_lineage.delta_cv_score),
            verdict=excluded.verdict",
        params![
            input.candidate_id,
            input.project_id,
            input.director_id,
            input.parent_candidate_id,
            input.mutation_kind,
            input.hypothesis_summary,
            input.diff_sha256,
            input.eval_id,
            input.cv_score,
            input.delta_cv_score,
            input.verdict,
            now
        ],
    )
    .map_err(|e| format!("failed recording lineage: {e}"))?;

    Ok(LineageRecord {
        candidate_id: input.candidate_id.clone(),
        project_id: input.project_id.clone(),
        director_id: input.director_id.clone(),
        parent_candidate_id: input.parent_candidate_id.clone(),
        mutation_kind: input.mutation_kind.clone(),
        hypothesis_summary: input.hypothesis_summary.clone(),
        diff_sha256: input.diff_sha256.clone(),
        eval_id: input.eval_id.clone(),
        cv_score: input.cv_score,
        delta_cv_score: input.delta_cv_score,
        verdict: input.verdict.clone(),
        created_ms: now,
    })
}

pub fn list_lineage(store: &StateStore, project_id: &str) -> Result<Vec<LineageRecord>> {
    let conn = store.connect()?;
    let mut stmt = conn
        .prepare(
            "SELECT candidate_id, project_id, director_id, parent_candidate_id, mutation_kind,
                    hypothesis_summary, diff_sha256, eval_id, cv_score, delta_cv_score, verdict, created_ms
             FROM experiment_lineage WHERE project_id=?1 ORDER BY created_ms ASC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![project_id], |r| {
            Ok(LineageRecord {
                candidate_id: r.get(0)?,
                project_id: r.get(1)?,
                director_id: r.get(2)?,
                parent_candidate_id: r.get(3)?,
                mutation_kind: r.get(4)?,
                hypothesis_summary: r.get(5)?,
                diff_sha256: r.get(6)?,
                eval_id: r.get(7)?,
                cv_score: r.get(8)?,
                delta_cv_score: r.get(9)?,
                verdict: r.get(10)?,
                created_ms: r.get(11)?,
            })
        })
        .map_err(|e| e.to_string())?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApexEntryInput {
    pub candidate_id: String,
    pub family: String,
    pub modality: String,
    pub eval_id: String,
    pub cv_score: f64,
    #[serde(default)]
    pub fold_std: f64,
    pub stability_score: f64,
    #[serde(default = "default_one")]
    pub orthogonality_score: f64,
    #[serde(default)]
    pub is_global_top: bool,
    #[serde(default)]
    pub is_family_champion: bool,
    pub oof_path: String,
    pub source_path: String,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApexEntryRecord {
    pub candidate_id: String,
    pub project_id: String,
    pub family: String,
    pub modality: String,
    pub eval_id: String,
    pub cv_score: f64,
    pub fold_std: f64,
    pub stability_score: f64,
    pub orthogonality_score: f64,
    pub is_global_top: bool,
    pub is_family_champion: bool,
    pub oof_path: String,
    pub source_path: String,
    pub updated_ms: i64,
}

pub fn replace_apex_entries(
    store: &StateStore,
    project_id: &str,
    entries: &[ApexEntryInput],
) -> Result<Vec<ApexEntryRecord>> {
    let mut conn = store.connect()?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| format!("failed starting replace_apex_entries tx: {e}"))?;
    let now = now_ms();

    tx.execute("DELETE FROM apex_entries WHERE project_id=?1", params![project_id])
        .map_err(|e| e.to_string())?;

    let mut out = Vec::with_capacity(entries.len());
    for e in entries {
        tx.execute(
            "INSERT INTO apex_entries(
                candidate_id, project_id, family, modality, eval_id, cv_score, fold_std,
                stability_score, orthogonality_score, is_global_top, is_family_champion,
                oof_path, source_path, updated_ms
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                e.candidate_id,
                project_id,
                e.family,
                e.modality,
                e.eval_id,
                e.cv_score,
                e.fold_std,
                e.stability_score,
                e.orthogonality_score,
                if e.is_global_top { 1 } else { 0 },
                if e.is_family_champion { 1 } else { 0 },
                e.oof_path,
                e.source_path,
                now
            ],
        )
        .map_err(|err| format!("failed inserting apex entry: {err}"))?;
        out.push(ApexEntryRecord {
            candidate_id: e.candidate_id.clone(),
            project_id: project_id.to_string(),
            family: e.family.clone(),
            modality: e.modality.clone(),
            eval_id: e.eval_id.clone(),
            cv_score: e.cv_score,
            fold_std: e.fold_std,
            stability_score: e.stability_score,
            orthogonality_score: e.orthogonality_score,
            is_global_top: e.is_global_top,
            is_family_champion: e.is_family_champion,
            oof_path: e.oof_path.clone(),
            source_path: e.source_path.clone(),
            updated_ms: now,
        });
    }
    tx.commit().map_err(|e| format!("failed committing replace_apex_entries: {e}"))?;
    Ok(out)
}

pub fn list_apex_entries(store: &StateStore, project_id: &str) -> Result<Vec<ApexEntryRecord>> {
    let conn = store.connect()?;
    let mut stmt = conn
        .prepare(
            "SELECT candidate_id, project_id, family, modality, eval_id, cv_score, fold_std,
                    stability_score, orthogonality_score, is_global_top, is_family_champion,
                    oof_path, source_path, updated_ms
             FROM apex_entries WHERE project_id=?1 ORDER BY updated_ms DESC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![project_id], |r| {
            Ok(ApexEntryRecord {
                candidate_id: r.get(0)?,
                project_id: r.get(1)?,
                family: r.get(2)?,
                modality: r.get(3)?,
                eval_id: r.get(4)?,
                cv_score: r.get(5)?,
                fold_std: r.get(6)?,
                stability_score: r.get(7)?,
                orthogonality_score: r.get(8)?,
                is_global_top: r.get::<_, i64>(9)? != 0,
                is_family_champion: r.get::<_, i64>(10)? != 0,
                oof_path: r.get(11)?,
                source_path: r.get(12)?,
                updated_ms: r.get(13)?,
            })
        })
        .map_err(|e| e.to_string())?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KaggleJobRow {
    pub job_id: String,
    pub project_id: String,
    pub account_username: String,
    pub kernel_slug: String,
    pub state: String,
    pub accelerator: String,
    pub lease_token: String,
    pub output_dir: Option<String>,
    pub updated_ms: i64,
}

pub fn list_kaggle_jobs(store: &StateStore, project_id: &str) -> Result<Vec<KaggleJobRow>> {
    let conn = store.connect()?;
    let mut stmt = conn
        .prepare(
            "SELECT job_id, project_id, account_username, kernel_slug, state, accelerator,
                    lease_token, output_dir, updated_ms
             FROM kaggle_jobs WHERE project_id=?1 ORDER BY updated_ms DESC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![project_id], |r| {
            Ok(KaggleJobRow {
                job_id: r.get(0)?,
                project_id: r.get(1)?,
                account_username: r.get(2)?,
                kernel_slug: r.get(3)?,
                state: r.get(4)?,
                accelerator: r.get(5)?,
                lease_token: r.get(6)?,
                output_dir: r.get(7)?,
                updated_ms: r.get(8)?,
            })
        })
        .map_err(|e| e.to_string())?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoverySnapshot {
    pub reaped_leases: usize,
    pub directors: Vec<DirectorRecord>,
    pub running_kaggle_jobs: Vec<KaggleJobRow>,
    pub checkpoints: Vec<CheckpointRecord>,
}

pub fn recover_project_state(store: &StateStore, project_id: &str) -> Result<RecoverySnapshot> {
    let reaped_leases = reap_stale_leases(store)?;
    let directors = list_directors(store, project_id)?;
    let running_kaggle_jobs = list_kaggle_jobs(store, project_id)?
        .into_iter()
        .filter(|j| matches!(j.state.as_str(), "queued" | "running" | "submitting"))
        .collect();
    let checkpoints = list_checkpoints(store, project_id, None)?;
    Ok(RecoverySnapshot {
        reaped_leases,
        directors,
        running_kaggle_jobs,
        checkpoints,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource_guard::acquire_worker_lease;
    use tempfile::TempDir;

    #[test]
    fn control_plane_epoch_fenced_directives_and_recovery() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(dir.path()).unwrap();

        upsert_director(
            &store,
            &UpsertDirectorInput {
                director_id: "dir_1".into(),
                project_id: "proj_cp".into(),
                track_name: "gbdt_track".into(),
                paradigm_focus: "gradient_boosted_trees".into(),
                workspace_dir: "/tmp/t1".into(),
                status: "running".into(),
                turn_epoch: 1,
                budget_json: json!({"max_turns": 10}),
                last_report_json: None,
            },
        )
        .unwrap();

        enqueue_directive(
            &store,
            &EnqueueDirectiveInput {
                directive_id: Some("d_epoch1".into()),
                director_id: "dir_1".into(),
                project_id: "proj_cp".into(),
                min_epoch: 1,
                directive_text: "Focus on interaction features".into(),
            },
        )
        .unwrap();
        enqueue_directive(
            &store,
            &EnqueueDirectiveInput {
                directive_id: Some("d_epoch3".into()),
                director_id: "dir_1".into(),
                project_id: "proj_cp".into(),
                min_epoch: 3,
                directive_text: "Try neural residual head".into(),
            },
        )
        .unwrap();

        // At epoch 2, only min_epoch <= 2 should be consumed
        let consumed_e2 = consume_directives(&store, "dir_1", 2).unwrap();
        assert_eq!(consumed_e2.len(), 1);
        assert_eq!(consumed_e2[0].directive_id, "d_epoch1");

        // Second consume at epoch 2 returns empty (idempotent)
        assert!(consume_directives(&store, "dir_1", 2).unwrap().is_empty());

        // At epoch 3, second directive is consumed
        let consumed_e3 = consume_directives(&store, "dir_1", 3).unwrap();
        assert_eq!(consumed_e3.len(), 1);
        assert_eq!(consumed_e3[0].directive_id, "d_epoch3");

        // Dead PID lease is reaped during recover_project_state
        let _dead_lease = acquire_worker_lease(&store, "proj_cp", "engineer", 128, 1, "cpu", Some(999_999), 60_000).unwrap();
        let snap = recover_project_state(&store, "proj_cp").unwrap();
        assert_eq!(snap.reaped_leases, 1);
        assert_eq!(snap.directors.len(), 1);
    }

    #[test]
    fn control_plane_artifacts_lineage_and_apex_crud() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(dir.path()).unwrap();

        register_candidate(
            &store,
            &RegisterCandidateInput {
                candidate_id: "cand_a".into(),
                project_id: "proj_1".into(),
                branch_id: "track_a".into(),
                family: "custom_gbdt".into(),
                modality: "tabular".into(),
                source_sha256: "abc".into(),
                spec_json: json!({"lr": 0.05}),
                oof_path: Some("/tmp/oof.csv".into()),
                oof_sha256: Some("def".into()),
                status: "verified".into(),
            },
        )
        .unwrap();

        register_artifact(
            &store,
            &RegisterArtifactInput {
                artifact_id: None,
                project_id: "proj_1".into(),
                director_id: Some("dir_a".into()),
                candidate_id: Some("cand_a".into()),
                kind: "custom_residual_plot".into(),
                path: "artifacts/resid.png".into(),
                sha256: "1234".into(),
                summary: "Residual plot".into(),
                producer: "engineer".into(),
            },
        )
        .unwrap();
        assert_eq!(list_artifacts(&store, "proj_1", Some("custom_residual_plot")).unwrap().len(), 1);

        record_lineage(
            &store,
            &RecordLineageInput {
                candidate_id: "cand_a".into(),
                project_id: "proj_1".into(),
                director_id: Some("dir_a".into()),
                parent_candidate_id: None,
                mutation_kind: "baseline".into(),
                hypothesis_summary: "Initial baseline".into(),
                diff_sha256: "diff1".into(),
                eval_id: Some("eval_1".into()),
                cv_score: Some(0.91),
                delta_cv_score: None,
                verdict: "accept".into(),
            },
        )
        .unwrap();
        assert_eq!(list_lineage(&store, "proj_1").unwrap().len(), 1);

        replace_apex_entries(
            &store,
            "proj_1",
            &[ApexEntryInput {
                candidate_id: "cand_a".into(),
                family: "custom_gbdt".into(),
                modality: "tabular".into(),
                eval_id: "eval_1".into(),
                cv_score: 0.91,
                fold_std: 0.02,
                stability_score: 0.905,
                orthogonality_score: 1.0,
                is_global_top: true,
                is_family_champion: true,
                oof_path: "/tmp/oof.csv".into(),
                source_path: "/tmp/cand_a.py".into(),
            }],
        )
        .unwrap();
        let apex = list_apex_entries(&store, "proj_1").unwrap();
        assert_eq!(apex.len(), 1);
        assert!(apex[0].is_global_top);
        assert!(apex[0].is_family_champion);
    }
}
