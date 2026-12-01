use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::Read,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use crate::{
    db::{atomic_write_bytes, ensure_safe_dir, now_ms, sha256_hex, StateStore},
    Result,
};

static SEQ_COUNTER: AtomicU64 = AtomicU64::new(1);
const MAX_STAGE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_DATASET_UPLOAD_BYTES: u64 = 512 * 1024 * 1024;
const MAX_OUTPUT_BYTES: u64 = 100 * 1024 * 1024;
const MAX_OUTPUT_FILES: usize = 1000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KaggleAccount {
    pub username: String,
    pub credential_ref: String,
    pub is_anchor: bool,
    pub gpu_hours_remaining: f64,
    pub tpu_hours_remaining: f64,
    pub last_dispatched_at_ms: i64,
}

#[derive(Debug, Clone)]
pub struct ResolvedCredentials {
    pub username: String,
    pub key: String,
    pub token: String,
}

impl KaggleAccount {
    pub fn new(username: &str, credential_ref: &str, is_anchor: bool) -> Result<Self> {
        let u = username.trim();
        if u.is_empty()
            || u.len() > 64
            || !u
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err("invalid Kaggle username".into());
        }
        if !credential_ref.starts_with("env:") && !credential_ref.starts_with("file:") {
            return Err(
                "credential_ref must start with 'env:' or 'file:' to avoid plaintext secrets in state"
                    .into(),
            );
        }
        Ok(Self {
            username: u.to_string(),
            credential_ref: credential_ref.to_string(),
            is_anchor,
            gpu_hours_remaining: 30.0,
            tpu_hours_remaining: 20.0,
            last_dispatched_at_ms: 0,
        })
    }

    pub fn resolve_credentials(&self) -> Result<ResolvedCredentials> {
        if let Some(var) = self.credential_ref.strip_prefix("env:") {
            let val = std::env::var(var)
                .map_err(|_| format!("environment variable '{var}' is not set"))?;
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(format!("environment variable '{var}' is empty"));
            }
            return Ok(ResolvedCredentials {
                username: self.username.clone(),
                key: trimmed.to_string(),
                token: trimmed.to_string(),
            });
        }
        if let Some(path_str) = self.credential_ref.strip_prefix("file:") {
            let path = Path::new(path_str);
            let meta = fs::symlink_metadata(path)
                .map_err(|e| format!("cannot stat credential file {}: {e}", path.display()))?;
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(format!(
                    "credential file must be a regular non-symlink file: {}",
                    path.display()
                ));
            }
            let content = fs::read_to_string(path)
                .map_err(|e| format!("cannot read credential file {}: {e}", path.display()))?;
            let trimmed = content.trim();
            if trimmed.is_empty() {
                return Err("credential file is empty".into());
            }
            if trimmed.starts_with('{') {
                let v: Value = serde_json::from_str(trimmed)
                    .map_err(|e| format!("invalid kaggle.json: {e}"))?;
                let user = v
                    .get("username")
                    .and_then(|s| s.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&self.username)
                    .to_string();
                let key = v
                    .get("key")
                    .and_then(|s| s.as_str())
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                let token = v
                    .get("token")
                    .and_then(|s| s.as_str())
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                let eff_key = if !key.is_empty() {
                    key
                } else {
                    token.clone()
                };
                let eff_tok = if !token.is_empty() {
                    token
                } else {
                    eff_key.clone()
                };
                if eff_key.is_empty() && eff_tok.is_empty() {
                    return Err("kaggle.json missing both 'key' and 'token'".into());
                }
                return Ok(ResolvedCredentials {
                    username: user,
                    key: eff_key,
                    token: eff_tok,
                });
            }
            if let Some((u, tok)) = trimmed.split_once(':') {
                if !u.trim().is_empty() && !tok.trim().is_empty() {
                    return Ok(ResolvedCredentials {
                        username: u.trim().to_string(),
                        key: tok.trim().to_string(),
                        token: tok.trim().to_string(),
                    });
                }
            }
            if trimmed.chars().any(char::is_whitespace) {
                return Err("token file must contain a single whitespace-free token".into());
            }
            return Ok(ResolvedCredentials {
                username: self.username.clone(),
                key: trimmed.to_string(),
                token: trimmed.to_string(),
            });
        }
        Err("unsupported credential_ref prefix".into())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KaggleJobRecord {
    pub job_id: String,
    pub project_id: String,
    pub account_username: String,
    pub kernel_slug: String,
    pub state: String,
    pub accelerator: String,
    pub lease_token: String,
    pub manifest_sha256: Option<String>,
    pub output_dir: Option<PathBuf>,
    pub error: Option<String>,
    pub created_ms: i64,
    pub updated_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetSyncReceipt {
    pub dataset_sha256: String,
    pub dataset_slug: String,
    pub account_username: String,
    pub cached: bool,
    pub file_count: usize,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelSubmitRequest {
    pub project_id: String,
    pub job_id: Option<String>,
    pub script_path: PathBuf,
    #[serde(default)]
    pub extra_files: Vec<PathBuf>,
    #[serde(default = "default_accelerator")]
    pub accelerator: String, // "gpu", "tpu", "cpu"
    #[serde(default)]
    pub dataset_sources: Vec<String>,
    #[serde(default)]
    pub competition_sources: Vec<String>,
    #[serde(default = "default_true")]
    pub enable_internet: bool,
    #[serde(default)]
    pub allow_secondary: bool,
    #[serde(default)]
    pub title: Option<String>,
}

fn default_accelerator() -> String {
    "gpu".into()
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelStatusResult {
    pub state: String, // queued, running, complete, failed, cancel_requested, cancelled, retry_wait
    pub effective_slug: String,
    pub raw_output: String,
}

pub fn scrub_staged_content(content: &str) -> Result<()> {
    let forbidden_exact = [
        "sk-",
        "KGAT_",
        "DEPLOY_API_KEY",
        "DEPLOY_ACCESS_KEY_ID",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "KAGGLE_KEY",
        "KAGGLE_API_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AIza",
    ];
    for pat in forbidden_exact {
        if content.contains(pat) {
            return Err(format!(
                "security violation: forbidden secret/credential pattern '{pat}' detected in staged payload"
            ));
        }
    }
    Ok(())
}

pub fn scrub_staged_directory(dir: &Path) -> Result<()> {
    let mut stack = vec![dir.to_path_buf()];
    let mut entries = 0usize;
    let mut total_bytes = 0u64;
    while let Some(cur) = stack.pop() {
        entries += 1;
        if entries > 1024 {
            return Err("staging scan entry limit exceeded".into());
        }
        let meta = fs::symlink_metadata(&cur).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            return Err(format!("staging scan refuses symlink: {}", cur.display()));
        }
        if meta.is_dir() {
            for entry in fs::read_dir(&cur).map_err(|e| e.to_string())? {
                stack.push(entry.map_err(|e| e.to_string())?.path());
            }
        } else if meta.is_file() {
            let fname = cur
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            if fname.contains("holdout_labels") || fname.contains("seal_manifest") {
                return Err(format!(
                    "security violation: lockbox file '{}' cannot be staged for Kaggle",
                    cur.display()
                ));
            }
            if meta.len() > MAX_STAGE_BYTES {
                return Err(format!("staged file {} exceeds 16 MiB limit", cur.display()));
            }
            total_bytes = total_bytes
                .checked_add(meta.len())
                .ok_or("staging byte overflow")?;
            if total_bytes > MAX_STAGE_BYTES {
                return Err("total staged payload exceeds 16 MiB limit".into());
            }
            let mut file = fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&cur)
                .map_err(|e| e.to_string())?;
            let mut buf = Vec::new();
            file.read_to_end(&mut buf).map_err(|e| e.to_string())?;
            if let Ok(text) = std::str::from_utf8(&buf) {
                scrub_staged_content(text)?;
            }
        } else {
            return Err("staging scan refuses special file".into());
        }
    }
    Ok(())
}

pub fn discover_accounts(
    store: &StateStore,
    config_dir: Option<&Path>,
    enable_secondary: bool,
) -> Result<Vec<KaggleAccount>> {
    let cfg_dir = config_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".config"));

    let mut anchor_account: Option<KaggleAccount> = None;

    let kaggle_json = cfg_dir.join("kaggle.json");
    if kaggle_json.is_file() {
        let meta = fs::symlink_metadata(&kaggle_json).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            return Err("refusing symlink .config/kaggle.json".into());
        }
        let abs = fs::canonicalize(&kaggle_json).map_err(|e| e.to_string())?;
        let text = fs::read_to_string(&abs).map_err(|e| e.to_string())?;
        let v: Value =
            serde_json::from_str(&text).map_err(|e| format!("invalid .config/kaggle.json: {e}"))?;
        let user = v
            .get("username")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(".config/kaggle.json missing 'username'")?;
        anchor_account = Some(KaggleAccount::new(
            user,
            &format!("file:{}", abs.display()),
            true,
        )?);
    } else {
        let primary_tok = cfg_dir.join("kaggle-primary.token");
        if primary_tok.is_file() {
            let meta = fs::symlink_metadata(&primary_tok).map_err(|e| e.to_string())?;
            if meta.file_type().is_symlink() {
                return Err("refusing symlink .config/kaggle-primary.token".into());
            }
            let abs = fs::canonicalize(&primary_tok).map_err(|e| e.to_string())?;
            let raw = fs::read_to_string(&abs).map_err(|e| e.to_string())?;
            let user = parse_token_username(&raw)
                .or_else(|| std::env::var("KAGGLE_USERNAME").ok().filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| "anchor".into());
            anchor_account = Some(KaggleAccount::new(
                &user,
                &format!("file:{}", abs.display()),
                true,
            )?);
        } else if let (Ok(u), Ok(_)) = (
            std::env::var("KAGGLE_USERNAME"),
            std::env::var("KAGGLE_API_TOKEN").or_else(|_| std::env::var("KAGGLE_KEY")),
        ) {
            let cred_ref = if std::env::var("KAGGLE_API_TOKEN").is_ok() {
                "env:KAGGLE_API_TOKEN"
            } else {
                "env:KAGGLE_KEY"
            };
            anchor_account = Some(KaggleAccount::new(u.trim(), cred_ref, true)?);
        }
    }

    if let Some(ref anchor) = anchor_account {
        register_account(store, anchor)?;
    }

    if enable_secondary {
        let sec_tok = cfg_dir.join("kaggle-secondary.token");
        if sec_tok.is_file() {
            let meta = fs::symlink_metadata(&sec_tok).map_err(|e| e.to_string())?;
            if meta.file_type().is_symlink() {
                return Err("refusing symlink .config/kaggle-secondary.token".into());
            }
            let abs = fs::canonicalize(&sec_tok).map_err(|e| e.to_string())?;
            let raw = fs::read_to_string(&abs).map_err(|e| e.to_string())?;
            if !raw.trim().is_empty() {
                let sec_user = parse_token_username(&raw)
                    .or_else(|| {
                        std::env::var("KAGGLE_SECONDARY_USERNAME")
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                    })
                    .unwrap_or_else(|| {
                        let base = anchor_account
                            .as_ref()
                            .map(|a| a.username.as_str())
                            .unwrap_or("kaggle");
                        format!("{base}_secondary")
                    });
                let sec = KaggleAccount::new(&sec_user, &format!("file:{}", abs.display()), false)?;
                register_account(store, &sec)?;
            }
        }
    }

    list_accounts(store)
}

fn parse_token_username(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            return v
                .get("username")
                .and_then(|s| s.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
    }
    if let Some((u, tok)) = t.split_once(':') {
        if !u.trim().is_empty() && !tok.trim().is_empty() {
            return Some(u.trim().to_string());
        }
    }
    None
}

pub fn register_account(store: &StateStore, account: &KaggleAccount) -> Result<()> {
    let conn = store.connect()?;
    if account.is_anchor {
        let existing: Option<String> = conn
            .query_row(
                "SELECT username FROM kaggle_accounts WHERE is_anchor=1 AND username != ?1",
                params![account.username],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if let Some(other) = existing {
            return Err(format!(
                "anti-ban violation: anchor account '{other}' already registered; only one anchor allowed"
            ));
        }
    }
    conn.execute(
        "INSERT INTO kaggle_accounts(username, credential_ref, is_anchor, gpu_hours_remaining, tpu_hours_remaining, last_dispatched_at_ms)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(username) DO UPDATE SET
           credential_ref=excluded.credential_ref,
           is_anchor=excluded.is_anchor,
           gpu_hours_remaining=excluded.gpu_hours_remaining,
           tpu_hours_remaining=excluded.tpu_hours_remaining,
           last_dispatched_at_ms=excluded.last_dispatched_at_ms",
        params![
            account.username,
            account.credential_ref,
            if account.is_anchor { 1 } else { 0 },
            account.gpu_hours_remaining,
            account.tpu_hours_remaining,
            account.last_dispatched_at_ms,
        ],
    )
    .map_err(|e| format!("failed registering Kaggle account: {e}"))?;
    Ok(())
}

pub fn list_accounts(store: &StateStore) -> Result<Vec<KaggleAccount>> {
    let conn = store.connect()?;
    let mut stmt = conn
        .prepare(
            "SELECT username, credential_ref, is_anchor, gpu_hours_remaining, tpu_hours_remaining, last_dispatched_at_ms
             FROM kaggle_accounts ORDER BY is_anchor DESC, username ASC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| {
            Ok(KaggleAccount {
                username: r.get(0)?,
                credential_ref: r.get(1)?,
                is_anchor: r.get::<_, i64>(2)? == 1,
                gpu_hours_remaining: r.get(3)?,
                tpu_hours_remaining: r.get(4)?,
                last_dispatched_at_ms: r.get(5)?,
            })
        })
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

pub fn get_account(store: &StateStore, username: &str) -> Result<Option<KaggleAccount>> {
    let conn = store.connect()?;
    conn.query_row(
        "SELECT username, credential_ref, is_anchor, gpu_hours_remaining, tpu_hours_remaining, last_dispatched_at_ms
         FROM kaggle_accounts WHERE username=?1",
        params![username],
        |r| {
            Ok(KaggleAccount {
                username: r.get(0)?,
                credential_ref: r.get(1)?,
                is_anchor: r.get::<_, i64>(2)? == 1,
                gpu_hours_remaining: r.get(3)?,
                tpu_hours_remaining: r.get(4)?,
                last_dispatched_at_ms: r.get(5)?,
            })
        },
    )
    .optional()
    .map_err(|e| e.to_string())
}

pub fn lease_account(
    store: &StateStore,
    accelerator: &str,
    duration_hours: f64,
    allow_secondary: bool,
    is_competition: bool,
) -> Result<KaggleAccount> {
    let accounts = list_accounts(store)?;
    if accounts.is_empty() {
        return Err("no Kaggle accounts registered in pool; run kaggle-discover first".into());
    }
    let is_tpu = accelerator.eq_ignore_ascii_case("tpu");
    let mut eligible: Vec<KaggleAccount> = accounts
        .into_iter()
        .filter(|a| {
            if is_competition && !a.is_anchor {
                return false;
            }
            if !allow_secondary && !a.is_anchor {
                return false;
            }
            let quota = if is_tpu {
                a.tpu_hours_remaining
            } else {
                a.gpu_hours_remaining
            };
            quota >= duration_hours
        })
        .collect();
    if eligible.is_empty() {
        return Err("no eligible Kaggle account has sufficient quota".into());
    }
    eligible.sort_by(|a, b| {
        let qa = if is_tpu {
            a.tpu_hours_remaining
        } else {
            a.gpu_hours_remaining
        };
        let qb = if is_tpu {
            b.tpu_hours_remaining
        } else {
            b.gpu_hours_remaining
        };
        qb.total_cmp(&qa)
    });
    let mut chosen = eligible.remove(0);
    chosen.last_dispatched_at_ms = now_ms();
    if is_tpu {
        chosen.tpu_hours_remaining = (chosen.tpu_hours_remaining - duration_hours).max(0.0);
    } else {
        chosen.gpu_hours_remaining = (chosen.gpu_hours_remaining - duration_hours).max(0.0);
    }
    register_account(store, &chosen)?;
    Ok(chosen)
}

pub trait KaggleTransport: Send + Sync {
    fn create_private_dataset(
        &self,
        account: &KaggleAccount,
        staged_dir: &Path,
        slug: &str,
    ) -> Result<()>;
    fn push_kernel(
        &self,
        account: &KaggleAccount,
        staged_dir: &Path,
        slug: &str,
    ) -> Result<String>;
    fn get_kernel_status(&self, account: &KaggleAccount, slug: &str) -> Result<KernelStatusResult>;
    fn download_kernel_output(
        &self,
        account: &KaggleAccount,
        slug: &str,
        dest_dir: &Path,
    ) -> Result<()>;
    fn submit_competition(
        &self,
        account: &KaggleAccount,
        competition: &str,
        file: &Path,
        message: &str,
    ) -> Result<String>;
}

pub fn parse_kaggle_status_output(username: &str, slug: &str, raw_output: &str) -> String {
    // 1. Multi-line Nov 6 CLI output: `<user>/<slug> has status "KernelWorkerStatus.RUNNING"`
    let prefix = format!("{username}/{slug}");
    for line in raw_output.lines() {
        if let Some(pos) = line.find(&prefix) {
            let rest = &line[pos + prefix.len()..];
            if let Some(idx) = rest.find("KernelWorkerStatus.") {
                let tail = &rest[idx + "KernelWorkerStatus.".len()..];
                let token: String = tail
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !token.is_empty() {
                    return map_worker_state(&token);
                }
            }
        }
    }
    // 2. Fallback: look for any KernelWorkerStatus.<STATE> line
    for line in raw_output.lines() {
        if let Some(idx) = line.find("KernelWorkerStatus.") {
            let tail = &line[idx + "KernelWorkerStatus.".len()..];
            let token: String = tail
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !token.is_empty() {
                return map_worker_state(&token);
            }
        }
    }
    // 3. Legacy CLI output: `Kernel "<user>/<slug>" is <state>`
    let legacy_marker = format!("Kernel \"{username}/{slug}\" is ");
    if let Some(idx) = raw_output.find(&legacy_marker) {
        let tail = &raw_output[idx + legacy_marker.len()..];
        let token: String = tail
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !token.is_empty() {
            return map_worker_state(&token);
        }
    }
    "retry_wait".into()
}

fn map_worker_state(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "queued" => "queued".into(),
        "running" => "running".into(),
        "ready" | "complete" => "complete".into(),
        "error" | "failed" => "failed".into(),
        "cancelpending" | "cancel_pending" | "cancel_requested" => "cancel_requested".into(),
        "canceled" | "cancelled" | "cancel_acknowledged" => "cancelled".into(),
        _ => "retry_wait".into(),
    }
}

pub fn validate_remote_output_url(url: &str) -> Result<()> {
    let trimmed = url.trim();
    if !trimmed.starts_with("https://") {
        return Err("remote output URL must use https://".into());
    }
    let after_scheme = &trimmed["https://".len()..];
    let authority = after_scheme.split('/').next().unwrap_or("");
    if authority.contains('@') {
        return Err("remote output URL must not contain userinfo".into());
    }
    let (host, port_opt) = if let Some((h, p)) = authority.split_once(':') {
        (h.to_ascii_lowercase(), Some(p))
    } else {
        (authority.to_ascii_lowercase(), None)
    };
    if let Some(p) = port_opt {
        if p != "443" {
            return Err("remote output URL port must be 443".into());
        }
    }
    let allowed = host == "kaggleusercontent.com"
        || host.ends_with(".kaggleusercontent.com")
        || host == "storage.googleapis.com"
        || host.ends_with(".storage.googleapis.com");
    if !allowed {
        return Err(format!("remote output host '{host}' is not permitted"));
    }
    Ok(())
}

pub struct LiveKaggleCliTransport;

impl LiveKaggleCliTransport {
    fn isolated_cmd(creds: &ResolvedCredentials, program: &str) -> Command {
        let mut cmd = Command::new(program);
        cmd.env_clear();
        for key in ["PATH", "HOME", "USER", "TMPDIR", "LANG", "SYSTEMROOT"] {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        // Nov 6 Kaggle CLI quirk: supply BOTH KAGGLE_KEY and KAGGLE_API_TOKEN
        cmd.env("KAGGLE_USERNAME", &creds.username);
        cmd.env("KAGGLE_KEY", &creds.key);
        cmd.env("KAGGLE_API_TOKEN", &creds.token);
        cmd.stdin(Stdio::null());
        cmd
    }
}

impl KaggleTransport for LiveKaggleCliTransport {
    fn create_private_dataset(
        &self,
        account: &KaggleAccount,
        staged_dir: &Path,
        _slug: &str,
    ) -> Result<()> {
        let creds = account.resolve_credentials()?;
        let out = Self::isolated_cmd(&creds, "kaggle")
            .args([
                "datasets",
                "create",
                "-p",
                &staged_dir.to_string_lossy(),
                "-r",
                "zip",
                "-t",
            ])
            .output()
            .map_err(|e| format!("failed invoking kaggle datasets create: {e}"))?;
        if !out.status.success() {
            let msg = format!(
                "{} {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            // If dataset already exists remotely on Kaggle, allow reuse
            if !msg.to_lowercase().contains("already in use")
                && !msg.to_lowercase().contains("already exists")
            {
                return Err(format!("kaggle datasets create failed: {}", msg.trim()));
            }
        }
        Ok(())
    }

    fn push_kernel(
        &self,
        account: &KaggleAccount,
        staged_dir: &Path,
        slug: &str,
    ) -> Result<String> {
        let creds = account.resolve_credentials()?;
        let out = Self::isolated_cmd(&creds, "kaggle")
            .args(["kernels", "push", "-p", &staged_dir.to_string_lossy()])
            .output()
            .map_err(|e| format!("failed invoking kaggle kernels push: {e}"))?;
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if !out.status.success() {
            return Err(format!("kaggle kernels push failed: {}", combined.trim()));
        }
        Ok(format!("{}/{slug}", creds.username))
    }

    fn get_kernel_status(&self, account: &KaggleAccount, slug: &str) -> Result<KernelStatusResult> {
        let creds = account.resolve_credentials()?;
        let mut effective_slug = slug.to_string();
        let mut out = Self::isolated_cmd(&creds, "kaggle")
            .args(["kernels", "status", &format!("{}/{}", creds.username, slug)])
            .output()
            .map_err(|e| format!("failed invoking kaggle kernels status: {e}"))?;
        if !out.status.success() && !slug.starts_with("optimization-job-") {
            let alt = format!("optimization-job-{slug}");
            let alt_out = Self::isolated_cmd(&creds, "kaggle")
                .args(["kernels", "status", &format!("{}/{}", creds.username, alt)])
                .output()
                .map_err(|e| format!("failed invoking kaggle kernels status fallback: {e}"))?;
            if alt_out.status.success() {
                out = alt_out;
                effective_slug = alt;
            }
        }
        let raw_output = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
        .trim()
        .to_string();
        let state = if out.status.success() {
            parse_kaggle_status_output(&creds.username, &effective_slug, &raw_output)
        } else {
            "retry_wait".into()
        };
        Ok(KernelStatusResult {
            state,
            effective_slug,
            raw_output,
        })
    }

    fn download_kernel_output(
        &self,
        account: &KaggleAccount,
        slug: &str,
        dest_dir: &Path,
    ) -> Result<()> {
        let creds = account.resolve_credentials()?;
        let script = r#"
import os, re, sys
from urllib.parse import urlsplit
import kaggle
import requests
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

MAX_BYTES = 100_000_000
MAX_FILES = 1000
owner, slug, dest = sys.argv[1], sys.argv[2], sys.argv[3]
seen = set()
token = ""
total = 0
with kaggle.api.build_kaggle_client() as client:
    for _ in range(100):
        req = ApiListKernelSessionOutputRequest()
        req.user_name = owner
        req.kernel_slug = slug
        req.page_size = 100
        if token:
            req.page_token = token
        res = client.kernels.kernels_api_client.list_kernel_session_output(req)
        for item in res.files or []:
            name = item.file_name
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}", name) or name in seen or len(seen) >= MAX_FILES:
                raise ValueError("invalid or duplicate remote filename")
            seen.add(name)
            url = urlsplit(item.url)
            host = (url.hostname or "").lower()
            allowed = (
                host == "storage.googleapis.com"
                or host.endswith(".storage.googleapis.com")
                or host == "kaggleusercontent.com"
                or host.endswith(".kaggleusercontent.com")
            )
            if url.scheme != "https" or url.username is not None or url.password is not None or url.port not in (None, 443) or not allowed:
                raise ValueError("remote output host not permitted")
            with requests.get(item.url, stream=True, allow_redirects=False, timeout=(10, 30), headers={"Accept-Encoding": "identity"}) as resp:
                resp.raise_for_status()
                if 300 <= resp.status_code < 400:
                    raise ValueError("redirect refused")
                if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ValueError("compressed remote output refused")
                declared = resp.headers.get("Content-Length")
                if declared is not None and (not declared.isdigit() or total + int(declared) > MAX_BYTES):
                    raise ValueError("byte limit exceeded")
                fd = os.open(os.path.join(dest, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
                with os.fdopen(fd, "wb") as out:
                    for chunk in resp.iter_content(65536):
                        total += len(chunk)
                        if total > MAX_BYTES:
                            raise ValueError("byte limit exceeded")
                        out.write(chunk)
                    out.flush()
                    os.fsync(out.fileno())
        token = res.next_page_token or ""
        if not token:
            break
"#;
        let run_fetch = |target_slug: &str| -> Result<std::process::Output> {
            Self::isolated_cmd(&creds, "python3")
                .args([
                    "-c",
                    script,
                    &creds.username,
                    target_slug,
                    &dest_dir.to_string_lossy(),
                ])
                .output()
                .map_err(|e| format!("failed spawning output downloader: {e}"))
        };

        let mut out = run_fetch(slug)?;
        if !out.status.success() && !slug.starts_with("optimization-job-") {
            if let Ok(entries) = fs::read_dir(dest_dir) {
                for e in entries.flatten() {
                    let _ = fs::remove_file(e.path());
                }
            }
            let alt = format!("optimization-job-{slug}");
            out = run_fetch(&alt)?;
        }
        // Kaggle CDN output files can lag 1-3s behind KernelWorkerStatus.COMPLETE
        for attempt in 0..2 {
            let empty_or_failed = !out.status.success() || !dest_dir.join("manifest.json").is_file();
            if !empty_or_failed {
                break;
            }
            std::thread::sleep(std::time::Duration::from_secs(2 + attempt));
            if let Ok(entries) = fs::read_dir(dest_dir) {
                for e in entries.flatten() {
                    let _ = fs::remove_file(e.path());
                }
            }
            out = run_fetch(slug)?;
            if (!out.status.success() || !dest_dir.join("manifest.json").is_file())
                && !slug.starts_with("optimization-job-")
            {
                if let Ok(entries) = fs::read_dir(dest_dir) {
                    for e in entries.flatten() {
                        let _ = fs::remove_file(e.path());
                    }
                }
                out = run_fetch(&format!("optimization-job-{slug}"))?;
            }
        }
        if !out.status.success() {
            return Err("Kaggle output download transport failed".into());
        }
        Ok(())
    }

    fn submit_competition(
        &self,
        account: &KaggleAccount,
        competition: &str,
        file: &Path,
        message: &str,
    ) -> Result<String> {
        if !account.is_anchor {
            return Err("anti-ban violation: secondary account cannot submit to competitions".into());
        }
        let creds = account.resolve_credentials()?;
        let out = Self::isolated_cmd(&creds, "kaggle")
            .args([
                "competitions",
                "submit",
                "-c",
                competition,
                "-f",
                &file.to_string_lossy(),
                "-m",
                message,
            ])
            .output()
            .map_err(|e| format!("failed invoking kaggle competitions submit: {e}"))?;
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if !out.status.success() {
            return Err(format!("kaggle competitions submit failed: {}", text.trim()));
        }
        Ok(text.trim().to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MockKaggleFixture {
    #[serde(default)]
    pub status_sequence: Vec<KernelStatusResult>,
    #[serde(default)]
    pub output_files: BTreeMap<String, String>,
    #[serde(default)]
    pub tamper_manifest: bool,
    #[serde(default)]
    pub bad_download_url: Option<String>,
}

pub struct MockKaggleTransport {
    fixture: MockKaggleFixture,
    idx: AtomicU64,
}

impl MockKaggleTransport {
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| format!("cannot read Kaggle mock fixture: {e}"))?;
        let fixture: MockKaggleFixture =
            serde_json::from_slice(&bytes).map_err(|e| format!("invalid Kaggle mock JSON: {e}"))?;
        Ok(Self {
            fixture,
            idx: AtomicU64::new(0),
        })
    }

    pub fn new(fixture: MockKaggleFixture) -> Self {
        Self {
            fixture,
            idx: AtomicU64::new(0),
        }
    }
}

impl KaggleTransport for MockKaggleTransport {
    fn create_private_dataset(
        &self,
        _account: &KaggleAccount,
        staged_dir: &Path,
        _slug: &str,
    ) -> Result<()> {
        if !staged_dir.join("dataset-metadata.json").is_file() {
            return Err("missing dataset-metadata.json".into());
        }
        Ok(())
    }

    fn push_kernel(
        &self,
        account: &KaggleAccount,
        staged_dir: &Path,
        slug: &str,
    ) -> Result<String> {
        let meta_bytes = fs::read(staged_dir.join("kernel-metadata.json"))
            .map_err(|e| format!("missing kernel-metadata.json: {e}"))?;
        let meta: Value = serde_json::from_slice(&meta_bytes).map_err(|e| e.to_string())?;
        if meta.get("isPrivate").and_then(|v| v.as_bool()) != Some(true) {
            return Err("kernel must have isPrivate=true".into());
        }
        Ok(format!("{}/{slug}", account.username))
    }

    fn get_kernel_status(&self, account: &KaggleAccount, slug: &str) -> Result<KernelStatusResult> {
        if let Some(item) = self.fixture.status_sequence.get(
            self.idx.fetch_add(1, Ordering::Relaxed) as usize
                % self.fixture.status_sequence.len().max(1),
        ) {
            let parsed = parse_kaggle_status_output(
                &account.username,
                &item.effective_slug,
                &item.raw_output,
            );
            return Ok(KernelStatusResult {
                state: if item.state.is_empty() {
                    parsed
                } else {
                    item.state.clone()
                },
                effective_slug: if item.effective_slug.is_empty() {
                    slug.to_string()
                } else {
                    item.effective_slug.clone()
                },
                raw_output: item.raw_output.clone(),
            });
        }
        Ok(KernelStatusResult {
            state: "complete".into(),
            effective_slug: slug.to_string(),
            raw_output: format!(
                "{}/{} has status \"KernelWorkerStatus.COMPLETE\"",
                account.username, slug
            ),
        })
    }

    fn download_kernel_output(
        &self,
        _account: &KaggleAccount,
        _slug: &str,
        dest_dir: &Path,
    ) -> Result<()> {
        if let Some(ref url) = self.fixture.bad_download_url {
            validate_remote_output_url(url)?;
        }
        let mut manifest_files: BTreeMap<String, String> = BTreeMap::new();
        for (name, content) in &self.fixture.output_files {
            if name == "manifest.json" {
                continue;
            }
            let p = dest_dir.join(name);
            fs::write(&p, content.as_bytes()).map_err(|e| e.to_string())?;
            let hash = if self.fixture.tamper_manifest {
                "0".repeat(64)
            } else {
                sha256_hex(content.as_bytes())
            };
            manifest_files.insert(name.clone(), hash);
        }
        if let Some(raw_manifest) = self.fixture.output_files.get("manifest.json") {
            fs::write(dest_dir.join("manifest.json"), raw_manifest.as_bytes())
                .map_err(|e| e.to_string())?;
        } else {
            let manifest = json!({ "files": manifest_files });
            fs::write(
                dest_dir.join("manifest.json"),
                serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn submit_competition(
        &self,
        account: &KaggleAccount,
        competition: &str,
        file: &Path,
        message: &str,
    ) -> Result<String> {
        if !account.is_anchor {
            return Err("anti-ban violation: secondary account cannot submit".into());
        }
        Ok(format!(
            "mock submitted {} to {} ({message})",
            file.display(),
            competition
        ))
    }
}

pub fn sync_private_dataset(
    store: &StateStore,
    transport: &dyn KaggleTransport,
    source_dir: &Path,
    account_username: Option<&str>,
    allow_secondary: bool,
) -> Result<DatasetSyncReceipt> {
    let meta = fs::symlink_metadata(source_dir)
        .map_err(|e| format!("cannot stat source dir {}: {e}", source_dir.display()))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err("dataset source_dir must be a regular non-symlink directory".into());
    }

    let account = if let Some(u) = account_username {
        get_account(store, u)?
            .ok_or_else(|| format!("Kaggle account '{u}' not found"))?
    } else {
        lease_account(store, "cpu", 0.0, allow_secondary, false)?
    };

    // Walk source_dir deterministically, refusing symlinks & lockbox files
    let mut files: Vec<(PathBuf, PathBuf, u64)> = Vec::new();
    let mut stack = vec![source_dir.to_path_buf()];
    let mut total_bytes = 0u64;
    while let Some(cur) = stack.pop() {
        for entry in fs::read_dir(&cur).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let emeta = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
            if emeta.file_type().is_symlink() {
                return Err(format!("refusing symlink in dataset upload: {}", path.display()));
            }
            if emeta.is_dir() {
                let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if name.eq_ignore_ascii_case("lockbox") {
                    return Err("security violation: lockbox directory cannot be uploaded to Kaggle".into());
                }
                stack.push(path);
            } else if emeta.is_file() {
                let rel = path.strip_prefix(source_dir).map_err(|e| e.to_string())?.to_path_buf();
                let rel_str = rel.to_string_lossy().to_lowercase();
                if rel_str.contains("holdout_labels") || rel_str.contains("seal_manifest") || rel_str.contains("lockbox") {
                    return Err(format!("security violation: '{rel_str}' must never be uploaded to Kaggle"));
                }
                total_bytes = total_bytes
                    .checked_add(emeta.len())
                    .ok_or("dataset upload byte overflow")?;
                if total_bytes > MAX_DATASET_UPLOAD_BYTES {
                    return Err("dataset upload exceeds 512 MiB limit".into());
                }
                files.push((path, rel, emeta.len()));
            } else {
                return Err("refusing special file in dataset upload".into());
            }
        }
    }
    if files.is_empty() {
        return Err("dataset source_dir contains zero files".into());
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));

    let mut hasher = Sha256::new();
    for (abs, rel, _) in &files {
        let mut f = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(abs)
            .map_err(|e| e.to_string())?;
        let mut fhasher = Sha256::new();
        let mut buf = [0u8; 32_768];
        loop {
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            fhasher.update(&buf[..n]);
        }
        let fh = format!("{:x}", fhasher.finalize());
        hasher.update(rel.to_string_lossy().as_bytes());
        hasher.update(b":");
        hasher.update(fh.as_bytes());
        hasher.update(b"\n");
    }
    let dataset_sha256 = format!("{:x}", hasher.finalize());

    let conn = store.connect()?;
    if let Some(existing_slug) = conn
        .query_row(
            "SELECT dataset_slug FROM kaggle_datasets WHERE dataset_sha256=?1 AND account_username=?2",
            params![dataset_sha256, account.username],
            |r| r.get::<_, String>(0),
        )
        .optional()
        .map_err(|e| e.to_string())?
    {
        return Ok(DatasetSyncReceipt {
            dataset_sha256,
            dataset_slug: existing_slug,
            account_username: account.username,
            cached: true,
            file_count: files.len(),
            total_bytes,
        });
    }

    let short_slug = format!("mlr-dev-{}", &dataset_sha256[..12]);
    let full_slug = format!("{}/{}", account.username, short_slug);

    let stage_tmp = TempDir::new().map_err(|e| e.to_string())?;
    for (abs, rel, _) in &files {
        let dst = stage_tmp.path().join(rel);
        if let Some(parent) = dst.parent() {
            ensure_safe_dir(parent)?;
        }
        let data = fs::read(abs).map_err(|e| e.to_string())?;
        // Scrub text files inside dev dataset for accidental secrets
        if let Ok(txt) = std::str::from_utf8(&data) {
            scrub_staged_content(txt)?;
        }
        atomic_write_bytes(&dst, &data)?;
    }
    let metadata = json!({
        "title": short_slug,
        "id": full_slug,
        "licenses": [{"name": "CC0-1.0"}],
    });
    atomic_write_bytes(
        &stage_tmp.path().join("dataset-metadata.json"),
        &serde_json::to_vec_pretty(&metadata).map_err(|e| e.to_string())?,
    )?;

    transport.create_private_dataset(&account, stage_tmp.path(), &short_slug)?;

    conn.execute(
        "INSERT INTO kaggle_datasets(dataset_sha256, account_username, dataset_slug, created_ms)
         VALUES(?1, ?2, ?3, ?4)
         ON CONFLICT(dataset_sha256, account_username) DO UPDATE SET dataset_slug=excluded.dataset_slug",
        params![dataset_sha256, account.username, full_slug, now_ms()],
    )
    .map_err(|e| format!("failed caching dataset in sqlite: {e}"))?;

    Ok(DatasetSyncReceipt {
        dataset_sha256,
        dataset_slug: full_slug,
        account_username: account.username,
        cached: false,
        file_count: files.len(),
        total_bytes,
    })
}

pub fn submit_kernel(
    store: &StateStore,
    transport: &dyn KaggleTransport,
    req: &KernelSubmitRequest,
) -> Result<KaggleJobRecord> {
    if req.project_id.trim().is_empty() {
        return Err("project_id must not be empty".into());
    }
    let script_meta = fs::symlink_metadata(&req.script_path)
        .map_err(|e| format!("cannot stat script {}: {e}", req.script_path.display()))?;
    if script_meta.file_type().is_symlink() || !script_meta.is_file() {
        return Err("script_path must be a regular non-symlink file".into());
    }

    let is_competition = !req.competition_sources.is_empty();
    let account = lease_account(
        store,
        &req.accelerator,
        0.5,
        req.allow_secondary,
        is_competition,
    )?;

    if is_competition && !account.is_anchor {
        return Err("anti-ban violation: secondary account cannot access competition sources".into());
    }

    let now = now_ms();
    let seq = SEQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let job_id = req.job_id.clone().unwrap_or_else(|| {
        format!(
            "kjob-{}-{}",
            now,
            &sha256_hex(format!("{}:{now}:{seq}", req.project_id).as_bytes())[..10]
        )
    });
    let slug_hash = sha256_hex(format!("{job_id}:{now}:{seq}").as_bytes());
    let slug = format!("mlr-job-{}", &slug_hash[..24]);
    let lease_token = format!("klease-{}", &sha256_hex(format!("lease:{job_id}:{seq}").as_bytes())[..16]);

    let staging_root = store.state_dir.join("kaggle_staging").join(&job_id);
    ensure_safe_dir(&store.state_dir.join("kaggle_staging"))?;
    if staging_root.exists() {
        return Err(format!("staging directory already exists for job '{job_id}'"));
    }
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&staging_root)
        .map_err(|e| format!("failed creating staging dir: {e}"))?;

    // Copy script as main.py (or keep .ipynb if notebook)
    let is_notebook = req
        .script_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ipynb"));
    let code_file = if is_notebook { "main.ipynb" } else { "main.py" };
    let script_bytes = fs::read(&req.script_path).map_err(|e| e.to_string())?;
    atomic_write_bytes(&staging_root.join(code_file), &script_bytes)?;

    for extra in &req.extra_files {
        let emeta = fs::symlink_metadata(extra)
            .map_err(|e| format!("cannot stat extra file {}: {e}", extra.display()))?;
        if emeta.file_type().is_symlink() || !emeta.is_file() {
            return Err(format!("extra file must be regular non-symlink: {}", extra.display()));
        }
        let fname = extra
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid extra filename")?;
        if !Path::new(fname)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
        {
            return Err("invalid extra filename path".into());
        }
        let bytes = fs::read(extra).map_err(|e| e.to_string())?;
        atomic_write_bytes(&staging_root.join(fname), &bytes)?;
    }

    let accel_lower = req.accelerator.trim().to_ascii_lowercase();
    let enable_gpu = accel_lower == "gpu";
    let enable_tpu = accel_lower == "tpu";
    let title = req.title.clone().unwrap_or_else(|| slug.clone());
    let meta_json = json!({
        "id": format!("{}/{}", account.username, slug),
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": if is_notebook { "notebook" } else { "script" },
        "is_private": true,
        "isPrivate": true,
        "enable_gpu": enable_gpu,
        "enableGpu": enable_gpu,
        "enable_tpu": enable_tpu,
        "enableTpu": enable_tpu,
        "enable_internet": req.enable_internet,
        "enableInternet": req.enable_internet,
        "dataset_sources": req.dataset_sources,
        "competition_sources": req.competition_sources,
        "kernel_sources": [],
    });
    atomic_write_bytes(
        &staging_root.join("kernel-metadata.json"),
        &serde_json::to_vec_pretty(&meta_json).map_err(|e| e.to_string())?,
    )?;

    // Mandatory secret & lockbox scrub before network boundary
    scrub_staged_directory(&staging_root)?;

    // Record intent in SQLite BEFORE push
    let conn = store.connect()?;
    conn.execute(
        "INSERT INTO kaggle_jobs(
            job_id, project_id, account_username, kernel_slug, state, accelerator,
            lease_token, manifest_sha256, output_dir, error, created_ms, updated_ms
         ) VALUES(?1, ?2, ?3, ?4, 'dispatching', ?5, ?6, NULL, NULL, NULL, ?7, ?7)",
        params![
            job_id,
            req.project_id,
            account.username,
            slug,
            accel_lower,
            lease_token,
            now
        ],
    )
    .map_err(|e| format!("failed recording kaggle_job intent: {e}"))?;

    let (final_state, err_msg) = match transport.push_kernel(&account, &staging_root, &slug) {
        Ok(_) => ("queued".to_string(), None),
        Err(e) => ("retry_wait".to_string(), Some(e)),
    };
    let updated_ms = now_ms();
    conn.execute(
        "UPDATE kaggle_jobs SET state=?2, error=?3, updated_ms=?4 WHERE job_id=?1",
        params![job_id, final_state, err_msg, updated_ms],
    )
    .map_err(|e| e.to_string())?;

    if final_state == "retry_wait" {
        return Err(format!(
            "Kaggle push failed for job '{job_id}' (state=retry_wait): {}",
            err_msg.unwrap_or_default()
        ));
    }

    get_job(store, &job_id)?.ok_or_else(|| "job disappeared after insert".into())
}

pub fn get_job(store: &StateStore, job_id: &str) -> Result<Option<KaggleJobRecord>> {
    let conn = store.connect()?;
    conn.query_row(
        "SELECT job_id, project_id, account_username, kernel_slug, state, accelerator,
                lease_token, manifest_sha256, output_dir, error, created_ms, updated_ms
         FROM kaggle_jobs WHERE job_id=?1",
        params![job_id],
        |r| {
            let out_str: Option<String> = r.get(8)?;
            Ok(KaggleJobRecord {
                job_id: r.get(0)?,
                project_id: r.get(1)?,
                account_username: r.get(2)?,
                kernel_slug: r.get(3)?,
                state: r.get(4)?,
                accelerator: r.get(5)?,
                lease_token: r.get(6)?,
                manifest_sha256: r.get(7)?,
                output_dir: out_str.map(PathBuf::from),
                error: r.get(9)?,
                created_ms: r.get(10)?,
                updated_ms: r.get(11)?,
            })
        },
    )
    .optional()
    .map_err(|e| e.to_string())
}

pub fn poll_kernel_status(
    store: &StateStore,
    transport: &dyn KaggleTransport,
    job_id: &str,
) -> Result<KaggleJobRecord> {
    let job = get_job(store, job_id)?.ok_or_else(|| format!("job '{job_id}' not found"))?;
    let account = get_account(store, &job.account_username)?
        .ok_or_else(|| format!("account '{}' not found", job.account_username))?;

    let status_res = transport.get_kernel_status(&account, &job.kernel_slug)?;
    let conn = store.connect()?;
    conn.execute(
        "UPDATE kaggle_jobs SET state=?2, kernel_slug=?3, updated_ms=?4 WHERE job_id=?1",
        params![
            job_id,
            status_res.state,
            status_res.effective_slug,
            now_ms()
        ],
    )
    .map_err(|e| e.to_string())?;
    get_job(store, job_id)?.ok_or_else(|| "job disappeared".into())
}

pub fn collect_kernel_output(
    store: &StateStore,
    transport: &dyn KaggleTransport,
    job_id: &str,
    dest_dir: &Path,
    expected_lease_token: Option<&str>,
) -> Result<KaggleJobRecord> {
    let job = get_job(store, job_id)?.ok_or_else(|| format!("job '{job_id}' not found"))?;
    if job.state == "cancel_requested" || job.state == "cancelled" {
        return Err(format!("job '{job_id}' was cancelled; output collection fenced"));
    }
    if let Some(tok) = expected_lease_token {
        if tok != job.lease_token {
            return Err("lease_token mismatch; output collection fenced".into());
        }
    }
    let account = get_account(store, &job.account_username)?
        .ok_or_else(|| format!("account '{}' not found", job.account_username))?;

    if let Ok(meta) = fs::symlink_metadata(dest_dir) {
        if meta.file_type().is_symlink() {
            return Err("output dest_dir must not be a symlink".into());
        }
    }
    let parent = dest_dir.parent().ok_or("dest_dir missing parent")?;
    ensure_safe_dir(parent)?;
    let stage = TempDir::new_in(parent).map_err(|e| e.to_string())?;

    transport.download_kernel_output(&account, &job.kernel_slug, stage.path())?;

    // Strict manifest.json verification
    let manifest_path = stage.path().join("manifest.json");
    let mmeta = fs::symlink_metadata(&manifest_path)
        .map_err(|_| "manifest.json missing in downloaded Kaggle output".to_string())?;
    if mmeta.file_type().is_symlink() || !mmeta.is_file() || mmeta.len() > 1_000_000 {
        return Err("manifest.json invalid or exceeds 1 MB".into());
    }
    let manifest_bytes = fs::read(&manifest_path).map_err(|e| e.to_string())?;
    let manifest_sha = sha256_hex(&manifest_bytes);
    let manifest: Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("corrupt manifest.json: {e}"))?;
    let files_obj = manifest
        .get("files")
        .and_then(|v| v.as_object())
        .ok_or("manifest.json missing 'files' mapping")?;
    if files_obj.is_empty() || files_obj.len() > MAX_OUTPUT_FILES {
        return Err("manifest.json 'files' mapping must be non-empty and bounded".into());
    }

    let mut expected_names: HashSet<String> = HashSet::from(["manifest.json".to_string()]);
    let mut total_bytes = mmeta.len();
    for (fname, val) in files_obj {
        if fname == "manifest.json"
            || fname.is_empty()
            || fname.contains('/')
            || fname.contains('\\')
            || fname == "."
            || fname == ".."
        {
            return Err(format!("invalid filename '{fname}' in manifest.json"));
        }
        let expected_sha = val
            .as_str()
            .filter(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
            .ok_or_else(|| format!("invalid SHA-256 hex for '{fname}' in manifest.json"))?;
        let fpath = stage.path().join(fname);
        let fmeta = fs::symlink_metadata(&fpath)
            .map_err(|_| format!("checksum verification failed: '{fname}' missing from output"))?;
        if fmeta.file_type().is_symlink() || !fmeta.is_file() {
            return Err(format!("output entry '{fname}' must be a regular non-symlink file"));
        }
        total_bytes = total_bytes
            .checked_add(fmeta.len())
            .ok_or("output byte overflow")?;
        if total_bytes > MAX_OUTPUT_BYTES {
            return Err("downloaded Kaggle output exceeds 100 MB limit".into());
        }
        let actual_sha = sha256_hex(&fs::read(&fpath).map_err(|e| e.to_string())?);
        if actual_sha != expected_sha {
            return Err(format!(
                "checksum mismatch for '{fname}': expected {expected_sha}, got {actual_sha}"
            ));
        }
        expected_names.insert(fname.clone());
    }

    let actual_names: HashSet<String> = fs::read_dir(stage.path())
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    if actual_names != expected_names {
        return Err("downloaded output contains unverified or extra files not in manifest.json".into());
    }

    ensure_safe_dir(dest_dir)?;
    for name in &expected_names {
        let data = fs::read(stage.path().join(name)).map_err(|e| e.to_string())?;
        atomic_write_bytes(&dest_dir.join(name), &data)?;
    }

    let conn = store.connect()?;
    conn.execute(
        "UPDATE kaggle_jobs SET state='verified', manifest_sha256=?2, output_dir=?3, updated_ms=?4 WHERE job_id=?1",
        params![
            job_id,
            manifest_sha,
            dest_dir.to_string_lossy().to_string(),
            now_ms()
        ],
    )
    .map_err(|e| e.to_string())?;

    get_job(store, job_id)?.ok_or_else(|| "job disappeared".into())
}

pub fn cancel_kernel_job(store: &StateStore, job_id: &str) -> Result<KaggleJobRecord> {
    let job = get_job(store, job_id)?.ok_or_else(|| format!("job '{job_id}' not found"))?;
    let revoked_lease = format!("revoked-{}", job.lease_token);
    let conn = store.connect()?;
    conn.execute(
        "UPDATE kaggle_jobs SET state='cancel_requested', lease_token=?2, error='Cancelled by caller; lease revoked', updated_ms=?3 WHERE job_id=?1",
        params![job_id, revoked_lease, now_ms()],
    )
    .map_err(|e| e.to_string())?;
    get_job(store, job_id)?.ok_or_else(|| "job disappeared".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn discovers_accounts_and_enforces_single_anchor_and_secret_scrub() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();
        let cfg = dir.path().join("cfg");
        fs::create_dir_all(&cfg).unwrap();
        fs::write(
            cfg.join("kaggle.json"),
            r#"{"username":"anchor_user","key":"legacykey123","token":"KGAT_tok123"}"#,
        )
        .unwrap();
        fs::write(cfg.join("kaggle-secondary.token"), "KGAT_sec456\n").unwrap();

        let accts = discover_accounts(&store, Some(&cfg), true).unwrap();
        assert_eq!(accts.len(), 2);
        assert!(accts.iter().any(|a| a.username == "anchor_user" && a.is_anchor));
        assert!(accts.iter().any(|a| a.username == "anchor_user_secondary" && !a.is_anchor));

        // Second anchor must fail anti-ban check
        let second_anchor = KaggleAccount::new("other_anchor", "env:KAGGLE_KEY", true).unwrap();
        assert!(register_account(&store, &second_anchor).is_err());

        // Secondary cannot submit to competition
        let sec = accts.iter().find(|a| !a.is_anchor).unwrap();
        let mock = MockKaggleTransport::new(MockKaggleFixture {
            status_sequence: vec![],
            output_files: BTreeMap::new(),
            tamper_manifest: false,
            bad_download_url: None,
        });
        assert!(mock
            .submit_competition(sec, "some-comp", Path::new("sub.csv"), "msg")
            .is_err());

        // Secret scrubbing
        assert!(scrub_staged_content("api_key = 'sk-secret1234'").is_err());
        assert!(scrub_staged_content("os.environ['DEPLOY_API_KEY']").is_err());
        assert!(scrub_staged_content("os.environ['DEEPSEEK_API_KEY']").is_err());
        assert!(scrub_staged_content("print('clean training script')").is_ok());
    }

    #[test]
    fn parses_nov6_multiline_status_and_validates_output_urls() {
        let raw = "Warning: Looks like you're using an outdated kaggle version\nahkhan786/optimization-job-mlr-123 has status \"KernelWorkerStatus.RUNNING\"\n";
        assert_eq!(
            parse_kaggle_status_output("ahkhan786", "optimization-job-mlr-123", raw),
            "running"
        );
        let done = "ahkhan786/mlr-123 has status \"KernelWorkerStatus.COMPLETE\"";
        assert_eq!(parse_kaggle_status_output("ahkhan786", "mlr-123", done), "complete");

        assert!(validate_remote_output_url("https://storage.googleapis.com/kaggle-data/out.csv").is_ok());
        assert!(validate_remote_output_url("https://kkb-production.kaggleusercontent.com/foo").is_ok());
        assert!(validate_remote_output_url("http://storage.googleapis.com/insecure").is_err());
        assert!(validate_remote_output_url("https://evil.example.com/payload").is_err());
        assert!(validate_remote_output_url("https://user:pass@storage.googleapis.com/x").is_err());
    }

    #[test]
    fn caches_content_addressed_dataset_and_refuses_lockbox_upload() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();
        let acct = KaggleAccount::new("anchor_u", "env:TEST_TOK", true).unwrap();
        register_account(&store, &acct).unwrap();

        let dev_dir = dir.path().join("dev");
        fs::create_dir_all(&dev_dir).unwrap();
        fs::write(dev_dir.join("train.csv"), "a,b,y\n1,2,0\n").unwrap();

        let mock = MockKaggleTransport::new(MockKaggleFixture {
            status_sequence: vec![],
            output_files: BTreeMap::new(),
            tamper_manifest: false,
            bad_download_url: None,
        });

        let sync1 = sync_private_dataset(&store, &mock, &dev_dir, Some("anchor_u"), false).unwrap();
        assert!(!sync1.cached);
        assert!(sync1.dataset_slug.starts_with("anchor_u/mlr-dev-"));

        let sync2 = sync_private_dataset(&store, &mock, &dev_dir, Some("anchor_u"), false).unwrap();
        assert!(sync2.cached);
        assert_eq!(sync1.dataset_slug, sync2.dataset_slug);

        // Refuses holdout_labels inside upload dir
        fs::write(dev_dir.join("holdout_labels.csv"), "0,1\n").unwrap();
        assert!(sync_private_dataset(&store, &mock, &dev_dir, Some("anchor_u"), false).is_err());
    }

    #[test]
    fn async_kernel_lifecycle_verifies_manifest_and_rejects_tamper() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();
        let acct = KaggleAccount::new("anchor_u", "env:TEST_TOK", true).unwrap();
        register_account(&store, &acct).unwrap();

        let script = dir.path().join("train.py");
        fs::write(&script, "print('hello gpu')\n").unwrap();

        let mut outputs = BTreeMap::new();
        outputs.insert("oof.csv".into(), "__mlr_row_id,prediction\n0,0.9\n".into());

        let mock_ok = MockKaggleTransport::new(MockKaggleFixture {
            status_sequence: vec![
                KernelStatusResult {
                    state: "".into(),
                    effective_slug: "optimization-job-xyz".into(),
                    raw_output: "anchor_u/optimization-job-xyz has status \"KernelWorkerStatus.RUNNING\"".into(),
                },
                KernelStatusResult {
                    state: "".into(),
                    effective_slug: "optimization-job-xyz".into(),
                    raw_output: "anchor_u/optimization-job-xyz has status \"KernelWorkerStatus.COMPLETE\"".into(),
                },
            ],
            output_files: outputs.clone(),
            tamper_manifest: false,
            bad_download_url: None,
        });

        let job = submit_kernel(
            &store,
            &mock_ok,
            &KernelSubmitRequest {
                project_id: "p_k".into(),
                job_id: Some("job1".into()),
                script_path: script.clone(),
                extra_files: vec![],
                accelerator: "gpu".into(),
                dataset_sources: vec![],
                competition_sources: vec![],
                enable_internet: true,
                allow_secondary: false,
                title: None,
            },
        )
        .unwrap();
        assert_eq!(job.state, "queued");

        let s1 = poll_kernel_status(&store, &mock_ok, "job1").unwrap();
        assert_eq!(s1.state, "running");
        assert_eq!(s1.kernel_slug, "optimization-job-xyz");

        let s2 = poll_kernel_status(&store, &mock_ok, "job1").unwrap();
        assert_eq!(s2.state, "complete");

        let dest = dir.path().join("collected");
        let collected = collect_kernel_output(&store, &mock_ok, "job1", &dest, Some(&job.lease_token)).unwrap();
        assert_eq!(collected.state, "verified");
        assert!(dest.join("oof.csv").is_file());

        // Tampered manifest must fail verification
        let job2 = submit_kernel(
            &store,
            &mock_ok,
            &KernelSubmitRequest {
                project_id: "p_k".into(),
                job_id: Some("job2".into()),
                script_path: script,
                extra_files: vec![],
                accelerator: "gpu".into(),
                dataset_sources: vec![],
                competition_sources: vec![],
                enable_internet: true,
                allow_secondary: false,
                title: None,
            },
        )
        .unwrap();
        let mock_tamper = MockKaggleTransport::new(MockKaggleFixture {
            status_sequence: vec![],
            output_files: outputs,
            tamper_manifest: true,
            bad_download_url: None,
        });
        let err = collect_kernel_output(
            &store,
            &mock_tamper,
            "job2",
            &dir.path().join("bad_collected"),
            Some(&job2.lease_token),
        )
        .unwrap_err();
        assert!(err.contains("checksum mismatch"), "unexpected error: {err}");

        // Symlinked script rejected
        let sym = dir.path().join("sym.py");
        symlink(dir.path().join("train.py"), &sym).unwrap();
        assert!(submit_kernel(
            &store,
            &mock_ok,
            &KernelSubmitRequest {
                project_id: "p_k".into(),
                job_id: Some("job3".into()),
                script_path: sym,
                extra_files: vec![],
                accelerator: "gpu".into(),
                dataset_sources: vec![],
                competition_sources: vec![],
                enable_internet: true,
                allow_secondary: false,
                title: None,
            },
        )
        .is_err());
    }
}
