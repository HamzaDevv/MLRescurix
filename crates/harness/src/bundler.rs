use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    db::{now_ms, sha256_hex, StateStore},
    Result,
};

pub const BUNDLE_SCHEMA_VERSION: &str = "mlrescurix.bundle.v3";

pub const REQUIRED_BUNDLE_FILES: &[&str] = &[
    "eval_receipt.json",
    "predict.py",
    "serve.py",
    "Dockerfile",
    "requirements.lock",
    "model_card.md",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: String,
    pub bundle_id: String,
    pub project_id: String,
    pub candidate_id: String,
    #[serde(default)]
    pub created_at: Option<String>,
    pub files: BTreeMap<String, String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleVerifyReceipt {
    pub bundle_id: String,
    pub project_id: String,
    pub candidate_id: String,
    pub schema_version: String,
    pub bundle_dir: PathBuf,
    pub manifest_sha256: String,
    pub verified: bool,
    pub file_count: usize,
    pub total_bytes: u64,
    pub verified_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleRecord {
    pub bundle_id: String,
    pub project_id: String,
    pub candidate_id: String,
    pub bundle_dir: String,
    pub manifest_sha256: String,
    pub verified: bool,
    pub created_ms: i64,
}

fn validate_safe_relpath(rel: &str) -> Result<String> {
    let trimmed = rel.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.contains('\\') {
        return Err(format!("unsafe bundle relative path: '{rel}'"));
    }
    let p = Path::new(trimmed);
    let mut parts: Vec<String> = Vec::new();
    for comp in p.components() {
        match comp {
            Component::Normal(s) => {
                let st = s.to_str().ok_or_else(|| format!("non-UTF8 path component in '{rel}'"))?;
                parts.push(st.to_string());
            }
            _ => return Err(format!("unsafe path component in '{rel}'")),
        }
    }
    if parts.is_empty() {
        return Err(format!("empty bundle relative path: '{rel}'"));
    }
    let norm = parts.join("/");
    if norm == "manifest.json" {
        return Err("manifest.json must not list itself in files".into());
    }
    Ok(norm)
}

fn sha256_file_hex(path: &Path) -> Result<(String, u64)> {
    let mut file = fs::File::open(path)
        .map_err(|e| format!("failed opening bundle file {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed reading bundle file {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        hasher.update(&buf[..n]);
    }
    Ok((format!("{:x}", hasher.finalize()), total))
}

fn collect_bundle_files(
    root: &Path,
    cur: &Path,
    out: &mut BTreeMap<String, (PathBuf, u64)>,
) -> Result<()> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(cur)
        .map_err(|e| format!("failed reading bundle directory {}: {e}", cur.display()))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| format!("failed iterating bundle directory {}: {e}", cur.display()))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("failed inspecting {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlink in bundle: {}", path.display()));
        }
        if meta.is_dir() {
            collect_bundle_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("path prefix error: {e}"))?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.insert(rel_str, (path, meta.len()));
        } else {
            return Err(format!(
                "refusing non-regular filesystem entry in bundle: {}",
                path.display()
            ));
        }
    }
    Ok(())
}

pub fn verify_bundle(
    store: &StateStore,
    bundle_dir: &Path,
    expected_project: Option<&str>,
) -> Result<BundleVerifyReceipt> {
    let dir_meta = fs::symlink_metadata(bundle_dir)
        .map_err(|e| format!("bundle directory missing {}: {e}", bundle_dir.display()))?;
    if dir_meta.file_type().is_symlink() {
        return Err(format!(
            "refusing symlink bundle root: {}",
            bundle_dir.display()
        ));
    }
    if !dir_meta.is_dir() {
        return Err(format!(
            "bundle path is not a directory: {}",
            bundle_dir.display()
        ));
    }

    let canonical_dir = fs::canonicalize(bundle_dir)
        .map_err(|e| format!("failed canonicalizing bundle dir: {e}"))?;

    let manifest_path = canonical_dir.join("manifest.json");
    let m_meta = fs::symlink_metadata(&manifest_path)
        .map_err(|e| format!("bundle missing manifest.json: {e}"))?;
    if m_meta.file_type().is_symlink() || !m_meta.is_file() {
        return Err("bundle manifest.json must be a regular non-symlink file".into());
    }
    let manifest_bytes =
        fs::read(&manifest_path).map_err(|e| format!("failed reading manifest.json: {e}"))?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let manifest: BundleManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("invalid manifest.json: {e}"))?;

    if manifest.schema_version != BUNDLE_SCHEMA_VERSION {
        return Err(format!(
            "unsupported bundle schema_version '{}', expected '{}'",
            manifest.schema_version, BUNDLE_SCHEMA_VERSION
        ));
    }
    if manifest.bundle_id.trim().is_empty()
        || manifest.project_id.trim().is_empty()
        || manifest.candidate_id.trim().is_empty()
    {
        return Err("manifest.json must define non-empty bundle_id, project_id, and candidate_id".into());
    }
    if let Some(proj) = expected_project {
        if !proj.trim().is_empty() && proj.trim() != manifest.project_id {
            return Err(format!(
                "bundle project_id '{}' does not match expected '{}'",
                manifest.project_id, proj
            ));
        }
    }

    let mut actual_files: BTreeMap<String, (PathBuf, u64)> = BTreeMap::new();
    collect_bundle_files(&canonical_dir, &canonical_dir, &mut actual_files)?;

    // Check required bundle files exist on disk AND in manifest.files
    for req in REQUIRED_BUNDLE_FILES {
        if !manifest.files.contains_key(*req) {
            return Err(format!(
                "manifest.json missing required bundle file entry '{req}'"
            ));
        }
        if !actual_files.contains_key(*req) {
            return Err(format!("bundle missing required file '{req}'"));
        }
    }

    // Check every manifest entry matches disk checksum
    let mut normalized_manifest_keys: BTreeMap<String, String> = BTreeMap::new();
    for (raw_rel, expected_hash) in &manifest.files {
        let rel = validate_safe_relpath(raw_rel)?;
        let expected_lower = expected_hash.trim().to_ascii_lowercase();
        if expected_lower.len() != 64 || !expected_lower.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "invalid SHA-256 hex digest in manifest.json for '{rel}'"
            ));
        }
        let (file_path, _) = actual_files
            .get(&rel)
            .ok_or_else(|| format!("manifest.json references missing file '{rel}'"))?;
        let (actual_hash, _) = sha256_file_hex(file_path)?;
        if actual_hash != expected_lower {
            return Err(format!(
                "SHA-256 mismatch for '{rel}': expected {expected_lower}, actual {actual_hash}"
            ));
        }
        normalized_manifest_keys.insert(rel, expected_lower);
    }

    // Fail closed on any unlisted file on disk
    let mut total_bytes = m_meta.len();
    let mut verified_files: Vec<String> = Vec::new();
    for (rel, (_path, sz)) in &actual_files {
        if rel == "manifest.json" {
            continue;
        }
        if !normalized_manifest_keys.contains_key(rel) {
            return Err(format!(
                "unlisted file present in bundle (not recorded in manifest.json): '{rel}'"
            ));
        }
        total_bytes += *sz;
        verified_files.push(rel.clone());
    }

    // Validate eval_receipt.json semantic consistency
    let receipt_path = canonical_dir.join("eval_receipt.json");
    let receipt_bytes = fs::read(&receipt_path)
        .map_err(|e| format!("failed reading eval_receipt.json: {e}"))?;
    let receipt_json: Value = serde_json::from_slice(&receipt_bytes)
        .map_err(|e| format!("invalid eval_receipt.json: {e}"))?;
    let receipt_cid = receipt_json
        .get("candidate_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if receipt_cid != manifest.candidate_id {
        return Err(format!(
            "eval_receipt.json candidate_id '{}' != manifest candidate_id '{}'",
            receipt_cid, manifest.candidate_id
        ));
    }
    let has_eval = receipt_json.get("oof_evaluation").is_some()
        || receipt_json.get("holdout_evaluation").is_some()
        || receipt_json.get("eval_id").is_some();
    if !has_eval {
        return Err("eval_receipt.json missing evaluation receipt fields".into());
    }

    let now = now_ms();
    let conn = store.connect()?;
    conn.execute(
        "INSERT INTO bundles(bundle_id, project_id, candidate_id, bundle_dir, manifest_sha256, verified, created_ms)
         VALUES(?1, ?2, ?3, ?4, ?5, 1, ?6)
         ON CONFLICT(bundle_id) DO UPDATE SET
            project_id=excluded.project_id,
            candidate_id=excluded.candidate_id,
            bundle_dir=excluded.bundle_dir,
            manifest_sha256=excluded.manifest_sha256,
            verified=1",
        params![
            manifest.bundle_id,
            manifest.project_id,
            manifest.candidate_id,
            canonical_dir.to_string_lossy().as_ref(),
            manifest_sha256,
            now
        ],
    )
    .map_err(|e| format!("failed persisting bundle record: {e}"))?;

    Ok(BundleVerifyReceipt {
        bundle_id: manifest.bundle_id,
        project_id: manifest.project_id,
        candidate_id: manifest.candidate_id,
        schema_version: manifest.schema_version,
        bundle_dir: canonical_dir,
        manifest_sha256,
        verified: true,
        file_count: verified_files.len(),
        total_bytes,
        verified_files,
    })
}

pub fn list_bundles(store: &StateStore, project_id: Option<&str>) -> Result<Vec<BundleRecord>> {
    let conn = store.connect()?;
    let (sql, bind): (&str, Option<&str>) = if let Some(p) = project_id {
        (
            "SELECT bundle_id, project_id, candidate_id, bundle_dir, manifest_sha256, verified, created_ms
             FROM bundles WHERE project_id=?1 ORDER BY created_ms DESC",
            Some(p),
        )
    } else {
        (
            "SELECT bundle_id, project_id, candidate_id, bundle_dir, manifest_sha256, verified, created_ms
             FROM bundles ORDER BY created_ms DESC",
            None,
        )
    };
    let mut stmt = conn.prepare(sql).map_err(|e| e.to_string())?;
    let rows = if let Some(p) = bind {
        stmt.query_map(params![p], |r| {
            Ok(BundleRecord {
                bundle_id: r.get(0)?,
                project_id: r.get(1)?,
                candidate_id: r.get(2)?,
                bundle_dir: r.get(3)?,
                manifest_sha256: r.get(4)?,
                verified: r.get::<_, i64>(5)? != 0,
                created_ms: r.get(6)?,
            })
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect()
    } else {
        stmt.query_map([], |r| {
            Ok(BundleRecord {
                bundle_id: r.get(0)?,
                project_id: r.get(1)?,
                candidate_id: r.get(2)?,
                bundle_dir: r.get(3)?,
                manifest_sha256: r.get(4)?,
                verified: r.get::<_, i64>(5)? != 0,
                created_ms: r.get(6)?,
            })
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect()
    };
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    fn build_valid_bundle(root: &Path) -> PathBuf {
        let bdir = root.join("bundle_v3");
        fs::create_dir_all(bdir.join("model")).unwrap();

        let files_content: Vec<(&str, &str)> = vec![
            (
                "eval_receipt.json",
                r#"{"candidate_id":"cand_1","metric":"roc_auc","oof_evaluation":{"score":0.95}}"#,
            ),
            ("predict.py", "print('predict')\n"),
            ("serve.py", "print('serve')\n"),
            ("Dockerfile", "FROM python:3.11-slim\n"),
            ("requirements.lock", "numpy==2.0.0\n"),
            ("model_card.md", "# Model Card\n"),
            ("model/weights.bin", "weights_payload"),
        ];

        let mut digests: BTreeMap<String, String> = BTreeMap::new();
        for (rel, content) in &files_content {
            let p = bdir.join(rel);
            fs::write(&p, content.as_bytes()).unwrap();
            digests.insert((*rel).to_string(), sha256_hex(content.as_bytes()));
        }

        let manifest = json!({
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "bundle_id": "bundle-test-001",
            "project_id": "proj_b",
            "candidate_id": "cand_1",
            "files": digests,
        });
        fs::write(
            bdir.join("manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        bdir
    }

    #[test]
    fn verify_bundle_passes_and_persists_sqlite_record() {
        let dir = tempdir().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();
        let bdir = build_valid_bundle(dir.path());

        let rec = verify_bundle(&store, &bdir, Some("proj_b")).unwrap();
        assert!(rec.verified);
        assert_eq!(rec.bundle_id, "bundle-test-001");
        assert_eq!(rec.file_count, 7);

        let rows = list_bundles(&store, Some("proj_b")).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].manifest_sha256, rec.manifest_sha256);
        assert!(rows[0].verified);
    }

    #[test]
    fn verify_bundle_rejects_tamper_missing_unlisted_and_symlink() {
        let dir = tempdir().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();

        // 1. Tampered byte
        let b_tamper = build_valid_bundle(&dir.path().join("t1"));
        fs::write(b_tamper.join("predict.py"), b"print('tampered')\n").unwrap();
        let err = verify_bundle(&store, &b_tamper, None).unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "got: {err}");

        // 2. Unlisted extra file
        let b_extra = build_valid_bundle(&dir.path().join("t2"));
        fs::write(b_extra.join("sneaky.py"), b"evil").unwrap();
        let err = verify_bundle(&store, &b_extra, None).unwrap_err();
        assert!(err.contains("unlisted file"), "got: {err}");

        // 3. Missing required file
        let b_missing = build_valid_bundle(&dir.path().join("t3"));
        fs::remove_file(b_missing.join("Dockerfile")).unwrap();
        let err = verify_bundle(&store, &b_missing, None).unwrap_err();
        assert!(err.contains("missing required file"), "got: {err}");

        // 4. Symlink refusal
        let b_sym = build_valid_bundle(&dir.path().join("t4"));
        let outside = dir.path().join("outside.txt");
        fs::write(&outside, b"secret").unwrap();
        symlink(&outside, b_sym.join("model/link.txt")).unwrap();
        let err = verify_bundle(&store, &b_sym, None).unwrap_err();
        assert!(err.contains("symlink"), "got: {err}");

        // None of the failed verifications should be persisted
        assert!(list_bundles(&store, None).unwrap().is_empty());
    }
}
