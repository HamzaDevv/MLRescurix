use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use rusqlite::{params, Connection};
use sha2::{Digest, Sha256};

use crate::Result;

pub const SCHEMA_V4_SQL: &str = include_str!("schema_v4.sql");
pub const SCHEMA_VERSION: i64 = 4;
pub const CONTROL_PLANE_SCHEMA_VERSION: i64 = 5;

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(i64::MAX as u128) as i64
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn ensure_safe_dir(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlink directory: {}", path.display()));
        }
        if !meta.is_dir() {
            return Err(format!("expected directory at {}", path.display()));
        }
        return Ok(());
    }
    fs::create_dir_all(path).map_err(|e| format!("failed to create dir {}: {e}", path.display()))?;
    let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!("invalid directory created at {}", path.display()));
    }
    Ok(())
}

pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or("target path missing parent directory")?;
    ensure_safe_dir(parent)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlink target: {}", path.display()));
        }
    }
    let tmp = parent.join(format!(
        ".tmp-{}-{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    {
        let mut f = fs::File::create(&tmp).map_err(|e| format!("failed creating temp file: {e}"))?;
        f.write_all(data).map_err(|e| format!("failed writing temp file: {e}"))?;
        f.sync_all().map_err(|e| format!("failed syncing temp file: {e}"))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("failed renaming temp file: {e}"))?;
    Ok(())
}

pub struct StateStore {
    pub state_dir: PathBuf,
    pub db_path: PathBuf,
}

impl StateStore {
    pub fn init(state_dir: &Path) -> Result<Self> {
        ensure_safe_dir(state_dir)?;
        let db_path = state_dir.join("state.sqlite");
        if let Ok(meta) = fs::symlink_metadata(&db_path) {
            if meta.file_type().is_symlink() {
                return Err("state.sqlite must not be a symlink".into());
            }
        }
        let store = Self {
            state_dir: state_dir.to_path_buf(),
            db_path,
        };
        let conn = store.connect()?;
        conn.execute_batch(SCHEMA_V4_SQL)
            .map_err(|e| format!("failed initializing schema_v4: {e}"))?;
        conn.execute(
            "INSERT INTO schema_meta(id, version, updated_ms) VALUES(1, ?1, ?2)
             ON CONFLICT(id) DO UPDATE SET version=excluded.version, updated_ms=excluded.updated_ms",
            params![SCHEMA_VERSION, now_ms()],
        )
        .map_err(|e| format!("failed updating schema_meta: {e}"))?;
        Ok(store)
    }

    pub fn open(state_dir: &Path) -> Result<Self> {
        Self::init(state_dir)
    }

    pub fn connect(&self) -> Result<Connection> {
        let conn = Connection::open(&self.db_path)
            .map_err(|e| format!("failed opening {}: {e}", self.db_path.display()))?;
        conn.busy_timeout(std::time::Duration::from_millis(10_000))
            .map_err(|e| format!("failed setting sqlite busy_timeout: {e}"))?;
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL; PRAGMA foreign_keys = ON;")
            .map_err(|e| format!("failed setting sqlite pragmas: {e}"))?;
        Ok(conn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn initializes_schema_v4_idempotently() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(dir.path()).unwrap();
        let conn = store.connect().unwrap();
        let ver: i64 = conn
            .query_row("SELECT version FROM schema_meta WHERE id=1", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ver, SCHEMA_VERSION);
        // Re-opening must be idempotent
        let store2 = StateStore::open(dir.path()).unwrap();
        let conn2 = store2.connect().unwrap();
        let count: i64 = conn2
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='kaggle_jobs'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }
}
