use std::{
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::{
    db::{now_ms, sha256_hex, StateStore},
    Result,
};

static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostResources {
    pub os: String,
    pub arch: String,
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub reserve_ram_mb: u64,
    pub safe_worker_budget_mb: u64,
    pub cpu_cores: u32,
    pub active_leases: usize,
    pub leased_ram_mb: u64,
    pub leased_threads: u32,
    pub remaining_safe_ram_mb: u64,
    pub recommended_max_workers: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerLease {
    pub lease_id: String,
    pub project_id: String,
    pub role: String,
    pub memory_mb: u64,
    pub threads: u32,
    pub device: String,
    pub expires_ms: i64,
}

fn probe_ram_mb() -> (u64, u64) {
    #[cfg(target_os = "macos")]
    {
        let total_bytes = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
            .unwrap_or(8 * 1024 * 1024 * 1024);
        let total_mb = total_bytes / (1024 * 1024);

        let avail_mb = Command::new("vm_stat")
            .output()
            .ok()
            .and_then(|o| {
                let text = String::from_utf8_lossy(&o.stdout);
                let page_size: u64 = text
                    .lines()
                    .next()
                    .and_then(|l| l.split("page size of ").nth(1))
                    .and_then(|r| r.split(' ').next())
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(16384);
                let mut free_pages = 0u64;
                for line in text.lines() {
                    if line.starts_with("Pages free:")
                        || line.starts_with("Pages inactive:")
                        || line.starts_with("Pages speculative:")
                    {
                        if let Some(val) = line.split(':').nth(1) {
                            let num = val.trim().trim_end_matches('.').parse::<u64>().unwrap_or(0);
                            free_pages += num;
                        }
                    }
                }
                if free_pages > 0 {
                    Some((free_pages * page_size) / (1024 * 1024))
                } else {
                    None
                }
            })
            .unwrap_or(total_mb / 2);

        return (total_mb, avail_mb.min(total_mb));
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kb = None;
            let mut avail_kb = None;
            for line in meminfo.lines() {
                if line.starts_with("MemTotal:") {
                    total_kb = line.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok());
                } else if line.starts_with("MemAvailable:") {
                    avail_kb = line.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok());
                }
            }
            let t = total_kb.unwrap_or(8 * 1024 * 1024) / 1024;
            let a = avail_kb.unwrap_or(t * 512) / 1024;
            return (t, a.min(t));
        }
    }

    #[allow(unreachable_code)]
    (8192, 4096)
}

fn pid_is_alive(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

pub fn reap_stale_leases(store: &StateStore) -> Result<usize> {
    let conn = store.connect()?;
    let now = now_ms();
    let mut stmt = conn
        .prepare("SELECT lease_id, pid, expires_ms FROM worker_leases WHERE status='active'")
        .map_err(|e| e.to_string())?;
    let rows: Vec<(String, Option<i64>, i64)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();
    drop(stmt);

    let mut reaped = 0usize;
    for (lease_id, pid_opt, expires_ms) in rows {
        let dead_pid = pid_opt.is_some_and(|p| !pid_is_alive(p));
        if expires_ms <= now || dead_pid {
            conn.execute(
                "UPDATE worker_leases SET status='expired', released_ms=?2 WHERE lease_id=?1 AND status='active'",
                params![lease_id, now],
            )
            .map_err(|e| e.to_string())?;
            reaped += 1;
        }
    }
    Ok(reaped)
}

pub fn probe_resources(store: &StateStore) -> Result<HostResources> {
    let _ = reap_stale_leases(store)?;
    let (total_ram_mb, available_ram_mb) = probe_ram_mb();
    let reserve_ram_mb = ((total_ram_mb as f64) * 0.30).ceil() as u64;
    let safe_worker_budget_mb = available_ram_mb
        .min(total_ram_mb.saturating_sub(reserve_ram_mb))
        .max(512);
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);

    let conn = store.connect()?;
    let (active_leases, leased_ram_mb, leased_threads): (i64, i64, i64) = conn
        .query_row(
            "SELECT count(*), COALESCE(sum(memory_mb), 0), COALESCE(sum(threads), 0)
             FROM worker_leases WHERE status='active'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .map_err(|e| e.to_string())?;

    let remaining_safe_ram_mb = safe_worker_budget_mb.saturating_sub(leased_ram_mb.max(0) as u64);
    let recommended_max_workers = (cpu_cores / 3).clamp(1, 3).min(((total_ram_mb / 4096) as u32).max(1));

    Ok(HostResources {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        total_ram_mb,
        available_ram_mb,
        reserve_ram_mb,
        safe_worker_budget_mb,
        cpu_cores,
        active_leases: active_leases.max(0) as usize,
        leased_ram_mb: leased_ram_mb.max(0) as u64,
        leased_threads: leased_threads.max(0) as u32,
        remaining_safe_ram_mb,
        recommended_max_workers,
    })
}

pub fn acquire_worker_lease(
    store: &StateStore,
    project_id: &str,
    role: &str,
    requested_ram_mb: u64,
    requested_threads: u32,
    device: &str,
    pid: Option<i64>,
    ttl_ms: i64,
) -> Result<WorkerLease> {
    let status = probe_resources(store)?;
    if requested_ram_mb > status.remaining_safe_ram_mb {
        return Err(format!(
            "resource admission refused: requested {} MB exceeds safe remaining host budget {} MB (total={}, avail={}, leased={})",
            requested_ram_mb,
            status.remaining_safe_ram_mb,
            status.total_ram_mb,
            status.available_ram_mb,
            status.leased_ram_mb
        ));
    }
    let avail_threads = status.cpu_cores.saturating_sub(status.leased_threads).max(1);
    let granted_threads = requested_threads.clamp(1, avail_threads);
    let now = now_ms();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid_tag = std::process::id();
    let expires_ms = now + ttl_ms.max(10_000);
    let lease_id = format!(
        "lease-{}-{}",
        now,
        &sha256_hex(format!("{project_id}:{role}:{now}:{nanos}:{pid_tag}:{seq}").as_bytes())[..12]
    );

    let conn = store.connect()?;
    conn.execute(
        "INSERT INTO worker_leases(lease_id, project_id, role, pid, memory_mb, threads, device, status, created_ms, expires_ms)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, 'active', ?8, ?9)",
        params![
            lease_id,
            project_id,
            role,
            pid,
            requested_ram_mb as i64,
            granted_threads as i64,
            device,
            now,
            expires_ms
        ],
    )
    .map_err(|e| format!("failed acquiring worker lease: {e}"))?;

    Ok(WorkerLease {
        lease_id,
        project_id: project_id.to_string(),
        role: role.to_string(),
        memory_mb: requested_ram_mb,
        threads: granted_threads,
        device: device.to_string(),
        expires_ms,
    })
}

pub fn release_worker_lease(store: &StateStore, lease_id: &str) -> Result<bool> {
    let conn = store.connect()?;
    let updated = conn
        .execute(
            "UPDATE worker_leases SET status='released', released_ms=?2 WHERE lease_id=?1 AND status='active'",
            params![lease_id, now_ms()],
        )
        .map_err(|e| e.to_string())?;
    Ok(updated > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn lease_tracks_ram_and_releases_cleanly() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(dir.path()).unwrap();
        let res0 = probe_resources(&store).unwrap();
        assert!(res0.total_ram_mb >= 512);

        let lease = acquire_worker_lease(&store, "proj-1", "engineer", 256, 2, "cpu", None, 60_000).unwrap();
        let res1 = probe_resources(&store).unwrap();
        assert_eq!(res1.active_leases, 1);
        assert_eq!(res1.leased_ram_mb, 256);

        // Requesting far more than safe remaining RAM must fail closed
        assert!(acquire_worker_lease(&store, "proj-1", "heavy", res0.total_ram_mb * 2, 2, "cpu", None, 60_000).is_err());

        assert!(release_worker_lease(&store, &lease.lease_id).unwrap());
        let res2 = probe_resources(&store).unwrap();
        assert_eq!(res2.active_leases, 0);
    }
}
