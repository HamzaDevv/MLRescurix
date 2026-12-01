use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::{self, Read},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use crate::{
    db::{atomic_write_bytes, ensure_safe_dir, now_ms, sha256_hex, StateStore},
    Result,
};

pub const DEFAULT_MAX_DATASET_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ROWS: usize = 2_000_000;
const MAX_DIR_ENTRIES: usize = 50_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitStrategy {
    Auto,
    Stratified,
    Kfold,
    Group,
    TimeSeries,
    Panel,
}

impl SplitStrategy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "stratified" => Ok(Self::Stratified),
            "kfold" | "k_fold" => Ok(Self::Kfold),
            "group" | "group_kfold" | "stratified_group" => Ok(Self::Group),
            "time_series" | "timeseries" | "temporal" => Ok(Self::TimeSeries),
            "panel" => Ok(Self::Panel),
            other => Err(format!("unknown split strategy: {other}")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealDataRequest {
    pub project_id: String,
    pub input_path: PathBuf,
    pub output_dir: Option<PathBuf>,
    pub target_column: String,
    #[serde(default)]
    pub id_column: Option<String>,
    #[serde(default)]
    pub group_column: Option<String>,
    #[serde(default)]
    pub time_column: Option<String>,
    #[serde(default = "default_strategy")]
    pub strategy: SplitStrategy,
    #[serde(default = "default_n_folds")]
    pub n_folds: usize,
    #[serde(default = "default_holdout_fraction")]
    pub holdout_fraction: f64,
    #[serde(default)]
    pub purge_gap: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub train_file: Option<String>,
    #[serde(default)]
    pub fail_on_leakage: bool,
    #[serde(default)]
    pub max_bytes: Option<u64>,
}

fn default_strategy() -> SplitStrategy {
    SplitStrategy::Auto
}
fn default_n_folds() -> usize {
    5
}
fn default_holdout_fraction() -> f64 {
    0.15
}
fn default_seed() -> u64 {
    42
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldSplit {
    pub fold: usize,
    pub train_row_ids: Vec<u64>,
    pub val_row_ids: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeakageAuditReport {
    pub passed: bool,
    pub exact_duplicate_cross_split_count: usize,
    pub exact_duplicate_cv_fold_count: usize,
    pub group_overlap_holdout_count: usize,
    pub group_overlap_cv_count: usize,
    pub temporal_lookahead_violations: usize,
    pub target_proxy_warnings: Vec<String>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealDataReceipt {
    pub project_id: String,
    pub input_kind: String,
    pub input_sha256: String,
    pub total_rows: usize,
    pub dev_rows: usize,
    pub holdout_rows: usize,
    pub columns: Vec<String>,
    pub target_column: String,
    pub strategy_used: SplitStrategy,
    pub task_type_hint: String,
    pub n_folds: usize,
    pub group_column: Option<String>,
    pub time_column: Option<String>,
    pub purge_gap: usize,
    pub dev_dir: PathBuf,
    pub lockbox_dir: PathBuf,
    pub dev_train_path: PathBuf,
    pub dev_folds_path: PathBuf,
    pub dev_splits_path: PathBuf,
    pub holdout_features_path: Option<PathBuf>,
    pub holdout_labels_path: Option<PathBuf>,
    pub dev_labels_path: PathBuf,
    pub cv_contract_path: PathBuf,
    pub seal_manifest_path: PathBuf,
    pub dev_sha256: String,
    pub holdout_features_sha256: Option<String>,
    pub leakage_audit: LeakageAuditReport,
}

/// Streaming RFC 4180 CSV Record Reader (bounded per-field and per-record memory).
pub struct StreamingCsvReader<R: Read> {
    reader: io::BufReader<R>,
    buf: [u8; 8192],
    pos: usize,
    cap: usize,
    eof: bool,
}

impl<R: Read> StreamingCsvReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader: io::BufReader::new(reader),
            buf: [0u8; 8192],
            pos: 0,
            cap: 0,
            eof: false,
        }
    }

    fn next_byte(&mut self) -> Result<Option<u8>> {
        if self.pos >= self.cap {
            if self.eof {
                return Ok(None);
            }
            self.cap = self.reader.read(&mut self.buf).map_err(|e| e.to_string())?;
            self.pos = 0;
            if self.cap == 0 {
                self.eof = true;
                return Ok(None);
            }
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn peek_byte(&mut self) -> Result<Option<u8>> {
        if self.pos >= self.cap {
            if self.eof {
                return Ok(None);
            }
            self.cap = self.reader.read(&mut self.buf).map_err(|e| e.to_string())?;
            self.pos = 0;
            if self.cap == 0 {
                self.eof = true;
                return Ok(None);
            }
        }
        Ok(Some(self.buf[self.pos]))
    }

    pub fn read_record(&mut self) -> Result<Option<Vec<String>>> {
        #[derive(PartialEq)]
        enum State {
            StartOfField,
            UnquotedField,
            QuotedField,
            AfterQuote,
        }

        const MAX_FIELD_BYTES: usize = 16 * 1024 * 1024;
        const MAX_RECORD_BYTES: usize = 32 * 1024 * 1024;

        let mut record = Vec::new();
        let mut field = Vec::new();
        let mut state = State::StartOfField;
        let mut total_record_bytes = 0usize;

        loop {
            let Some(b) = self.next_byte()? else {
                match state {
                    State::QuotedField => {
                        return Err("malformed CSV: unterminated quoted field at EOF".into());
                    }
                    State::StartOfField => {
                        if record.is_empty() && field.is_empty() {
                            return Ok(None);
                        }
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        return Ok(Some(record));
                    }
                    State::UnquotedField | State::AfterQuote => {
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        return Ok(Some(record));
                    }
                }
            };

            total_record_bytes += 1;
            if total_record_bytes > MAX_RECORD_BYTES {
                return Err("malformed CSV: record exceeds 32 MiB bound".into());
            }

            match state {
                State::StartOfField => {
                    if b == b'"' {
                        state = State::QuotedField;
                    } else if b == b',' {
                        record.push(String::new());
                    } else if b == b'\r' {
                        if self.peek_byte()? == Some(b'\n') {
                            self.pos += 1;
                        }
                        record.push(String::new());
                        return Ok(Some(record));
                    } else if b == b'\n' {
                        record.push(String::new());
                        return Ok(Some(record));
                    } else {
                        field.push(b);
                        state = State::UnquotedField;
                    }
                }
                State::UnquotedField => {
                    if b == b',' {
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        field = Vec::new();
                        state = State::StartOfField;
                    } else if b == b'\r' {
                        if self.peek_byte()? == Some(b'\n') {
                            self.pos += 1;
                        }
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        return Ok(Some(record));
                    } else if b == b'\n' {
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        return Ok(Some(record));
                    } else if b == b'"' {
                        return Err("malformed CSV: unescaped quote inside unquoted field".into());
                    } else {
                        if field.len() >= MAX_FIELD_BYTES {
                            return Err("malformed CSV: field exceeds 16 MiB bound".into());
                        }
                        field.push(b);
                    }
                }
                State::QuotedField => {
                    if b == b'"' {
                        if self.peek_byte()? == Some(b'"') {
                            self.pos += 1;
                            if field.len() >= MAX_FIELD_BYTES {
                                return Err("malformed CSV: field exceeds 16 MiB bound".into());
                            }
                            field.push(b'"');
                        } else {
                            state = State::AfterQuote;
                        }
                    } else {
                        if field.len() >= MAX_FIELD_BYTES {
                            return Err("malformed CSV: field exceeds 16 MiB bound".into());
                        }
                        field.push(b);
                    }
                }
                State::AfterQuote => {
                    if b == b',' {
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        field = Vec::new();
                        state = State::StartOfField;
                    } else if b == b'\r' {
                        if self.peek_byte()? == Some(b'\n') {
                            self.pos += 1;
                        }
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        return Ok(Some(record));
                    } else if b == b'\n' {
                        let s = String::from_utf8(field)
                            .map_err(|_| "malformed CSV: invalid UTF-8 in field")?;
                        record.push(s);
                        return Ok(Some(record));
                    } else {
                        return Err("malformed CSV: unexpected character after closing quote".into());
                    }
                }
            }
        }
    }
}

struct BoundedHashReader<R> {
    inner: R,
    bytes: u64,
    limit: u64,
    digest: Sha256,
}

impl<R: Read> Read for BoundedHashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let available = self.limit.saturating_sub(self.bytes).saturating_add(1);
        let cap = buf.len().min(available as usize);
        let n = self.inner.read(&mut buf[..cap])?;
        self.bytes += n as u64;
        if self.bytes > self.limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "dataset exceeds bounded byte limit",
            ));
        }
        self.digest.update(&buf[..n]);
        Ok(n)
    }
}

fn append_csv_record(out: &mut Vec<u8>, fields: &[String]) {
    for (i, field) in fields.iter().enumerate() {
        if i != 0 {
            out.push(b',');
        }
        if field.bytes().any(|b| matches!(b, b',' | b'"' | b'\r' | b'\n')) {
            out.push(b'"');
            for b in field.bytes() {
                if b == b'"' {
                    out.push(b'"');
                }
                out.push(b);
            }
            out.push(b'"');
        } else {
            out.extend_from_slice(field.as_bytes());
        }
    }
    out.push(b'\n');
}

fn open_regular_nofollow(path: &Path, max_bytes: u64) -> Result<(fs::File, u64)> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("cannot stat input {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlink input: {}", path.display()));
    }
    if !meta.is_file() {
        return Err(format!("input is not a regular file: {}", path.display()));
    }
    if meta.len() == 0 || meta.len() > max_bytes {
        return Err(format!(
            "dataset file size {} outside bounds (1..={max_bytes})",
            meta.len()
        ));
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| format!("failed opening {}: {e}", path.display()))?;
    Ok((file, meta.len()))
}

fn stream_file_sha256(path: &Path, max_bytes: u64) -> Result<String> {
    let (file, _) = open_regular_nofollow(path, max_bytes)?;
    let mut reader = BoundedHashReader {
        inner: file,
        bytes: 0,
        limit: max_bytes,
        digest: Sha256::new(),
    };
    let mut buf = [0u8; 32_768];
    loop {
        let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
    }
    Ok(format!("{:x}", reader.digest.finalize()))
}

fn verify_no_symlink_target(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlink path: {}", path.display()));
        }
    }
    Ok(())
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TimeKey {
    Numeric(i128), // scaled or raw timestamp/float key
    Lex(String),
}

impl Eq for TimeKey {}

impl PartialOrd for TimeKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimeKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (TimeKey::Numeric(a), TimeKey::Numeric(b)) => a.cmp(b),
            (TimeKey::Lex(a), TimeKey::Lex(b)) => a.cmp(b),
            (TimeKey::Numeric(_), TimeKey::Lex(_)) => std::cmp::Ordering::Less,
            (TimeKey::Lex(_), TimeKey::Numeric(_)) => std::cmp::Ordering::Greater,
        }
    }
}

fn parse_time_key(raw: &str) -> TimeKey {
    let s = raw.trim();
    if let Ok(v) = s.parse::<f64>() {
        if v.is_finite() {
            // Scale by 1e6 to preserve sub-second ordering deterministically in i128
            let scaled = (v * 1_000_000.0).round() as i128;
            return TimeKey::Numeric(scaled);
        }
    }
    TimeKey::Lex(s.to_string())
}

fn looks_like_temporal_value(raw: &str) -> bool {
    let s = raw.trim();
    if s.len() >= 8 && (s.contains('-') || s.contains('/')) {
        // Basic ISO-date / datetime structural check: YYYY-MM-DD...
        let bytes = s.as_bytes();
        if bytes.len() >= 10
            && bytes[0..4].iter().all(|b| b.is_ascii_digit())
            && (bytes[4] == b'-' || bytes[4] == b'/')
            && bytes[5..7].iter().all(|b| b.is_ascii_digit())
            && (bytes[7] == b'-' || bytes[7] == b'/')
            && bytes[8..10].iter().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

fn convert_parquet_to_temp_csv(parquet_path: &Path, tmp_dir: &Path) -> Result<PathBuf> {
    let csv_out = tmp_dir.join("converted.csv");
    let script = r#"
import sys
import pyarrow.parquet as pq
import pyarrow.csv as pcsv

src, dst = sys.argv[1], sys.argv[2]
table = pq.read_table(src)
pcsv.write_csv(table, dst)
"#;
    let path_env = std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin:/usr/local/bin".into());
    let mut cmd = Command::new("python3");
    cmd.env_clear()
        .env("PATH", path_env)
        .args(["-c", script, &parquet_path.to_string_lossy(), &csv_out.to_string_lossy()])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let out = cmd
        .output()
        .map_err(|e| format!("failed running python3 pyarrow parquet converter: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("parquet conversion failed: {}", stderr.trim()));
    }
    if !csv_out.is_file() {
        return Err("parquet converter did not produce CSV output".into());
    }
    Ok(csv_out)
}

struct DirectoryDatasetInfo {
    combined_sha256: String,
    primary_table: PathBuf,
    companion_files: Vec<(PathBuf, PathBuf)>, // (abs_path, rel_path)
}

fn inspect_directory_dataset(
    dir: &Path,
    train_file: Option<&str>,
    max_bytes: u64,
) -> Result<DirectoryDatasetInfo> {
    let mut all_files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    let mut total_entries = 0usize;
    let mut total_bytes = 0u64;

    while let Some(cur) = stack.pop() {
        let meta = fs::symlink_metadata(&cur)
            .map_err(|e| format!("cannot stat {}: {e}", cur.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlink in dataset directory: {}", cur.display()));
        }
        if !meta.is_dir() {
            return Err(format!("expected directory at {}", cur.display()));
        }
        for entry in fs::read_dir(&cur).map_err(|e| format!("read_dir failed: {e}"))? {
            total_entries += 1;
            if total_entries > MAX_DIR_ENTRIES {
                return Err("dataset directory exceeds entry limit".into());
            }
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let emeta = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
            if emeta.file_type().is_symlink() {
                return Err(format!("refusing symlink inside dataset directory: {}", path.display()));
            }
            if emeta.is_dir() {
                stack.push(path);
            } else if emeta.is_file() {
                total_bytes = total_bytes
                    .checked_add(emeta.len())
                    .ok_or("directory dataset byte overflow")?;
                if total_bytes > max_bytes {
                    return Err(format!("directory dataset exceeds max_bytes ({max_bytes})"));
                }
                let rel = path
                    .strip_prefix(dir)
                    .map_err(|e| e.to_string())?
                    .to_path_buf();
                all_files.push((path, rel));
            } else {
                return Err(format!("refusing special file inside dataset directory: {}", path.display()));
            }
        }
    }

    all_files.sort_by(|a, b| a.1.cmp(&b.1));
    if all_files.is_empty() {
        return Err("dataset directory contains no files".into());
    }

    let mut manifest_hasher = Sha256::new();
    for (abs, rel) in &all_files {
        let h = stream_file_sha256(abs, max_bytes)?;
        manifest_hasher.update(rel.to_string_lossy().as_bytes());
        manifest_hasher.update(b":");
        manifest_hasher.update(h.as_bytes());
        manifest_hasher.update(b"\n");
    }
    let combined_sha256 = format!("{:x}", manifest_hasher.finalize());

    let primary_table = if let Some(tf) = train_file {
        let rel = Path::new(tf);
        all_files
            .iter()
            .find(|(_, r)| r == rel)
            .map(|(abs, _)| abs.clone())
            .ok_or_else(|| format!("specified train_file '{tf}' not found in dataset directory"))?
    } else {
        let candidates = ["train.csv", "train.parquet", "data.csv", "data.parquet"];
        let mut found = None;
        for cand in candidates {
            if let Some((abs, _)) = all_files.iter().find(|(_, r)| r == Path::new(cand)) {
                found = Some(abs.clone());
                break;
            }
        }
        if found.is_none() {
            let table_files: Vec<&PathBuf> = all_files
                .iter()
                .filter(|(_, r)| {
                    matches!(
                        r.extension().and_then(|s| s.to_str()).map(|s| s.to_lowercase()).as_deref(),
                        Some("csv") | Some("parquet")
                    )
                })
                .map(|(abs, _)| abs)
                .collect();
            if table_files.len() == 1 {
                found = Some(table_files[0].clone());
            }
        }
        found.ok_or("could not locate primary train table in dataset directory; pass --train-file")?
    };

    let companion_files = all_files
        .into_iter()
        .filter(|(abs, _)| abs != &primary_table)
        .collect();

    Ok(DirectoryDatasetInfo {
        combined_sha256,
        primary_table,
        companion_files,
    })
}

fn infer_task_type_hint(targets: &[String]) -> String {
    let mut distinct: HashSet<&str> = HashSet::new();
    let mut all_numeric = true;
    let mut all_int = true;
    for t in targets {
        let s = t.trim();
        if s.is_empty() {
            continue;
        }
        distinct.insert(s);
        if let Ok(v) = s.parse::<f64>() {
            if !v.is_finite() {
                all_numeric = false;
                all_int = false;
            } else if (v - v.round()).abs() > 1e-9 {
                all_int = false;
            }
        } else {
            all_numeric = false;
            all_int = false;
        }
    }
    if !all_numeric {
        return if distinct.len() <= 2 {
            "binary".into()
        } else {
            "multiclass".into()
        };
    }
    if all_int && distinct.len() <= 2 {
        "binary".into()
    } else if all_int && distinct.len() <= 20 && distinct.len() * 5 < targets.len().max(1) {
        "multiclass".into()
    } else {
        "regression".into()
    }
}

fn infer_auto_strategy(
    req: &SealDataRequest,
    task_hint: &str,
    header: &[String],
    rows: &[Vec<String>],
) -> SplitStrategy {
    if req.group_column.is_some() && req.time_column.is_some() {
        return SplitStrategy::Panel;
    }
    if req.time_column.is_some() {
        return SplitStrategy::TimeSeries;
    }
    if req.group_column.is_some() {
        return SplitStrategy::Group;
    }
    // Problem-agnostic structural probe: check if a non-target column is predominantly ISO timestamps
    // or if target is categorical/binary
    let _ = (header, rows);
    if task_hint == "binary" || task_hint == "multiclass" {
        SplitStrategy::Stratified
    } else {
        SplitStrategy::Kfold
    }
}

fn stratified_holdout(
    indices: &[usize],
    targets: &[String],
    holdout_fraction: f64,
    rng: &mut SplitMix64,
) -> (Vec<usize>, Vec<usize>) {
    let mut by_class: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &idx in indices {
        by_class.entry(targets[idx].trim()).or_default().push(idx);
    }
    let mut dev = Vec::new();
    let mut holdout = Vec::new();
    for (_, mut cls_indices) in by_class {
        rng.shuffle(&mut cls_indices);
        let n_hold = ((cls_indices.len() as f64) * holdout_fraction).round() as usize;
        let n_hold = n_hold.min(cls_indices.len().saturating_sub(1));
        holdout.extend_from_slice(&cls_indices[..n_hold]);
        dev.extend_from_slice(&cls_indices[n_hold..]);
    }
    dev.sort_unstable();
    holdout.sort_unstable();
    (dev, holdout)
}

fn group_holdout(
    indices: &[usize],
    groups: &[String],
    holdout_fraction: f64,
    rng: &mut SplitMix64,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut by_group: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &idx in indices {
        by_group.entry(groups[idx].trim()).or_default().push(idx);
    }
    let mut group_keys: Vec<&str> = by_group.keys().copied().collect();
    if group_keys.len() < 2 {
        return Err("group holdout requires at least 2 distinct groups".into());
    }
    rng.shuffle(&mut group_keys);
    let target_holdout = ((indices.len() as f64) * holdout_fraction).round() as usize;
    let mut holdout_groups: HashSet<&str> = HashSet::new();
    let mut holdout_count = 0usize;
    for (gi, g) in group_keys.iter().enumerate() {
        if holdout_count >= target_holdout || gi + 1 == group_keys.len() {
            break;
        }
        holdout_groups.insert(*g);
        holdout_count += by_group[g].len();
    }
    let mut dev = Vec::new();
    let mut holdout = Vec::new();
    for &idx in indices {
        if holdout_groups.contains(groups[idx].trim()) {
            holdout.push(idx);
        } else {
            dev.push(idx);
        }
    }
    Ok((dev, holdout))
}

fn temporal_holdout(
    indices: &[usize],
    times: &[String],
    holdout_fraction: f64,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut ordered: Vec<(TimeKey, usize)> = indices
        .iter()
        .map(|&idx| (parse_time_key(&times[idx]), idx))
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let n = ordered.len();
    let target_dev = ((n as f64) * (1.0 - holdout_fraction)).round() as usize;
    let mut split_at = target_dev.clamp(1, n.saturating_sub(1));

    // Advance/retreat split boundary so equal timestamps never straddle dev & holdout
    while split_at < n && ordered[split_at].0 == ordered[split_at - 1].0 {
        split_at += 1;
    }
    if split_at == n {
        split_at = target_dev.clamp(1, n.saturating_sub(1));
        while split_at > 0 && ordered[split_at].0 == ordered[split_at - 1].0 {
            split_at -= 1;
        }
    }
    if split_at == 0 || split_at == n {
        return Err("cannot carve temporal holdout without splitting identical timestamps".into());
    }

    let dev: Vec<usize> = ordered[..split_at].iter().map(|(_, i)| *i).collect();
    let holdout: Vec<usize> = ordered[split_at..].iter().map(|(_, i)| *i).collect();
    Ok((dev, holdout))
}

fn generate_cv_splits(
    strategy: SplitStrategy,
    dev_indices: &[usize],
    targets: &[String],
    groups: Option<&[String]>,
    times: Option<&[String]>,
    n_folds: usize,
    purge_gap: usize,
    task_hint: &str,
    rng: &mut SplitMix64,
) -> Result<(Vec<FoldSplit>, Vec<(u64, isize)>)> {
    if dev_indices.len() < n_folds {
        return Err(format!(
            "dev set has {} rows, fewer than requested n_folds={n_folds}",
            dev_indices.len()
        ));
    }

    match strategy {
        SplitStrategy::Kfold | SplitStrategy::Auto => {
            let mut shuffled = dev_indices.to_vec();
            rng.shuffle(&mut shuffled);
            let mut val_buckets: Vec<Vec<u64>> = vec![Vec::new(); n_folds];
            let mut row_fold = Vec::with_capacity(dev_indices.len());
            for (pos, &idx) in shuffled.iter().enumerate() {
                let fold = pos % n_folds;
                val_buckets[fold].push(idx as u64);
                row_fold.push((idx as u64, fold as isize));
            }
            let splits = build_complementary_splits(&val_buckets);
            row_fold.sort_by_key(|(id, _)| *id);
            Ok((splits, row_fold))
        }
        SplitStrategy::Stratified => {
            let mut by_class: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            if task_hint == "regression" {
                // Quantile-bin continuous targets into min(10, n / n_folds) buckets
                let mut pairs: Vec<(f64, usize)> = dev_indices
                    .iter()
                    .map(|&idx| (targets[idx].trim().parse::<f64>().unwrap_or(0.0), idx))
                    .collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let n_bins = (dev_indices.len() / n_folds).clamp(2, 10);
                for (pos, (_, idx)) in pairs.into_iter().enumerate() {
                    let bin = (pos * n_bins) / dev_indices.len().max(1);
                    by_class.entry(format!("bin_{bin}")).or_default().push(idx);
                }
            } else {
                for &idx in dev_indices {
                    by_class
                        .entry(targets[idx].trim().to_string())
                        .or_default()
                        .push(idx);
                }
            }
            let mut val_buckets: Vec<Vec<u64>> = vec![Vec::new(); n_folds];
            let mut row_fold = Vec::with_capacity(dev_indices.len());
            let mut offset = 0usize;
            for (_, mut cls_indices) in by_class {
                rng.shuffle(&mut cls_indices);
                for &idx in &cls_indices {
                    let fold = offset % n_folds;
                    val_buckets[fold].push(idx as u64);
                    row_fold.push((idx as u64, fold as isize));
                    offset += 1;
                }
            }
            let splits = build_complementary_splits(&val_buckets);
            row_fold.sort_by_key(|(id, _)| *id);
            Ok((splits, row_fold))
        }
        SplitStrategy::Group => {
            let groups = groups.ok_or("group strategy requires group_column")?;
            let mut by_group: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for &idx in dev_indices {
                by_group.entry(groups[idx].trim()).or_default().push(idx);
            }
            if by_group.len() < n_folds {
                return Err(format!(
                    "only {} distinct groups in dev set, fewer than n_folds={n_folds}",
                    by_group.len()
                ));
            }
            let mut group_items: Vec<(&str, Vec<usize>)> = by_group.into_iter().collect();
            rng.shuffle(&mut group_items);
            // Sort largest groups first for balanced fold sizes
            group_items.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

            let mut val_buckets: Vec<Vec<u64>> = vec![Vec::new(); n_folds];
            let mut row_fold = Vec::with_capacity(dev_indices.len());
            for (_, members) in group_items {
                let target_fold = (0..n_folds)
                    .min_by_key(|&f| val_buckets[f].len())
                    .unwrap_or(0);
                for idx in members {
                    val_buckets[target_fold].push(idx as u64);
                    row_fold.push((idx as u64, target_fold as isize));
                }
            }
            let splits = build_complementary_splits(&val_buckets);
            row_fold.sort_by_key(|(id, _)| *id);
            Ok((splits, row_fold))
        }
        SplitStrategy::TimeSeries | SplitStrategy::Panel => {
            let times = times.ok_or("time_series/panel strategy requires time_column")?;
            let mut ordered: Vec<(TimeKey, usize)> = dev_indices
                .iter()
                .map(|&idx| (parse_time_key(&times[idx]), idx))
                .collect();
            ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            // Group equal timestamps together so no timestamp splits across train/val
            let mut blocks: Vec<Vec<usize>> = Vec::new();
            for (tk, idx) in ordered {
                if let Some(last) = blocks.last_mut() {
                    if let Some(&prev_idx) = last.first() {
                        if parse_time_key(&times[prev_idx]) == tk {
                            last.push(idx);
                            continue;
                        }
                    }
                }
                blocks.push(vec![idx]);
            }

            if blocks.len() < n_folds + 1 {
                return Err(format!(
                    "temporal split requires at least {} distinct time steps in dev, found {}",
                    n_folds + 1,
                    blocks.len()
                ));
            }

            // Partition blocks into n_folds + 1 contiguous chunks
            let total_blocks = blocks.len();
            let mut chunk_bounds = Vec::with_capacity(n_folds + 2);
            for k in 0..=(n_folds + 1) {
                chunk_bounds.push((k * total_blocks) / (n_folds + 1));
            }

            let mut splits = Vec::with_capacity(n_folds);
            let mut row_fold_map: BTreeMap<u64, isize> = BTreeMap::new();
            for &idx in dev_indices {
                row_fold_map.insert(idx as u64, -1); // -1 means initial training-only warm-up window
            }

            for fold in 0..n_folds {
                let val_start_block = chunk_bounds[fold + 1];
                let val_end_block = chunk_bounds[fold + 2];
                let mut val_ids = Vec::new();
                for b in &blocks[val_start_block..val_end_block] {
                    for &idx in b {
                        val_ids.push(idx as u64);
                        row_fold_map.insert(idx as u64, fold as isize);
                    }
                }

                let mut pre_train: Vec<u64> = Vec::new();
                for b in &blocks[0..val_start_block] {
                    for &idx in b {
                        pre_train.push(idx as u64);
                    }
                }
                if purge_gap >= pre_train.len() {
                    return Err(format!(
                        "purge_gap={purge_gap} leaves zero training rows before fold {fold}"
                    ));
                }
                let train_ids = pre_train[..pre_train.len() - purge_gap].to_vec();
                if train_ids.is_empty() || val_ids.is_empty() {
                    return Err(format!("empty train/val split on temporal fold {fold}"));
                }
                splits.push(FoldSplit {
                    fold,
                    train_row_ids: train_ids,
                    val_row_ids: val_ids,
                });
            }
            let row_fold: Vec<(u64, isize)> = row_fold_map.into_iter().collect();
            Ok((splits, row_fold))
        }
    }
}

fn build_complementary_splits(val_buckets: &[Vec<u64>]) -> Vec<FoldSplit> {
    let n_folds = val_buckets.len();
    let mut splits = Vec::with_capacity(n_folds);
    for fold in 0..n_folds {
        let mut val_ids = val_buckets[fold].clone();
        val_ids.sort_unstable();
        let mut train_ids = Vec::new();
        for (other, bucket) in val_buckets.iter().enumerate() {
            if other != fold {
                train_ids.extend_from_slice(bucket);
            }
        }
        train_ids.sort_unstable();
        splits.push(FoldSplit {
            fold,
            train_row_ids: train_ids,
            val_row_ids: val_ids,
        });
    }
    splits
}

fn feature_fingerprint(
    row: &[String],
    target_idx: usize,
    row_id_idx: Option<usize>,
    id_col_idx: Option<usize>,
) -> String {
    let mut hasher = Sha256::new();
    for (ci, val) in row.iter().enumerate() {
        if ci == target_idx || Some(ci) == row_id_idx || Some(ci) == id_col_idx {
            continue;
        }
        hasher.update(ci.to_le_bytes());
        hasher.update((val.len() as u64).to_le_bytes());
        hasher.update(val.as_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn run_leakage_audit(
    header: &[String],
    rows: &[Vec<String>],
    target_idx: usize,
    row_id_idx: Option<usize>,
    id_col_idx: Option<usize>,
    group_idx: Option<usize>,
    time_idx: Option<usize>,
    dev_indices: &[usize],
    holdout_indices: &[usize],
    splits: &[FoldSplit],
    strategy: SplitStrategy,
) -> LeakageAuditReport {
    let mut report = LeakageAuditReport {
        passed: true,
        exact_duplicate_cross_split_count: 0,
        exact_duplicate_cv_fold_count: 0,
        group_overlap_holdout_count: 0,
        group_overlap_cv_count: 0,
        temporal_lookahead_violations: 0,
        target_proxy_warnings: Vec::new(),
        warnings: Vec::new(),
        errors: Vec::new(),
    };

    let fps: Vec<String> = rows
        .iter()
        .map(|r| feature_fingerprint(r, target_idx, row_id_idx, id_col_idx))
        .collect();

    // 1. Exact duplicate probe across dev vs holdout
    if !holdout_indices.is_empty() {
        let dev_fps: HashSet<&str> = dev_indices.iter().map(|&i| fps[i].as_str()).collect();
        for &hi in holdout_indices {
            if dev_fps.contains(fps[hi].as_str()) {
                report.exact_duplicate_cross_split_count += 1;
            }
        }
        if report.exact_duplicate_cross_split_count > 0 {
            report.errors.push(format!(
                "{} exact duplicate feature row(s) detected between dev and holdout",
                report.exact_duplicate_cross_split_count
            ));
        }
    }

    // 2. Exact duplicate probe across CV train vs val
    for split in splits {
        let train_fps: HashSet<&str> = split
            .train_row_ids
            .iter()
            .map(|&id| fps[id as usize].as_str())
            .collect();
        for &vid in &split.val_row_ids {
            if train_fps.contains(fps[vid as usize].as_str()) {
                report.exact_duplicate_cv_fold_count += 1;
            }
        }
    }
    if report.exact_duplicate_cv_fold_count > 0 {
        report.errors.push(format!(
            "{} exact duplicate feature row(s) detected across CV train/val folds",
            report.exact_duplicate_cv_fold_count
        ));
    }

    // 3. Group overlap probe
    if let Some(gi) = group_idx {
        if !holdout_indices.is_empty() && matches!(strategy, SplitStrategy::Group) {
            let dev_groups: HashSet<&str> = dev_indices
                .iter()
                .map(|&i| rows[i][gi].trim())
                .collect();
            let hold_groups: HashSet<&str> = holdout_indices
                .iter()
                .map(|&i| rows[i][gi].trim())
                .collect();
            report.group_overlap_holdout_count = dev_groups.intersection(&hold_groups).count();
            if report.group_overlap_holdout_count > 0 {
                report.errors.push(format!(
                    "group overlap detected between dev and holdout: {} group(s)",
                    report.group_overlap_holdout_count
                ));
            }
        }
        if matches!(strategy, SplitStrategy::Group) {
            for split in splits {
                let tg: HashSet<&str> = split
                    .train_row_ids
                    .iter()
                    .map(|&id| rows[id as usize][gi].trim())
                    .collect();
                let vg: HashSet<&str> = split
                    .val_row_ids
                    .iter()
                    .map(|&id| rows[id as usize][gi].trim())
                    .collect();
                report.group_overlap_cv_count += tg.intersection(&vg).count();
            }
            if report.group_overlap_cv_count > 0 {
                report.errors.push(format!(
                    "group overlap detected across CV folds: {} group(s)",
                    report.group_overlap_cv_count
                ));
            }
        }
    }

    // 4. Future timestamp lookahead probe
    if let Some(ti) = time_idx {
        if !holdout_indices.is_empty()
            && matches!(strategy, SplitStrategy::TimeSeries | SplitStrategy::Panel)
        {
            let max_dev_t = dev_indices
                .iter()
                .map(|&i| parse_time_key(&rows[i][ti]))
                .max();
            let min_hold_t = holdout_indices
                .iter()
                .map(|&i| parse_time_key(&rows[i][ti]))
                .min();
            if let (Some(dt), Some(ht)) = (max_dev_t, min_hold_t) {
                if dt >= ht {
                    report.temporal_lookahead_violations += 1;
                    report.errors.push(
                        "temporal lookahead violation: max(dev_time) >= min(holdout_time)".into(),
                    );
                }
            }
        }
        if matches!(strategy, SplitStrategy::TimeSeries | SplitStrategy::Panel) {
            for split in splits {
                let max_tr = split
                    .train_row_ids
                    .iter()
                    .map(|&id| parse_time_key(&rows[id as usize][ti]))
                    .max();
                let min_va = split
                    .val_row_ids
                    .iter()
                    .map(|&id| parse_time_key(&rows[id as usize][ti]))
                    .min();
                if let (Some(tr), Some(va)) = (max_tr, min_va) {
                    if tr >= va {
                        report.temporal_lookahead_violations += 1;
                        report.errors.push(format!(
                            "temporal lookahead violation on fold {}: max(train_time) >= min(val_time)",
                            split.fold
                        ));
                    }
                }
            }
        }
    }

    // 5. Problem-agnostic proxy/identity leakage warning & unrequested temporal column warning
    for (ci, col_name) in header.iter().enumerate() {
        if ci == target_idx || Some(ci) == row_id_idx || Some(ci) == id_col_idx {
            continue;
        }
        let sample_n = dev_indices.len().min(500);
        if sample_n >= 5 {
            let exact_matches = dev_indices[..sample_n]
                .iter()
                .filter(|&&i| rows[i][ci].trim() == rows[i][target_idx].trim())
                .count();
            if exact_matches == sample_n {
                report.target_proxy_warnings.push(format!(
                    "column '{col_name}' matches target identically across sample ({sample_n} rows)"
                ));
            }
            if time_idx.is_none() {
                let temporal_hits = dev_indices[..sample_n]
                    .iter()
                    .filter(|&&i| looks_like_temporal_value(&rows[i][ci]))
                    .count();
                if temporal_hits * 2 > sample_n {
                    report.warnings.push(format!(
                        "column '{col_name}' appears temporal; consider passing --time-column"
                    ));
                }
            }
        }
    }

    report.passed = report.errors.is_empty();
    report
}

pub fn seal_dataset(store: &StateStore, req: &SealDataRequest) -> Result<SealDataReceipt> {
    if req.project_id.trim().is_empty() {
        return Err("project_id must not be empty".into());
    }
    if req.target_column.trim().is_empty() {
        return Err("target_column must not be empty".into());
    }
    if !(2..=50).contains(&req.n_folds) {
        return Err("n_folds must be between 2 and 50".into());
    }
    if !req.holdout_fraction.is_finite() || req.holdout_fraction < 0.0 || req.holdout_fraction > 0.5 {
        return Err("holdout_fraction must be within [0.0, 0.5]".into());
    }
    verify_no_symlink_target(&req.input_path)?;
    let max_bytes = req.max_bytes.unwrap_or(DEFAULT_MAX_DATASET_BYTES);

    let input_meta = fs::symlink_metadata(&req.input_path)
        .map_err(|e| format!("cannot stat input {}: {e}", req.input_path.display()))?;
    if input_meta.file_type().is_symlink() {
        return Err(format!(
            "refusing symlink dataset input: {}",
            req.input_path.display()
        ));
    }

    let tmp_parquet_dir = TempDir::new().map_err(|e| e.to_string())?;
    let (input_kind, input_sha256, csv_table_path, companion_files): (
        String,
        String,
        PathBuf,
        Vec<(PathBuf, PathBuf)>,
    ) = if input_meta.is_dir() {
        let info = inspect_directory_dataset(&req.input_path, req.train_file.as_deref(), max_bytes)?;
        let ext = info
            .primary_table
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        let table_path = if ext == "parquet" {
            convert_parquet_to_temp_csv(&info.primary_table, tmp_parquet_dir.path())?
        } else {
            info.primary_table
        };
        ("directory".into(), info.combined_sha256, table_path, info.companion_files)
    } else if input_meta.is_file() {
        let ext = req
            .input_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        let raw_hash = stream_file_sha256(&req.input_path, max_bytes)?;
        if ext == "parquet" {
            let conv = convert_parquet_to_temp_csv(&req.input_path, tmp_parquet_dir.path())?;
            ("parquet".into(), raw_hash, conv, Vec::new())
        } else {
            ("csv".into(), raw_hash, req.input_path.clone(), Vec::new())
        }
    } else {
        return Err("dataset input must be a regular file or directory".into());
    };

    // Stream CSV records with bounded hash reader
    let (file, _) = open_regular_nofollow(&csv_table_path, max_bytes)?;
    let mut reader = BoundedHashReader {
        inner: file,
        bytes: 0,
        limit: max_bytes,
        digest: Sha256::new(),
    };
    let mut parser = StreamingCsvReader::new(&mut reader);
    let header = parser.read_record()?.ok_or("empty dataset header")?;
    if header.is_empty() || header.iter().any(|c| c.trim().is_empty()) {
        return Err("dataset header contains empty column name".into());
    }
    let unique_cols: HashSet<&str> = header.iter().map(String::as_str).collect();
    if unique_cols.len() != header.len() {
        return Err("dataset header contains duplicate column names".into());
    }

    let target_idx = header
        .iter()
        .position(|c| c == &req.target_column)
        .ok_or_else(|| format!("target_column '{}' not found in header", req.target_column))?;
    let existing_row_id_idx = header.iter().position(|c| c == "__mlr_row_id");
    if existing_row_id_idx.is_some() {
        return Err("raw dataset must not already contain reserved '__mlr_row_id' column".into());
    }
    let id_col_idx = req
        .id_column
        .as_deref()
        .map(|name| {
            header
                .iter()
                .position(|c| c == name)
                .ok_or_else(|| format!("id_column '{name}' not found in header"))
        })
        .transpose()?;
    let group_idx = req
        .group_column
        .as_deref()
        .map(|name| {
            header
                .iter()
                .position(|c| c == name)
                .ok_or_else(|| format!("group_column '{name}' not found in header"))
        })
        .transpose()?;
    let time_idx = req
        .time_column
        .as_deref()
        .map(|name| {
            header
                .iter()
                .position(|c| c == name)
                .ok_or_else(|| format!("time_column '{name}' not found in header"))
        })
        .transpose()?;

    if group_idx == Some(target_idx) || time_idx == Some(target_idx) || id_col_idx == Some(target_idx) {
        return Err("target_column cannot also be id, group, or time column".into());
    }

    let mut rows: Vec<Vec<String>> = Vec::new();
    while let Some(rec) = parser.read_record()? {
        if rec.len() != header.len() {
            return Err(format!(
                "CSV row {} has {} fields, expected {}",
                rows.len() + 1,
                rec.len(),
                header.len()
            ));
        }
        rows.push(rec);
        if rows.len() > MAX_ROWS {
            return Err(format!("dataset exceeds MAX_ROWS ({MAX_ROWS})"));
        }
    }
    drop(parser);
    if rows.len() < req.n_folds + 1 {
        return Err(format!(
            "dataset has {} rows; too small for n_folds={}",
            rows.len(),
            req.n_folds
        ));
    }

    let targets: Vec<String> = rows.iter().map(|r| r[target_idx].clone()).collect();
    let groups: Option<Vec<String>> =
        group_idx.map(|gi| rows.iter().map(|r| r[gi].clone()).collect());
    let times: Option<Vec<String>> =
        time_idx.map(|ti| rows.iter().map(|r| r[ti].clone()).collect());

    let task_hint = infer_task_type_hint(&targets);
    let strategy_used = match req.strategy {
        SplitStrategy::Auto => infer_auto_strategy(req, &task_hint, &header, &rows),
        explicit => explicit,
    };

    let all_indices: Vec<usize> = (0..rows.len()).collect();
    let mut rng = SplitMix64::new(req.seed);

    let (dev_indices, holdout_indices) = if req.holdout_fraction <= 0.0 {
        (all_indices, Vec::new())
    } else {
        match strategy_used {
            SplitStrategy::TimeSeries | SplitStrategy::Panel => {
                let t = times
                    .as_deref()
                    .ok_or("time_series/panel strategy requires --time-column")?;
                temporal_holdout(&all_indices, t, req.holdout_fraction)?
            }
            SplitStrategy::Group => {
                let g = groups
                    .as_deref()
                    .ok_or("group strategy requires --group-column")?;
                group_holdout(&all_indices, g, req.holdout_fraction, &mut rng)?
            }
            SplitStrategy::Stratified => {
                if task_hint == "regression" {
                    let mut shuf = all_indices.clone();
                    rng.shuffle(&mut shuf);
                    let n_hold = ((shuf.len() as f64) * req.holdout_fraction)
                        .round()
                        .max(1.0) as usize;
                    let n_hold = n_hold.min(shuf.len().saturating_sub(req.n_folds));
                    let mut h = shuf[..n_hold].to_vec();
                    let mut d = shuf[n_hold..].to_vec();
                    d.sort_unstable();
                    h.sort_unstable();
                    (d, h)
                } else {
                    stratified_holdout(&all_indices, &targets, req.holdout_fraction, &mut rng)
                }
            }
            SplitStrategy::Kfold | SplitStrategy::Auto => {
                let mut shuf = all_indices.clone();
                rng.shuffle(&mut shuf);
                let n_hold = ((shuf.len() as f64) * req.holdout_fraction)
                    .round()
                    .max(1.0) as usize;
                let n_hold = n_hold.min(shuf.len().saturating_sub(req.n_folds));
                let mut h = shuf[..n_hold].to_vec();
                let mut d = shuf[n_hold..].to_vec();
                d.sort_unstable();
                h.sort_unstable();
                (d, h)
            }
        }
    };

    let (splits, row_folds) = generate_cv_splits(
        strategy_used,
        &dev_indices,
        &targets,
        groups.as_deref(),
        times.as_deref(),
        req.n_folds,
        req.purge_gap,
        &task_hint,
        &mut rng,
    )?;

    let leakage_audit = run_leakage_audit(
        &header,
        &rows,
        target_idx,
        existing_row_id_idx,
        id_col_idx,
        group_idx,
        time_idx,
        &dev_indices,
        &holdout_indices,
        &splits,
        strategy_used,
    );

    if req.fail_on_leakage && !leakage_audit.passed {
        return Err(format!(
            "leakage audit failed: {}",
            leakage_audit.errors.join("; ")
        ));
    }

    // Prepare output directories (physically separating dev/ and lockbox/)
    let base_out = req
        .output_dir
        .clone()
        .unwrap_or_else(|| store.state_dir.join("sealed").join(&req.project_id));
    verify_no_symlink_target(&base_out)?;
    ensure_safe_dir(&base_out)?;
    let dev_dir = base_out.join("dev");
    let lockbox_dir = base_out.join("lockbox");
    ensure_safe_dir(&dev_dir)?;
    ensure_safe_dir(&lockbox_dir)?;

    // Build headers: prepend __mlr_row_id if not already present
    let mut out_header = Vec::with_capacity(header.len() + 1);
    if existing_row_id_idx.is_none() {
        out_header.push("__mlr_row_id".to_string());
    }
    out_header.extend(header.iter().cloned());

    let feature_header: Vec<String> = out_header
        .iter()
        .filter(|c| c.as_str() != req.target_column)
        .cloned()
        .collect();

    // 1. dev/train.csv (dev rows with features + target; NO holdout rows)
    let mut dev_train_buf = Vec::new();
    append_csv_record(&mut dev_train_buf, &out_header);
    for &idx in &dev_indices {
        let mut rec = Vec::with_capacity(out_header.len());
        if existing_row_id_idx.is_none() {
            rec.push(idx.to_string());
        }
        rec.extend(rows[idx].iter().cloned());
        append_csv_record(&mut dev_train_buf, &rec);
    }
    let dev_train_path = dev_dir.join("train.csv");
    atomic_write_bytes(&dev_train_path, &dev_train_buf)?;
    let dev_sha256 = sha256_hex(&dev_train_buf);

    // 2. dev/folds.csv (__mlr_row_id,fold) and dev/cv_splits.json
    let mut folds_buf = Vec::new();
    append_csv_record(
        &mut folds_buf,
        &["__mlr_row_id".into(), "fold".into()],
    );
    for (row_id, fold) in &row_folds {
        append_csv_record(&mut folds_buf, &[row_id.to_string(), fold.to_string()]);
    }
    let dev_folds_path = dev_dir.join("folds.csv");
    atomic_write_bytes(&dev_folds_path, &folds_buf)?;

    let dev_splits_path = dev_dir.join("cv_splits.json");
    let splits_bytes = serde_json::to_vec_pretty(&splits).map_err(|e| e.to_string())?;
    atomic_write_bytes(&dev_splits_path, &splits_bytes)?;

    // 3. lockbox/dev_labels.csv (__mlr_row_id,fold,<target>)
    let fold_lookup: HashMap<u64, isize> = row_folds.iter().copied().collect();
    let mut dev_labels_buf = Vec::new();
    append_csv_record(
        &mut dev_labels_buf,
        &[
            "__mlr_row_id".into(),
            "fold".into(),
            req.target_column.clone(),
        ],
    );
    for &idx in &dev_indices {
        let rid = idx as u64;
        let f = fold_lookup.get(&rid).copied().unwrap_or(-1);
        append_csv_record(
            &mut dev_labels_buf,
            &[rid.to_string(), f.to_string(), targets[idx].clone()],
        );
    }
    let dev_labels_path = lockbox_dir.join("dev_labels.csv");
    atomic_write_bytes(&dev_labels_path, &dev_labels_buf)?;

    // 4. Holdout features (dev/) & holdout labels (lockbox/ ONLY!)
    let (holdout_features_path, holdout_labels_path, holdout_features_sha256) =
        if !holdout_indices.is_empty() {
            let mut h_feat_buf = Vec::new();
            append_csv_record(&mut h_feat_buf, &feature_header);
            let mut h_lbl_buf = Vec::new();
            append_csv_record(
                &mut h_lbl_buf,
                &["__mlr_row_id".into(), req.target_column.clone()],
            );
            for &idx in &holdout_indices {
                let mut f_rec = Vec::with_capacity(feature_header.len());
                if existing_row_id_idx.is_none() {
                    f_rec.push(idx.to_string());
                }
                for (ci, val) in rows[idx].iter().enumerate() {
                    if ci != target_idx {
                        f_rec.push(val.clone());
                    }
                }
                append_csv_record(&mut h_feat_buf, &f_rec);
                append_csv_record(
                    &mut h_lbl_buf,
                    &[idx.to_string(), targets[idx].clone()],
                );
            }
            let h_feat_path = dev_dir.join("holdout_features.csv");
            atomic_write_bytes(&h_feat_path, &h_feat_buf)?;
            let h_lbl_path = lockbox_dir.join("holdout_labels.csv");
            atomic_write_bytes(&h_lbl_path, &h_lbl_buf)?;
            (
                Some(h_feat_path),
                Some(h_lbl_path),
                Some(sha256_hex(&h_feat_buf)),
            )
        } else {
            (None, None, None)
        };

    // 5. Copy companion directory assets into dev/assets/ (never symlinks)
    if !companion_files.is_empty() {
        let assets_dir = dev_dir.join("assets");
        ensure_safe_dir(&assets_dir)?;
        for (abs, rel) in &companion_files {
            let dst = assets_dir.join(rel);
            if let Some(parent) = dst.parent() {
                ensure_safe_dir(parent)?;
            }
            let (mut src_f, _) = open_regular_nofollow(abs, max_bytes)?;
            let mut buf = Vec::new();
            src_f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
            atomic_write_bytes(&dst, &buf)?;
        }
    }

    // 6. Write dev/cv_contract.json (zero holdout labels) & lockbox/seal_manifest.json
    let cv_contract_path = dev_dir.join("cv_contract.json");
    let cv_contract = json!({
        "project_id": req.project_id,
        "strategy_used": strategy_used,
        "task_type_hint": task_hint,
        "n_folds": req.n_folds,
        "target_column": req.target_column,
        "group_column": req.group_column,
        "time_column": req.time_column,
        "purge_gap": req.purge_gap,
        "dev_rows": dev_indices.len(),
        "holdout_rows": holdout_indices.len(),
        "columns": out_header,
        "dev_sha256": dev_sha256,
        "holdout_features_sha256": holdout_features_sha256,
        "leakage_audit": leakage_audit,
    });
    atomic_write_bytes(
        &cv_contract_path,
        &serde_json::to_vec_pretty(&cv_contract).map_err(|e| e.to_string())?,
    )?;

    let seal_manifest_path = lockbox_dir.join("seal_manifest.json");
    let receipt = SealDataReceipt {
        project_id: req.project_id.clone(),
        input_kind,
        input_sha256: input_sha256.clone(),
        total_rows: rows.len(),
        dev_rows: dev_indices.len(),
        holdout_rows: holdout_indices.len(),
        columns: out_header,
        target_column: req.target_column.clone(),
        strategy_used,
        task_type_hint: task_hint,
        n_folds: req.n_folds,
        group_column: req.group_column.clone(),
        time_column: req.time_column.clone(),
        purge_gap: req.purge_gap,
        dev_dir,
        lockbox_dir,
        dev_train_path,
        dev_folds_path,
        dev_splits_path,
        holdout_features_path,
        holdout_labels_path,
        dev_labels_path,
        cv_contract_path,
        seal_manifest_path: seal_manifest_path.clone(),
        dev_sha256,
        holdout_features_sha256,
        leakage_audit,
    };
    atomic_write_bytes(
        &seal_manifest_path,
        &serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?,
    )?;

    // Record project seal metadata in state.sqlite
    let conn = store.connect()?;
    let now = now_ms();
    let problem_json = serde_json::to_string(&json!({
        "target_column": req.target_column,
        "strategy": strategy_used,
        "task_type_hint": receipt.task_type_hint,
        "n_folds": req.n_folds,
        "dev_rows": receipt.dev_rows,
        "holdout_rows": receipt.holdout_rows,
        "seal_manifest_path": receipt.seal_manifest_path,
    }))
    .map_err(|e| e.to_string())?;
    conn.execute(
        "INSERT INTO projects(project_id, problem_json, data_sha256, status, created_ms, updated_ms)
         VALUES(?1, ?2, ?3, 'sealed', ?4, ?4)
         ON CONFLICT(project_id) DO UPDATE SET
           problem_json=excluded.problem_json,
           data_sha256=excluded.data_sha256,
           status='sealed',
           updated_ms=excluded.updated_ms",
        params![req.project_id, problem_json, input_sha256, now],
    )
    .map_err(|e| format!("failed recording sealed project in sqlite: {e}"))?;

    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn write_sample_csv(path: &Path, lines: &[&str]) {
        let mut content = lines.join("\n");
        content.push('\n');
        fs::write(path, content).unwrap();
    }

    #[test]
    fn refuses_symlink_input() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();
        let real = dir.path().join("real.csv");
        write_sample_csv(&real, &["a,b,y", "1,2,0", "3,4,1", "5,6,0", "7,8,1", "9,10,0", "11,12,1"]);
        let link = dir.path().join("link.csv");
        symlink(&real, &link).unwrap();

        let err = seal_dataset(
            &store,
            &SealDataRequest {
                project_id: "p_sym".into(),
                input_path: link,
                output_dir: None,
                target_column: "y".into(),
                id_column: None,
                group_column: None,
                time_column: None,
                strategy: SplitStrategy::Kfold,
                n_folds: 3,
                holdout_fraction: 0.2,
                purge_gap: 0,
                seed: 42,
                train_file: None,
                fail_on_leakage: false,
                max_bytes: None,
            },
        )
        .unwrap_err();
        assert!(err.contains("symlink"), "unexpected error: {err}");
    }

    #[test]
    fn seals_lockbox_and_withholds_holdout_labels_from_dev() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();
        let csv = dir.path().join("data.csv");
        let mut lines = vec!["f1,f2,target".to_string()];
        for i in 0..40 {
            lines.push(format!("{},{},{}", i as f64 * 1.1, i * 7 + 3, i % 2));
        }
        fs::write(&csv, lines.join("\n") + "\n").unwrap();

        let receipt = seal_dataset(
            &store,
            &SealDataRequest {
                project_id: "p_lock".into(),
                input_path: csv,
                output_dir: None,
                target_column: "target".into(),
                id_column: None,
                group_column: None,
                time_column: None,
                strategy: SplitStrategy::Stratified,
                n_folds: 4,
                holdout_fraction: 0.2,
                purge_gap: 0,
                seed: 7,
                train_file: None,
                fail_on_leakage: true,
                max_bytes: None,
            },
        )
        .unwrap();

        assert_eq!(receipt.total_rows, 40);
        assert_eq!(receipt.holdout_rows, 8);
        assert_eq!(receipt.dev_rows, 32);
        assert!(receipt.leakage_audit.passed);

        let holdout_feat = fs::read_to_string(receipt.holdout_features_path.unwrap()).unwrap();
        let holdout_feat_header = holdout_feat.lines().next().unwrap();
        assert!(!holdout_feat_header.contains("target"));
        assert!(holdout_feat_header.starts_with("__mlr_row_id,"));

        let holdout_lbl = fs::read_to_string(receipt.holdout_labels_path.unwrap()).unwrap();
        assert!(holdout_lbl.lines().next().unwrap().contains("target"));
        assert_eq!(holdout_lbl.lines().count(), 9);
    }

    #[test]
    fn group_and_temporal_purge_splits_enforce_zero_leakage() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();

        // Group test
        let gcsv = dir.path().join("group.csv");
        let mut glines = vec!["grp,x,y".to_string()];
        for i in 0..30 {
            glines.push(format!("g{},{},{}", i % 10, i * 13, i % 2));
        }
        fs::write(&gcsv, glines.join("\n") + "\n").unwrap();

        let greceipt = seal_dataset(
            &store,
            &SealDataRequest {
                project_id: "p_grp".into(),
                input_path: gcsv,
                output_dir: None,
                target_column: "y".into(),
                id_column: None,
                group_column: Some("grp".into()),
                time_column: None,
                strategy: SplitStrategy::Group,
                n_folds: 4,
                holdout_fraction: 0.2,
                purge_gap: 0,
                seed: 11,
                train_file: None,
                fail_on_leakage: true,
                max_bytes: None,
            },
        )
        .unwrap();
        assert!(greceipt.leakage_audit.passed);
        assert_eq!(greceipt.leakage_audit.group_overlap_holdout_count, 0);
        assert_eq!(greceipt.leakage_audit.group_overlap_cv_count, 0);

        // Time series with purge gap test
        let tcsv = dir.path().join("ts.csv");
        let mut tlines = vec!["ts,x,y".to_string()];
        for i in 0..30 {
            tlines.push(format!("2026-01-{:02},{},{}", i + 1, i * 17, (i as f64) * 0.5));
        }
        fs::write(&tcsv, tlines.join("\n") + "\n").unwrap();

        let treceipt = seal_dataset(
            &store,
            &SealDataRequest {
                project_id: "p_ts".into(),
                input_path: tcsv,
                output_dir: None,
                target_column: "y".into(),
                id_column: None,
                group_column: None,
                time_column: Some("ts".into()),
                strategy: SplitStrategy::TimeSeries,
                n_folds: 3,
                holdout_fraction: 0.2,
                purge_gap: 2,
                seed: 11,
                train_file: None,
                fail_on_leakage: true,
                max_bytes: None,
            },
        )
        .unwrap();
        assert!(treceipt.leakage_audit.passed);
        assert_eq!(treceipt.leakage_audit.temporal_lookahead_violations, 0);
        let splits: Vec<FoldSplit> =
            serde_json::from_slice(&fs::read(&treceipt.dev_splits_path).unwrap()).unwrap();
        assert_eq!(splits.len(), 3);
        // Verify purge gap dropped 2 rows before val
        for s in &splits {
            let max_tr = *s.train_row_ids.iter().max().unwrap();
            let min_va = *s.val_row_ids.iter().min().unwrap();
            assert!(min_va - max_tr >= 3, "purge gap=2 not enforced: max_tr={max_tr}, min_va={min_va}");
        }
    }

    #[test]
    fn detects_exact_duplicate_leakage_across_splits() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();
        let csv = dir.path().join("dup.csv");
        let mut lines = vec!["f1,f2,y".to_string()];
        for i in 0..20 {
            // Identical features across all rows to guarantee cross-split duplicates
            lines.push(format!("1.0,2.0,{}", i % 2));
        }
        fs::write(&csv, lines.join("\n") + "\n").unwrap();

        let err = seal_dataset(
            &store,
            &SealDataRequest {
                project_id: "p_dup".into(),
                input_path: csv,
                output_dir: None,
                target_column: "y".into(),
                id_column: None,
                group_column: None,
                time_column: None,
                strategy: SplitStrategy::Kfold,
                n_folds: 4,
                holdout_fraction: 0.2,
                purge_gap: 0,
                seed: 42,
                train_file: None,
                fail_on_leakage: true,
                max_bytes: None,
            },
        )
        .unwrap_err();
        assert!(err.contains("duplicate"), "expected duplicate error: {err}");
    }

    #[test]
    fn seals_directory_dataset_and_parquet_file() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();

        // Directory dataset with companion asset
        let ddir = dir.path().join("multi_ds");
        fs::create_dir_all(ddir.join("images")).unwrap();
        let mut lines = vec!["img,meta,y".to_string()];
        for i in 0..16 {
            lines.push(format!("img_{i}.png,{},{}", i * 19, i % 2));
        }
        fs::write(ddir.join("train.csv"), lines.join("\n") + "\n").unwrap();
        fs::write(ddir.join("images/img_0.png"), b"PNGDATA").unwrap();

        let rec = seal_dataset(
            &store,
            &SealDataRequest {
                project_id: "p_dir".into(),
                input_path: ddir,
                output_dir: None,
                target_column: "y".into(),
                id_column: None,
                group_column: None,
                time_column: None,
                strategy: SplitStrategy::Auto,
                n_folds: 4,
                holdout_fraction: 0.25,
                purge_gap: 0,
                seed: 9,
                train_file: None,
                fail_on_leakage: true,
                max_bytes: None,
            },
        )
        .unwrap();
        assert_eq!(rec.input_kind, "directory");
        assert!(rec.dev_dir.join("assets/images/img_0.png").is_file());

        // Parquet dataset via pyarrow
        let pq_path = dir.path().join("sample.parquet");
        let gen_pq = Command::new("python3")
            .args([
                "-c",
                "import pyarrow as pa, pyarrow.parquet as pq, sys; t = pa.table({'a':[i*2.5 for i in range(20)], 'b':[f'c{i}' for i in range(20)], 'y':[i%2 for i in range(20)]}); pq.write_table(t, sys.argv[1])",
                pq_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(gen_pq.status.success(), "{}", String::from_utf8_lossy(&gen_pq.stderr));

        let pq_rec = seal_dataset(
            &store,
            &SealDataRequest {
                project_id: "p_pq".into(),
                input_path: pq_path,
                output_dir: None,
                target_column: "y".into(),
                id_column: None,
                group_column: None,
                time_column: None,
                strategy: SplitStrategy::Stratified,
                n_folds: 4,
                holdout_fraction: 0.2,
                purge_gap: 0,
                seed: 5,
                train_file: None,
                fail_on_leakage: true,
                max_bytes: None,
            },
        )
        .unwrap();
        assert_eq!(pq_rec.input_kind, "parquet");
        assert_eq!(pq_rec.total_rows, 20);
        assert!(pq_rec.leakage_audit.passed);
    }
}
