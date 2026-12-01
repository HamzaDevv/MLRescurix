use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs,
    io::Read,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tempfile::TempDir;

use crate::{
    data_sealer::StreamingCsvReader,
    db::{now_ms, sha256_hex, StateStore},
    Result,
};

const MAX_EVAL_FILE_BYTES: u64 = 256 * 1024 * 1024;
const EPSILON: f64 = 1e-15;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    Accuracy,
    BalancedAccuracy,
    F1,
    F1Macro,
    Mcc,
    RocAuc,
    PrAuc,
    LogLoss,
    MulticlassLogLoss,
    Rmse,
    Mae,
    Rmsle,
    Smape,
    R2,
    Qwk,
    Spearman,
    Custom,
}

impl MetricKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "accuracy" | "acc" => Ok(Self::Accuracy),
            "balanced_accuracy" | "balanced_acc" => Ok(Self::BalancedAccuracy),
            "f1" | "f1_binary" => Ok(Self::F1),
            "f1_macro" | "macro_f1" => Ok(Self::F1Macro),
            "mcc" | "matthews_corrcoef" => Ok(Self::Mcc),
            "roc_auc" | "auc" => Ok(Self::RocAuc),
            "pr_auc" | "average_precision" | "ap" => Ok(Self::PrAuc),
            "log_loss" | "logloss" | "bce" => Ok(Self::LogLoss),
            "multiclass_log_loss" | "mlogloss" | "cross_entropy" => Ok(Self::MulticlassLogLoss),
            "rmse" => Ok(Self::Rmse),
            "mae" => Ok(Self::Mae),
            "rmsle" => Ok(Self::Rmsle),
            "smape" => Ok(Self::Smape),
            "r2" | "r2_score" => Ok(Self::R2),
            "qwk" | "cohen_kappa_quadratic" => Ok(Self::Qwk),
            "spearman" | "spearmanr" => Ok(Self::Spearman),
            "custom" => Ok(Self::Custom),
            other => Err(format!("unsupported evaluation metric: {other}")),
        }
    }

    pub fn higher_is_better(&self) -> bool {
        !matches!(
            self,
            Self::LogLoss
                | Self::MulticlassLogLoss
                | Self::Rmse
                | Self::Mae
                | Self::Rmsle
                | Self::Smape
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluateRequest {
    pub project_id: String,
    pub candidate_id: String,
    #[serde(default = "default_split_kind")]
    pub split_kind: String,
    pub metric_name: String,
    pub labels_path: PathBuf,
    pub predictions_path: PathBuf,
    #[serde(default)]
    pub train_predictions_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_metric_path: Option<PathBuf>,
    #[serde(default)]
    pub positive_label: Option<String>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub higher_is_better: Option<bool>,
    #[serde(default)]
    pub latency_ms: Option<i64>,
    #[serde(default)]
    pub peak_rss_bytes: Option<i64>,
}

fn default_split_kind() -> String {
    "oof".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldScore {
    pub fold: i64,
    pub n_rows: usize,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReceipt {
    pub eval_id: String,
    pub project_id: String,
    pub candidate_id: String,
    pub split_kind: String,
    pub metric_name: String,
    pub higher_is_better: bool,
    pub score: f64,
    pub fold_scores: Vec<FoldScore>,
    pub fold_mean: Option<f64>,
    pub fold_std: Option<f64>,
    pub fold_min: Option<f64>,
    pub fold_max: Option<f64>,
    pub train_score: Option<f64>,
    pub train_val_gap: Option<f64>,
    pub n_rows: usize,
    pub predictions_sha256: String,
}

#[derive(Debug, Clone)]
struct LabelRow {
    row_id: u64,
    fold: Option<i64>,
    target: String,
}

#[derive(Debug, Clone)]
enum PredValue {
    ScalarText(String),
    ProbVector(Vec<f64>),
}

#[derive(Debug, Clone)]
struct PredBatch {
    prob_classes: Vec<String>,
    rows: HashMap<u64, PredValue>,
    sha256: String,
}

fn open_regular_file(path: &Path) -> Result<fs::File> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlink file: {}", path.display()));
    }
    if !meta.is_file() {
        return Err(format!("expected regular file: {}", path.display()));
    }
    if meta.len() == 0 || meta.len() > MAX_EVAL_FILE_BYTES {
        return Err(format!(
            "file {} size {} outside bounds (1..={MAX_EVAL_FILE_BYTES})",
            path.display(),
            meta.len()
        ));
    }
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| format!("failed opening {}: {e}", path.display()))
}

fn load_labels_csv(path: &Path) -> Result<Vec<LabelRow>> {
    let file = open_regular_file(path)?;
    let mut reader = StreamingCsvReader::new(file);
    let header = reader.read_record()?.ok_or("empty labels CSV")?;
    let id_idx = header
        .iter()
        .position(|c| c == "__mlr_row_id")
        .ok_or("labels CSV missing '__mlr_row_id' column")?;
    let fold_idx = header.iter().position(|c| c == "fold");
    let target_idx = header
        .iter()
        .position(|c| c != "__mlr_row_id" && c != "fold")
        .ok_or("labels CSV missing target column")?;

    let mut out = Vec::new();
    let mut seen_ids = HashSet::new();
    while let Some(rec) = reader.read_record()? {
        if rec.len() != header.len() {
            return Err("labels CSV row field count mismatch".into());
        }
        let row_id: u64 = rec[id_idx]
            .trim()
            .parse()
            .map_err(|_| "invalid '__mlr_row_id' in labels CSV")?;
        if !seen_ids.insert(row_id) {
            return Err(format!("duplicate '__mlr_row_id' {row_id} in labels CSV"));
        }
        let fold = fold_idx
            .map(|fi| {
                rec[fi]
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| "invalid 'fold' value in labels CSV".to_string())
            })
            .transpose()?;
        let target = rec[target_idx].trim().to_string();
        if target.is_empty() {
            return Err(format!("empty target label at row_id {row_id}"));
        }
        out.push(LabelRow {
            row_id,
            fold,
            target,
        });
    }
    if out.is_empty() {
        return Err("labels CSV contains zero rows".into());
    }
    Ok(out)
}

fn load_predictions(path: &Path) -> Result<PredBatch> {
    let mut file = open_regular_file(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    let sha256 = sha256_hex(&bytes);

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    if ext == "json" {
        let val: Value =
            serde_json::from_slice(&bytes).map_err(|e| format!("invalid predictions JSON: {e}"))?;
        let arr = if let Some(a) = val.as_array() {
            a
        } else if let Some(a) = val.get("predictions").and_then(|v| v.as_array()) {
            a
        } else {
            return Err("predictions JSON must be an array or {\"predictions\": [...]}".into());
        };
        let mut rows = HashMap::new();
        let mut prob_classes = Vec::new();
        for item in arr {
            let obj = item
                .as_object()
                .ok_or("each JSON prediction entry must be an object")?;
            let row_id = obj
                .get("__mlr_row_id")
                .or_else(|| obj.get("row_id"))
                .or_else(|| obj.get("id"))
                .and_then(|v| v.as_u64())
                .ok_or("JSON prediction entry missing integer __mlr_row_id")?;
            if rows.contains_key(&row_id) {
                return Err(format!("duplicate __mlr_row_id {row_id} in predictions"));
            }
            if let Some(probs) = obj.get("probs").and_then(|v| v.as_array()) {
                let vec: Vec<f64> = probs
                    .iter()
                    .map(|x| {
                        let f = x.as_f64().ok_or("non-numeric probability in JSON")?;
                        if !f.is_finite() {
                            return Err("non-finite probability in JSON".into());
                        }
                        Ok(f)
                    })
                    .collect::<Result<_>>()?;
                if prob_classes.is_empty() {
                    if let Some(cls) = obj.get("classes").and_then(|v| v.as_array()) {
                        prob_classes = cls
                            .iter()
                            .filter_map(|c| c.as_str().map(str::to_string))
                            .collect();
                    } else {
                        prob_classes = (0..vec.len()).map(|i| i.to_string()).collect();
                    }
                }
                rows.insert(row_id, PredValue::ProbVector(vec));
            } else {
                let p = obj
                    .get("prediction")
                    .or_else(|| obj.get("pred"))
                    .or_else(|| obj.get("y_pred"))
                    .ok_or("JSON prediction entry missing prediction/pred/y_pred")?;
                let txt = if let Some(f) = p.as_f64() {
                    if !f.is_finite() {
                        return Err("non-finite prediction in JSON".into());
                    }
                    f.to_string()
                } else if let Some(s) = p.as_str() {
                    s.trim().to_string()
                } else if let Some(b) = p.as_bool() {
                    if b { "1".into() } else { "0".into() }
                } else {
                    return Err("unsupported JSON prediction value type".into());
                };
                rows.insert(row_id, PredValue::ScalarText(txt));
            }
        }
        return Ok(PredBatch {
            prob_classes,
            rows,
            sha256,
        });
    }

    // CSV predictions
    let mut reader = StreamingCsvReader::new(&bytes[..]);
    let header = reader.read_record()?.ok_or("empty predictions CSV")?;
    let id_idx = header
        .iter()
        .position(|c| c == "__mlr_row_id")
        .or_else(|| header.iter().position(|c| c == "row_id"))
        .or_else(|| header.iter().position(|c| c == "id"))
        .ok_or("predictions CSV missing '__mlr_row_id' (or row_id/id) column")?;
    let fold_idx = header.iter().position(|c| c == "fold");
    let pred_cols: Vec<(usize, String)> = header
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != id_idx && Some(*i) != fold_idx)
        .map(|(i, c)| (i, c.clone()))
        .collect();
    if pred_cols.is_empty() {
        return Err("predictions CSV has no prediction column(s)".into());
    }

    let is_multiclass = pred_cols.len() > 1;
    let prob_classes: Vec<String> = if is_multiclass {
        pred_cols
            .iter()
            .map(|(_, c)| {
                c.strip_prefix("prob_")
                    .or_else(|| c.strip_prefix("p_"))
                    .or_else(|| c.strip_prefix("class_"))
                    .unwrap_or(c)
                    .to_string()
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut rows = HashMap::new();
    while let Some(rec) = reader.read_record()? {
        if rec.len() != header.len() {
            return Err("predictions CSV row field count mismatch".into());
        }
        let row_id: u64 = rec[id_idx]
            .trim()
            .parse()
            .map_err(|_| "invalid '__mlr_row_id' in predictions CSV")?;
        if rows.contains_key(&row_id) {
            return Err(format!("duplicate '__mlr_row_id' {row_id} in predictions CSV"));
        }
        if is_multiclass {
            let mut vec = Vec::with_capacity(pred_cols.len());
            for &(ci, _) in &pred_cols {
                let v: f64 = rec[ci]
                    .trim()
                    .parse()
                    .map_err(|_| "non-numeric probability in multiclass predictions CSV")?;
                if !v.is_finite() {
                    return Err("non-finite probability in predictions CSV".into());
                }
                vec.push(v);
            }
            rows.insert(row_id, PredValue::ProbVector(vec));
        } else {
            let val = rec[pred_cols[0].0].trim().to_string();
            if val.is_empty() {
                return Err(format!("empty prediction at row_id {row_id}"));
            }
            if let Ok(f) = val.parse::<f64>() {
                if !f.is_finite() {
                    return Err(format!("non-finite prediction at row_id {row_id}"));
                }
            }
            rows.insert(row_id, PredValue::ScalarText(val));
        }
    }
    Ok(PredBatch {
        prob_classes,
        rows,
        sha256,
    })
}

fn parse_float(s: &str, ctx: &str) -> Result<f64> {
    let v: f64 = s
        .trim()
        .parse()
        .map_err(|_| format!("expected numeric {ctx}, got '{s}'"))?;
    if !v.is_finite() {
        return Err(format!("non-finite {ctx}: {s}"));
    }
    Ok(v)
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut indexed: Vec<(f64, usize)> = values.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
    indexed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut ranks = vec![0.0; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && indexed[j].0 == indexed[i].0 {
            j += 1;
        }
        let avg_rank = ((i + 1 + j) as f64) / 2.0; // 1-based average rank
        for k in i..j {
            ranks[indexed[k].1] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn infer_positive_label(y_true: &[&str], explicit: Option<&str>) -> Result<String> {
    if let Some(pos) = explicit {
        return Ok(pos.to_string());
    }
    let mut uniq: BTreeSet<&str> = BTreeSet::new();
    for &y in y_true {
        uniq.insert(y);
    }
    if uniq.contains("1") {
        return Ok("1".into());
    }
    if uniq.contains("1.0") {
        return Ok("1.0".into());
    }
    if uniq.contains("true") {
        return Ok("true".into());
    }
    if uniq.contains("True") {
        return Ok("True".into());
    }
    if uniq.len() == 2 {
        return Ok(uniq.into_iter().last().unwrap().to_string());
    }
    if uniq.len() == 1 {
        return Ok(uniq.into_iter().next().unwrap().to_string());
    }
    Err("binary metric requires 2 classes or explicit positive_label".into())
}

fn resolve_predicted_class(
    pred: &PredValue,
    prob_classes: &[String],
    pos_label: Option<&str>,
    threshold: f64,
) -> Result<String> {
    match pred {
        PredValue::ProbVector(vec) => {
            if vec.is_empty() {
                return Err("empty probability vector".into());
            }
            let (best_i, _) = vec
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            prob_classes
                .get(best_i)
                .cloned()
                .ok_or_else(|| "probability vector length exceeds class columns".into())
        }
        PredValue::ScalarText(s) => {
            if let Some(pos) = pos_label {
                if s == pos {
                    return Ok(pos.to_string());
                }
                if let Ok(p) = s.parse::<f64>() {
                    if p.is_finite() && (0.0..=1.0).contains(&p) {
                        // Treat as probability when non-integer or thresholded binary score
                        if s.contains('.') || (p > 0.0 && p < 1.0) {
                            return Ok(if p >= threshold {
                                pos.to_string()
                            } else {
                                "__neg__".to_string()
                            });
                        }
                    }
                }
            }
            Ok(s.clone())
        }
    }
}

fn compute_roc_auc_binary(y_bin: &[u8], scores: &[f64]) -> Result<f64> {
    let n_pos = y_bin.iter().filter(|&&y| y == 1).count();
    let n_neg = y_bin.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Err("roc_auc requires at least one positive and one negative sample".into());
    }
    let ranks = average_ranks(scores);
    let sum_pos_ranks: f64 = ranks
        .iter()
        .zip(y_bin.iter())
        .filter(|(_, y)| **y == 1)
        .map(|(r, _)| *r)
        .sum();
    let np = n_pos as f64;
    let nn = n_neg as f64;
    Ok((sum_pos_ranks - np * (np + 1.0) / 2.0) / (np * nn))
}

fn compute_pr_auc_binary(y_bin: &[u8], scores: &[f64]) -> Result<f64> {
    let n_pos = y_bin.iter().filter(|&&y| y == 1).count();
    if n_pos == 0 {
        return Err("pr_auc requires at least one positive sample".into());
    }
    let mut pairs: Vec<(f64, u8)> = scores.iter().copied().zip(y_bin.iter().copied()).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut prev_recall = 0.0;
    let mut ap = 0.0;
    let mut i = 0usize;
    while i < pairs.len() {
        let s = pairs[i].0;
        while i < pairs.len() && pairs[i].0 == s {
            if pairs[i].1 == 1 {
                tp += 1;
            } else {
                fp += 1;
            }
            i += 1;
        }
        let recall = (tp as f64) / (n_pos as f64);
        let precision = (tp as f64) / ((tp + fp) as f64);
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
    }
    Ok(ap)
}

fn compute_builtin_metric(
    metric: MetricKind,
    y_true: &[&str],
    y_pred: &[&PredValue],
    prob_classes: &[String],
    positive_label: Option<&str>,
    threshold: f64,
) -> Result<f64> {
    let n = y_true.len();
    if n == 0 || y_pred.len() != n {
        return Err("empty or misaligned evaluation slice".into());
    }

    match metric {
        MetricKind::Rmse => {
            let mut sum_sq = 0.0;
            for (&yt, yp) in y_true.iter().zip(y_pred.iter()) {
                let y = parse_float(yt, "target")?;
                let PredValue::ScalarText(ps) = yp else {
                    return Err("rmse expects scalar predictions".into());
                };
                let p = parse_float(ps, "prediction")?;
                let d = y - p;
                sum_sq += d * d;
            }
            Ok((sum_sq / (n as f64)).sqrt())
        }
        MetricKind::Mae => {
            let mut sum_abs = 0.0;
            for (&yt, yp) in y_true.iter().zip(y_pred.iter()) {
                let y = parse_float(yt, "target")?;
                let PredValue::ScalarText(ps) = yp else {
                    return Err("mae expects scalar predictions".into());
                };
                let p = parse_float(ps, "prediction")?;
                sum_abs += (y - p).abs();
            }
            Ok(sum_abs / (n as f64))
        }
        MetricKind::Rmsle => {
            let mut sum_sq = 0.0;
            for (&yt, yp) in y_true.iter().zip(y_pred.iter()) {
                let y = parse_float(yt, "target")?;
                if y < 0.0 {
                    return Err("rmsle requires non-negative target values".into());
                }
                let PredValue::ScalarText(ps) = yp else {
                    return Err("rmsle expects scalar predictions".into());
                };
                let p = parse_float(ps, "prediction")?.max(0.0);
                let d = (1.0 + p).ln() - (1.0 + y).ln();
                sum_sq += d * d;
            }
            Ok((sum_sq / (n as f64)).sqrt())
        }
        MetricKind::Smape => {
            let mut sum = 0.0;
            for (&yt, yp) in y_true.iter().zip(y_pred.iter()) {
                let y = parse_float(yt, "target")?;
                let PredValue::ScalarText(ps) = yp else {
                    return Err("smape expects scalar predictions".into());
                };
                let p = parse_float(ps, "prediction")?;
                let denom = y.abs() + p.abs();
                if denom > 0.0 {
                    sum += 200.0 * (y - p).abs() / denom;
                }
            }
            Ok(sum / (n as f64))
        }
        MetricKind::R2 => {
            let mut ys = Vec::with_capacity(n);
            let mut ps = Vec::with_capacity(n);
            for (&yt, yp) in y_true.iter().zip(y_pred.iter()) {
                ys.push(parse_float(yt, "target")?);
                let PredValue::ScalarText(s) = yp else {
                    return Err("r2 expects scalar predictions".into());
                };
                ps.push(parse_float(s, "prediction")?);
            }
            let mean_y = ys.iter().sum::<f64>() / (n as f64);
            let ss_res: f64 = ys.iter().zip(ps.iter()).map(|(y, p)| (y - p).powi(2)).sum();
            let ss_tot: f64 = ys.iter().map(|y| (y - mean_y).powi(2)).sum();
            if ss_tot == 0.0 {
                Ok(if ss_res == 0.0 { 1.0 } else { 0.0 })
            } else {
                Ok(1.0 - ss_res / ss_tot)
            }
        }
        MetricKind::Spearman => {
            let mut ys = Vec::with_capacity(n);
            let mut ps = Vec::with_capacity(n);
            for (&yt, yp) in y_true.iter().zip(y_pred.iter()) {
                ys.push(parse_float(yt, "target")?);
                let PredValue::ScalarText(s) = yp else {
                    return Err("spearman expects scalar predictions".into());
                };
                ps.push(parse_float(s, "prediction")?);
            }
            let ry = average_ranks(&ys);
            let rp = average_ranks(&ps);
            let mean_ry = ry.iter().sum::<f64>() / (n as f64);
            let mean_rp = rp.iter().sum::<f64>() / (n as f64);
            let mut num = 0.0;
            let mut dy2 = 0.0;
            let mut dp2 = 0.0;
            for i in 0..n {
                let ay = ry[i] - mean_ry;
                let ap = rp[i] - mean_rp;
                num += ay * ap;
                dy2 += ay * ay;
                dp2 += ap * ap;
            }
            let denom = (dy2 * dp2).sqrt();
            Ok(if denom == 0.0 { 0.0 } else { num / denom })
        }
        MetricKind::Accuracy => {
            let uniq: BTreeSet<&str> = y_true.iter().copied().collect();
            let pos = if uniq.len() <= 2 {
                Some(infer_positive_label(y_true, positive_label)?)
            } else {
                None
            };
            let mut correct = 0usize;
            for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
                let pred_cls =
                    resolve_predicted_class(yp, prob_classes, pos.as_deref(), threshold)?;
                let matched = if let Some(ref p) = pos {
                    if yt == p {
                        pred_cls == *p
                    } else {
                        pred_cls != *p
                    }
                } else {
                    pred_cls == yt
                };
                if matched {
                    correct += 1;
                }
            }
            Ok((correct as f64) / (n as f64))
        }
        MetricKind::BalancedAccuracy => {
            let classes: BTreeSet<&str> = y_true.iter().copied().collect();
            let pos = if classes.len() <= 2 {
                Some(infer_positive_label(y_true, positive_label)?)
            } else {
                None
            };
            let mut tot_by_cls: HashMap<&str, usize> = HashMap::new();
            let mut hit_by_cls: HashMap<&str, usize> = HashMap::new();
            for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
                *tot_by_cls.entry(yt).or_insert(0) += 1;
                let pred_cls =
                    resolve_predicted_class(yp, prob_classes, pos.as_deref(), threshold)?;
                let matched = if let Some(ref p) = pos {
                    if yt == p {
                        pred_cls == *p
                    } else {
                        pred_cls != *p
                    }
                } else {
                    pred_cls == yt
                };
                if matched {
                    *hit_by_cls.entry(yt).or_insert(0) += 1;
                }
            }
            let mut recall_sum = 0.0;
            for c in &classes {
                let tot = tot_by_cls[c] as f64;
                let hit = *hit_by_cls.get(c).unwrap_or(&0) as f64;
                recall_sum += hit / tot;
            }
            Ok(recall_sum / (classes.len() as f64))
        }
        MetricKind::F1 => {
            let pos = infer_positive_label(y_true, positive_label)?;
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut fn_ = 0usize;
            for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
                let pred_cls = resolve_predicted_class(yp, prob_classes, Some(&pos), threshold)?;
                let yt_pos = yt == pos;
                let yp_pos = pred_cls == pos;
                match (yt_pos, yp_pos) {
                    (true, true) => tp += 1,
                    (false, true) => fp += 1,
                    (true, false) => fn_ += 1,
                    (false, false) => {}
                }
            }
            let denom = 2 * tp + fp + fn_;
            Ok(if denom == 0 {
                0.0
            } else {
                (2 * tp) as f64 / (denom as f64)
            })
        }
        MetricKind::F1Macro => {
            let mut pred_labels = Vec::with_capacity(n);
            let uniq: BTreeSet<&str> = y_true.iter().copied().collect();
            let pos = if uniq.len() <= 2 {
                Some(infer_positive_label(y_true, positive_label)?)
            } else {
                None
            };
            let neg_fallback = if let Some(ref p) = pos {
                uniq.iter().find(|&&c| c != p.as_str()).copied().unwrap_or("__neg__")
            } else {
                "__neg__"
            };
            let mut all_classes: BTreeSet<String> = y_true.iter().map(|s| (*s).to_string()).collect();
            for &yp in y_pred {
                let mut pc = resolve_predicted_class(yp, prob_classes, pos.as_deref(), threshold)?;
                if pc == "__neg__" {
                    pc = neg_fallback.to_string();
                }
                all_classes.insert(pc.clone());
                pred_labels.push(pc);
            }
            let mut sum_f1 = 0.0;
            for cls in &all_classes {
                let mut tp = 0usize;
                let mut fp = 0usize;
                let mut fn_ = 0usize;
                for (&yt, yp) in y_true.iter().zip(pred_labels.iter()) {
                    match (yt == cls, yp == cls) {
                        (true, true) => tp += 1,
                        (false, true) => fp += 1,
                        (true, false) => fn_ += 1,
                        (false, false) => {}
                    }
                }
                let denom = 2 * tp + fp + fn_;
                if denom > 0 {
                    sum_f1 += (2 * tp) as f64 / (denom as f64);
                }
            }
            Ok(sum_f1 / (all_classes.len() as f64))
        }
        MetricKind::Mcc => {
            let uniq: BTreeSet<&str> = y_true.iter().copied().collect();
            let pos = if uniq.len() <= 2 {
                Some(infer_positive_label(y_true, positive_label)?)
            } else {
                None
            };
            let neg_fallback = if let Some(ref p) = pos {
                uniq.iter().find(|&&c| c != p.as_str()).copied().unwrap_or("__neg__")
            } else {
                "__neg__"
            };
            let mut classes: BTreeSet<String> = y_true.iter().map(|s| (*s).to_string()).collect();
            let mut preds = Vec::with_capacity(n);
            for &yp in y_pred {
                let mut pc = resolve_predicted_class(yp, prob_classes, pos.as_deref(), threshold)?;
                if pc == "__neg__" {
                    pc = neg_fallback.to_string();
                }
                classes.insert(pc.clone());
                preds.push(pc);
            }
            let cls_vec: Vec<String> = classes.into_iter().collect();
            let idx_map: HashMap<&str, usize> =
                cls_vec.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
            let k = cls_vec.len();
            let mut cm = vec![vec![0.0f64; k]; k];
            for (&yt, yp) in y_true.iter().zip(preds.iter()) {
                cm[idx_map[yt]][idx_map[yp.as_str()]] += 1.0;
            }
            let s = n as f64;
            let c: f64 = (0..k).map(|i| cm[i][i]).sum();
            let t_k: Vec<f64> = (0..k).map(|i| cm[i].iter().sum()).collect();
            let p_k: Vec<f64> = (0..k).map(|j| (0..k).map(|i| cm[i][j]).sum()).collect();
            let sum_pk_tk: f64 = (0..k).map(|i| p_k[i] * t_k[i]).sum();
            let sum_pk2: f64 = p_k.iter().map(|v| v * v).sum();
            let sum_tk2: f64 = t_k.iter().map(|v| v * v).sum();
            let denom = ((s * s - sum_pk2) * (s * s - sum_tk2)).sqrt();
            Ok(if denom == 0.0 {
                0.0
            } else {
                (c * s - sum_pk_tk) / denom
            })
        }
        MetricKind::RocAuc => {
            if !prob_classes.is_empty() && prob_classes.len() > 2 {
                // Macro One-vs-Rest ROC AUC
                let mut classes_present = Vec::new();
                for (ci, cls) in prob_classes.iter().enumerate() {
                    let y_bin: Vec<u8> = y_true.iter().map(|&y| u8::from(y == cls)).collect();
                    if y_bin.contains(&1) && y_bin.contains(&0) {
                        let scores: Vec<f64> = y_pred
                            .iter()
                            .map(|yp| match yp {
                                PredValue::ProbVector(v) => Ok(v[ci]),
                                _ => Err("multiclass roc_auc requires probability vector".into()),
                            })
                            .collect::<Result<_>>()?;
                        classes_present.push(compute_roc_auc_binary(&y_bin, &scores)?);
                    }
                }
                if classes_present.is_empty() {
                    return Err("multiclass roc_auc had no valid binary class splits".into());
                }
                return Ok(classes_present.iter().sum::<f64>() / (classes_present.len() as f64));
            }
            let pos = infer_positive_label(y_true, positive_label)?;
            let y_bin: Vec<u8> = y_true.iter().map(|&y| u8::from(y == pos)).collect();
            let scores: Vec<f64> = y_pred
                .iter()
                .map(|yp| match yp {
                    PredValue::ScalarText(s) => parse_float(s, "probability/score"),
                    PredValue::ProbVector(v) => {
                        let idx = prob_classes.iter().position(|c| c == &pos).unwrap_or(1.min(v.len() - 1));
                        Ok(v[idx])
                    }
                })
                .collect::<Result<_>>()?;
            compute_roc_auc_binary(&y_bin, &scores)
        }
        MetricKind::PrAuc => {
            let pos = infer_positive_label(y_true, positive_label)?;
            let y_bin: Vec<u8> = y_true.iter().map(|&y| u8::from(y == pos)).collect();
            let scores: Vec<f64> = y_pred
                .iter()
                .map(|yp| match yp {
                    PredValue::ScalarText(s) => parse_float(s, "probability/score"),
                    PredValue::ProbVector(v) => {
                        let idx = prob_classes.iter().position(|c| c == &pos).unwrap_or(1.min(v.len() - 1));
                        Ok(v[idx])
                    }
                })
                .collect::<Result<_>>()?;
            compute_pr_auc_binary(&y_bin, &scores)
        }
        MetricKind::LogLoss => {
            let pos = infer_positive_label(y_true, positive_label)?;
            let mut loss_sum = 0.0;
            for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
                let p = match yp {
                    PredValue::ScalarText(s) => parse_float(s, "probability")?,
                    PredValue::ProbVector(v) => {
                        let idx = prob_classes.iter().position(|c| c == &pos).unwrap_or(1.min(v.len() - 1));
                        v[idx]
                    }
                };
                if !(0.0..=1.0).contains(&p) {
                    return Err(format!("log_loss probability {p} outside [0, 1]"));
                }
                let pc = p.clamp(EPSILON, 1.0 - EPSILON);
                let y = if yt == pos { 1.0 } else { 0.0 };
                loss_sum += -(y * pc.ln() + (1.0 - y) * (1.0 - pc).ln());
            }
            Ok(loss_sum / (n as f64))
        }
        MetricKind::MulticlassLogLoss => {
            if prob_classes.is_empty() {
                // Binary fallback
                return compute_builtin_metric(
                    MetricKind::LogLoss,
                    y_true,
                    y_pred,
                    prob_classes,
                    positive_label,
                    threshold,
                );
            }
            let cls_map: HashMap<&str, usize> = prob_classes
                .iter()
                .enumerate()
                .map(|(i, c)| (c.as_str(), i))
                .collect();
            let mut loss_sum = 0.0;
            for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
                let PredValue::ProbVector(vec) = yp else {
                    return Err("multiclass_log_loss requires probability vector columns".into());
                };
                let ci = *cls_map
                    .get(yt)
                    .ok_or_else(|| format!("true label '{yt}' missing from probability columns"))?;
                if vec.iter().any(|&v| v < 0.0 || !v.is_finite()) {
                    return Err("negative or non-finite probability in multiclass_log_loss".into());
                }
                let row_sum: f64 = vec.iter().sum();
                if row_sum <= 0.0 {
                    return Err("zero probability row sum in multiclass_log_loss".into());
                }
                let p = (vec[ci] / row_sum).clamp(EPSILON, 1.0 - EPSILON);
                loss_sum += -p.ln();
            }
            Ok(loss_sum / (n as f64))
        }
        MetricKind::Qwk => {
            let mut ys = Vec::with_capacity(n);
            let mut ps = Vec::with_capacity(n);
            let mut min_c = i64::MAX;
            let mut max_c = i64::MIN;
            for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
                let yi = parse_float(yt, "ordinal target")?.round() as i64;
                let pi = match yp {
                    PredValue::ScalarText(s) => parse_float(s, "ordinal prediction")?.round() as i64,
                    PredValue::ProbVector(v) => {
                        let best_i = v
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(i, _)| i)
                            .unwrap_or(0);
                        prob_classes
                            .get(best_i)
                            .and_then(|c| c.parse::<i64>().ok())
                            .unwrap_or(best_i as i64)
                    }
                };
                min_c = min_c.min(yi).min(pi);
                max_c = max_c.max(yi).max(pi);
                ys.push(yi);
                ps.push(pi);
            }
            let k = (max_c - min_c + 1) as usize;
            if k <= 1 {
                return Ok(1.0);
            }
            let mut o = vec![vec![0.0f64; k]; k];
            let mut hist_y = vec![0.0f64; k];
            let mut hist_p = vec![0.0f64; k];
            for (yi, pi) in ys.into_iter().zip(ps.into_iter()) {
                let a = (yi - min_c) as usize;
                let b = (pi - min_c) as usize;
                o[a][b] += 1.0;
                hist_y[a] += 1.0;
                hist_p[b] += 1.0;
            }
            let nf = n as f64;
            let km1 = (k - 1) as f64;
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..k {
                for j in 0..k {
                    let w = (((i as f64) - (j as f64)) / km1).powi(2);
                    let e = hist_y[i] * hist_p[j] / nf;
                    num += w * o[i][j];
                    den += w * e;
                }
            }
            Ok(if den == 0.0 { 1.0 } else { 1.0 - num / den })
        }
        MetricKind::Custom => Err("custom metric must use isolated Python evaluator".into()),
    }
}

fn evaluate_custom_python_metric(
    metric_script: &Path,
    y_true: &[&str],
    y_pred: &[&PredValue],
) -> Result<f64> {
    let meta = fs::symlink_metadata(metric_script)
        .map_err(|e| format!("cannot stat custom metric {}: {e}", metric_script.display()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err("custom metric script must be a regular non-symlink file".into());
    }
    let abs_script = fs::canonicalize(metric_script).map_err(|e| e.to_string())?;
    let work_dir = TempDir::new().map_err(|e| e.to_string())?;
    let data_path = work_dir.path().join("eval_payload.json");

    let yt_json: Vec<Value> = y_true
        .iter()
        .map(|s| {
            s.parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map(|f| json!(f))
                .unwrap_or_else(|| json!(s))
        })
        .collect();
    let yp_json: Vec<Value> = y_pred
        .iter()
        .map(|vp| match vp {
            PredValue::ScalarText(s) => s
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map(|f| json!(f))
                .unwrap_or_else(|| json!(s)),
            PredValue::ProbVector(v) => json!(v),
        })
        .collect();

    fs::write(
        &data_path,
        serde_json::to_vec(&json!({ "y_true": yt_json, "y_pred": yp_json }))
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let runner = r#"
import importlib.util, json, math, sys
spec = importlib.util.spec_from_file_location("mlr_custom_metric", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = getattr(mod, "score", None) or getattr(mod, "compute_metric", None) or getattr(mod, "metric", None)
if fn is None:
    raise RuntimeError("custom metric script must define score(y_true, y_pred)")
payload = json.load(open(sys.argv[2], "r", encoding="utf-8"))
val = float(fn(payload["y_true"], payload["y_pred"]))
if not math.isfinite(val):
    raise RuntimeError("custom metric returned non-finite value")
print(json.dumps({"score": val}))
"#;
    let path_env = std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin:/usr/local/bin".into());
    let mut cmd = Command::new("python3");
    cmd.env_clear()
        .env("PATH", path_env)
        .current_dir(work_dir.path())
        .args([
            "-I",
            "-c",
            runner,
            &abs_script.to_string_lossy(),
            &data_path.to_string_lossy(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let out = cmd
        .output()
        .map_err(|e| format!("failed spawning custom metric evaluator: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "custom metric execution failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let val: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid custom metric output JSON: {e}"))?;
    val.get("score")
        .and_then(|v| v.as_f64())
        .filter(|f| f.is_finite())
        .ok_or_else(|| "custom metric output missing finite 'score'".into())
}

fn score_slice(
    metric: MetricKind,
    custom_metric_path: Option<&Path>,
    y_true: &[&str],
    y_pred: &[&PredValue],
    prob_classes: &[String],
    positive_label: Option<&str>,
    threshold: f64,
) -> Result<f64> {
    if metric == MetricKind::Custom {
        let p = custom_metric_path.ok_or("custom metric requires --custom-metric path")?;
        evaluate_custom_python_metric(p, y_true, y_pred)
    } else {
        compute_builtin_metric(
            metric,
            y_true,
            y_pred,
            prob_classes,
            positive_label,
            threshold,
        )
    }
}

pub fn evaluate_predictions(store: &StateStore, req: &EvaluateRequest) -> Result<EvaluationReceipt> {
    if req.project_id.trim().is_empty() || req.candidate_id.trim().is_empty() {
        return Err("project_id and candidate_id must not be empty".into());
    }
    let metric = if req.custom_metric_path.is_some() && req.metric_name.eq_ignore_ascii_case("custom") {
        MetricKind::Custom
    } else {
        MetricKind::parse(&req.metric_name)?
    };
    let threshold = req.threshold.unwrap_or(0.5);
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err("threshold must be within [0.0, 1.0]".into());
    }

    let labels = load_labels_csv(&req.labels_path)?;
    let preds = load_predictions(&req.predictions_path)?;

    // Determine active rows (for OOF with warm-up fold=-1, only fold >= 0 require OOF predictions)
    let active_labels: Vec<&LabelRow> = if req.split_kind == "oof" && labels.iter().any(|l| l.fold.is_some()) {
        let eval_rows: Vec<&LabelRow> = labels
            .iter()
            .filter(|l| l.fold.unwrap_or(-1) >= 0)
            .collect();
        if eval_rows.is_empty() {
            labels.iter().collect()
        } else {
            eval_rows
        }
    } else {
        labels.iter().collect()
    };

    let active_ids: HashSet<u64> = active_labels.iter().map(|l| l.row_id).collect();
    for id in preds.rows.keys() {
        if !active_ids.contains(id) {
            return Err(format!(
                "prediction row_id {id} is not in authoritative {} label set",
                req.split_kind
            ));
        }
    }

    let mut y_true = Vec::with_capacity(active_labels.len());
    let mut y_pred = Vec::with_capacity(active_labels.len());
    let mut by_fold: BTreeMap<i64, (Vec<&str>, Vec<&PredValue>)> = BTreeMap::new();

    for lbl in &active_labels {
        let pred = preds.rows.get(&lbl.row_id).ok_or_else(|| {
            format!(
                "incomplete {} predictions: missing row_id {}",
                req.split_kind, lbl.row_id
            )
        })?;
        y_true.push(lbl.target.as_str());
        y_pred.push(pred);
        if let Some(f) = lbl.fold {
            if f >= 0 {
                let entry = by_fold.entry(f).or_insert_with(|| (Vec::new(), Vec::new()));
                entry.0.push(lbl.target.as_str());
                entry.1.push(pred);
            }
        }
    }

    let overall_score = score_slice(
        metric,
        req.custom_metric_path.as_deref(),
        &y_true,
        &y_pred,
        &preds.prob_classes,
        req.positive_label.as_deref(),
        threshold,
    )?;

    let mut fold_scores = Vec::new();
    for (fold, (fy, fp)) in by_fold {
        let s = score_slice(
            metric,
            req.custom_metric_path.as_deref(),
            &fy,
            &fp,
            &preds.prob_classes,
            req.positive_label.as_deref(),
            threshold,
        )?;
        fold_scores.push(FoldScore {
            fold,
            n_rows: fy.len(),
            score: s,
        });
    }

    let (fold_mean, fold_std, fold_min, fold_max) = if !fold_scores.is_empty() {
        let vals: Vec<f64> = fold_scores.iter().map(|f| f.score).collect();
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() as f64);
        let min = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (Some(mean), Some(var.sqrt()), Some(min), Some(max))
    } else {
        (None, None, None, None)
    };

    let train_score = if let Some(ref tp_path) = req.train_predictions_path {
        let tpreds = load_predictions(tp_path)?;
        let label_map: HashMap<u64, &str> =
            labels.iter().map(|l| (l.row_id, l.target.as_str())).collect();
        let mut ty = Vec::new();
        let mut tp = Vec::new();
        for (rid, pv) in &tpreds.rows {
            let lbl = label_map.get(rid).ok_or_else(|| {
                format!("train prediction row_id {rid} not found in labels")
            })?;
            ty.push(*lbl);
            tp.push(pv);
        }
        Some(score_slice(
            metric,
            req.custom_metric_path.as_deref(),
            &ty,
            &tp,
            &tpreds.prob_classes,
            req.positive_label.as_deref(),
            threshold,
        )?)
    } else {
        None
    };

    let higher_is_better = req
        .higher_is_better
        .unwrap_or_else(|| metric.higher_is_better());
    let train_val_gap = train_score.map(|ts| {
        if higher_is_better {
            ts - overall_score
        } else {
            overall_score - ts
        }
    });

    let now = now_ms();
    let eval_id = format!(
        "eval-{}-{}",
        now,
        &sha256_hex(
            format!(
                "{}:{}:{}:{}:{}",
                req.project_id, req.candidate_id, req.split_kind, req.metric_name, preds.sha256
            )
            .as_bytes()
        )[..12]
    );

    let fold_json = serde_json::to_string(&fold_scores).map_err(|e| e.to_string())?;
    let conn = store.connect()?;
    conn.execute(
        "INSERT INTO evaluations(
            eval_id, project_id, candidate_id, split_kind, metric_name,
            cv_score, fold_scores_json, train_score, train_val_gap,
            latency_ms, peak_rss_bytes, critic_status, critic_json, created_ms
         ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL, NULL, ?12)",
        params![
            eval_id,
            req.project_id,
            req.candidate_id,
            req.split_kind,
            req.metric_name,
            overall_score,
            fold_json,
            train_score,
            train_val_gap,
            req.latency_ms,
            req.peak_rss_bytes,
            now
        ],
    )
    .map_err(|e| format!("failed persisting evaluation in state.sqlite: {e}"))?;

    Ok(EvaluationReceipt {
        eval_id,
        project_id: req.project_id.clone(),
        candidate_id: req.candidate_id.clone(),
        split_kind: req.split_kind.clone(),
        metric_name: req.metric_name.clone(),
        higher_is_better,
        score: overall_score,
        fold_scores,
        fold_mean,
        fold_std,
        fold_min,
        fold_max,
        train_score,
        train_val_gap,
        n_rows: active_labels.len(),
        predictions_sha256: preds.sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_csv(path: &Path, rows: &[&str]) {
        fs::write(path, rows.join("\n") + "\n").unwrap();
    }

    #[test]
    fn evaluates_all_standard_classification_and_regression_metrics() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();

        // Binary classification labels + probs
        let bin_lbl = dir.path().join("bin_lbl.csv");
        write_csv(
            &bin_lbl,
            &[
                "__mlr_row_id,fold,target",
                "0,0,1",
                "1,0,0",
                "2,0,1",
                "3,1,0",
                "4,1,1",
                "5,1,0",
            ],
        );
        let bin_pred = dir.path().join("bin_pred.csv");
        write_csv(
            &bin_pred,
            &[
                "__mlr_row_id,prediction",
                "0,0.9",
                "1,0.1",
                "2,0.8",
                "3,0.2",
                "4,0.85",
                "5,0.4",
            ],
        );

        for m in [
            "accuracy",
            "balanced_accuracy",
            "f1",
            "f1_macro",
            "mcc",
            "roc_auc",
            "pr_auc",
            "log_loss",
        ] {
            let rec = evaluate_predictions(
                &store,
                &EvaluateRequest {
                    project_id: "p_eval".into(),
                    candidate_id: "cand_bin".into(),
                    split_kind: "oof".into(),
                    metric_name: m.into(),
                    labels_path: bin_lbl.clone(),
                    predictions_path: bin_pred.clone(),
                    train_predictions_path: None,
                    custom_metric_path: None,
                    positive_label: None,
                    threshold: None,
                    higher_is_better: None,
                    latency_ms: Some(12),
                    peak_rss_bytes: Some(1024),
                },
            )
            .unwrap();
            assert!(rec.score.is_finite());
            assert_eq!(rec.fold_scores.len(), 2);
            if matches!(m, "accuracy" | "balanced_accuracy" | "f1" | "f1_macro" | "mcc" | "roc_auc" | "pr_auc") {
                assert!((rec.score - 1.0).abs() < 1e-9, "metric {m} got {}", rec.score);
            } else {
                assert!(rec.score < 0.3, "log_loss too high: {}", rec.score);
            }
        }

        // Multiclass log loss
        let mc_lbl = dir.path().join("mc_lbl.csv");
        write_csv(
            &mc_lbl,
            &[
                "__mlr_row_id,fold,target",
                "0,0,a",
                "1,0,b",
                "2,1,c",
                "3,1,a",
            ],
        );
        let mc_pred = dir.path().join("mc_pred.csv");
        write_csv(
            &mc_pred,
            &[
                "__mlr_row_id,prob_a,prob_b,prob_c",
                "0,0.8,0.1,0.1",
                "1,0.1,0.8,0.1",
                "2,0.1,0.1,0.8",
                "3,0.9,0.05,0.05",
            ],
        );
        let mc_rec = evaluate_predictions(
            &store,
            &EvaluateRequest {
                project_id: "p_eval".into(),
                candidate_id: "cand_mc".into(),
                split_kind: "oof".into(),
                metric_name: "multiclass_log_loss".into(),
                labels_path: mc_lbl,
                predictions_path: mc_pred,
                train_predictions_path: None,
                custom_metric_path: None,
                positive_label: None,
                threshold: None,
                higher_is_better: None,
                latency_ms: None,
                peak_rss_bytes: None,
            },
        )
        .unwrap();
        assert!(mc_rec.score > 0.1 && mc_rec.score < 0.25);

        // Regression + ordinal + spearman
        let reg_lbl = dir.path().join("reg_lbl.csv");
        write_csv(
            &reg_lbl,
            &[
                "__mlr_row_id,fold,target",
                "0,0,0",
                "1,0,10",
                "2,1,20",
                "3,1,30",
            ],
        );
        let reg_pred = dir.path().join("reg_pred.csv");
        write_csv(
            &reg_pred,
            &[
                "__mlr_row_id,prediction",
                "0,0",
                "1,12",
                "2,20",
                "3,33",
            ],
        );
        for m in ["rmse", "mae", "rmsle", "smape", "r2", "spearman"] {
            let r = evaluate_predictions(
                &store,
                &EvaluateRequest {
                    project_id: "p_eval".into(),
                    candidate_id: "cand_reg".into(),
                    split_kind: "oof".into(),
                    metric_name: m.into(),
                    labels_path: reg_lbl.clone(),
                    predictions_path: reg_pred.clone(),
                    train_predictions_path: None,
                    custom_metric_path: None,
                    positive_label: None,
                    threshold: None,
                    higher_is_better: None,
                    latency_ms: None,
                    peak_rss_bytes: None,
                },
            )
            .unwrap();
            assert!(r.score.is_finite(), "metric {m} not finite");
        }

        // QWK
        let qwk_lbl = dir.path().join("qwk_lbl.csv");
        write_csv(&qwk_lbl, &["__mlr_row_id,target", "0,0", "1,1", "2,2", "3,3"]);
        let qwk_pred = dir.path().join("qwk_pred.csv");
        write_csv(&qwk_pred, &["__mlr_row_id,prediction", "0,0", "1,1", "2,2", "3,3"]);
        let qwk_rec = evaluate_predictions(
            &store,
            &EvaluateRequest {
                project_id: "p_eval".into(),
                candidate_id: "cand_qwk".into(),
                split_kind: "holdout".into(),
                metric_name: "qwk".into(),
                labels_path: qwk_lbl,
                predictions_path: qwk_pred,
                train_predictions_path: None,
                custom_metric_path: None,
                positive_label: None,
                threshold: None,
                higher_is_better: None,
                latency_ms: None,
                peak_rss_bytes: None,
            },
        )
        .unwrap();
        assert!((qwk_rec.score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn evaluates_custom_python_metric_and_rejects_incomplete_oof() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(&dir.path().join("state")).unwrap();

        let lbl = dir.path().join("lbl.csv");
        write_csv(&lbl, &["__mlr_row_id,fold,target", "0,0,10", "1,0,20", "2,1,30", "3,1,40"]);
        let pred = dir.path().join("pred.csv");
        write_csv(&pred, &["__mlr_row_id,prediction", "0,11", "1,19", "2,31", "3,39"]);

        let custom_py = dir.path().join("my_metric.py");
        fs::write(
            &custom_py,
            "def score(y_true, y_pred):\n    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)\n",
        )
        .unwrap();

        let rec = evaluate_predictions(
            &store,
            &EvaluateRequest {
                project_id: "p_cust".into(),
                candidate_id: "c1".into(),
                split_kind: "oof".into(),
                metric_name: "custom".into(),
                labels_path: lbl.clone(),
                predictions_path: pred,
                train_predictions_path: None,
                custom_metric_path: Some(custom_py),
                positive_label: None,
                threshold: None,
                higher_is_better: Some(false),
                latency_ms: None,
                peak_rss_bytes: None,
            },
        )
        .unwrap();
        assert!((rec.score - 1.0).abs() < 1e-9);

        // Incomplete OOF predictions must fail
        let bad_pred = dir.path().join("bad_pred.csv");
        write_csv(&bad_pred, &["__mlr_row_id,prediction", "0,11", "1,19"]);
        let err = evaluate_predictions(
            &store,
            &EvaluateRequest {
                project_id: "p_cust".into(),
                candidate_id: "c2".into(),
                split_kind: "oof".into(),
                metric_name: "mae".into(),
                labels_path: lbl,
                predictions_path: bad_pred,
                train_predictions_path: None,
                custom_metric_path: None,
                positive_label: None,
                threshold: None,
                higher_is_better: None,
                latency_ms: None,
                peak_rss_bytes: None,
            },
        )
        .unwrap_err();
        assert!(err.contains("incomplete"), "unexpected error: {err}");

        // Verify persisted in sqlite
        let conn = store.connect().unwrap();
        let count: i64 = conn
            .query_row(
                "SELECT count(*) FROM evaluations WHERE project_id='p_cust'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }
}
