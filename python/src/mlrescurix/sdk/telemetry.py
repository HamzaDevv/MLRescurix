"""Bounded JSONL telemetry, cooperative cancellation, and OOF-only error forensics."""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

VALID_PROGRESS_EVENTS = frozenset(
    {
        "stage_started",
        "fold_completed",
        "oom_backoff",
        "artifact_written",
        "verified",
        "cancelled",
        "failed",
    }
)


class CancelledError(RuntimeError):
    """Raised when cooperative cancellation is triggered via CancelSentinel."""


@dataclass
class CancelSentinel:
    """Cooperative cancellation sentinel checked cleanly between folds and epochs."""

    sentinel_path: Optional[Path] = None
    _event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sentinel_path is not None:
            self.sentinel_path = Path(self.sentinel_path)

    def is_cancelled(self) -> bool:
        if self._event.is_set():
            return True
        if self.sentinel_path is not None and self.sentinel_path.exists():
            return True
        return False

    def reason(self) -> str:
        if self.sentinel_path is not None and self.sentinel_path.is_file():
            try:
                raw = self.sentinel_path.read_text(encoding="utf-8").strip()
                if raw.startswith("{"):
                    data = json.loads(raw)
                    return str(data.get("reason") or "cancelled")
                return raw or "cancelled"
            except Exception:
                return "cancelled"
        return "cancelled"

    def request_cancel(self, reason: str = "user_requested") -> None:
        self._event.set()
        if self.sentinel_path is not None:
            self.sentinel_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "cancelled": True,
                "reason": reason,
                "timestamp_ms": int(time.time() * 1000),
            }
            self.sentinel_path.write_text(json.dumps(payload), encoding="utf-8")

    def clear(self) -> None:
        self._event.clear()
        if self.sentinel_path is not None and self.sentinel_path.exists():
            self.sentinel_path.unlink(missing_ok=True)

    def check(self, stage: str = "") -> None:
        if self.is_cancelled():
            where = f" during {stage}" if stage else ""
            raise CancelledError(f"Cooperative cancel triggered{where}: {self.reason()}")

    def raise_if_cancelled(self, stage: str = "") -> None:
        self.check(stage=stage)


def _bound_json_value(value: Any, max_str_len: int = 512, depth: int = 0) -> Any:
    if depth > 4:
        return str(value)[:max_str_len]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)[:max_str_len]
    if isinstance(value, str):
        return value if len(value) <= max_str_len else value[: max_str_len - 3] + "..."
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 32:
                out["_truncated"] = True
                break
            out[str(k)[:64]] = _bound_json_value(v, max_str_len=max_str_len, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        items = [_bound_json_value(v, max_str_len=max_str_len, depth=depth + 1) for v in value[:32]]
        if len(value) > 32:
            items.append(f"...(+{len(value) - 32} more)")
        return items
    return str(value)[:max_str_len]


class ProgressSink:
    """Bounded thread-safe JSONL event sink for candidate training and verification."""

    def __init__(
        self,
        path: Optional[Path | str] = None,
        candidate_id: str = "unknown",
        run_id: Optional[str] = None,
        max_events: int = 5000,
        max_bytes: int = 4 * 1024 * 1024,
    ):
        self.path = Path(path) if path is not None else None
        self.candidate_id = candidate_id
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.max_events = max(10, int(max_events))
        self.max_bytes = max(4096, int(max_bytes))
        self._lock = threading.Lock()
        self._seq = 0
        self._events: List[Dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        event_type: str,
        *,
        stage: Optional[str] = None,
        fold: Optional[int] = None,
        message: str = "",
        detail: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if event_type not in VALID_PROGRESS_EVENTS:
            raise ValueError(f"Unsupported progress event_type '{event_type}'")
        with self._lock:
            self._seq += 1
            record: Dict[str, Any] = {
                "seq": self._seq,
                "timestamp_ms": int(time.time() * 1000),
                "run_id": self.run_id,
                "candidate_id": self.candidate_id,
                "event_type": event_type,
            }
            if stage is not None:
                record["stage"] = str(stage)[:128]
            if fold is not None:
                record["fold"] = int(fold)
            if message:
                record["message"] = _bound_json_value(message, max_str_len=512)
            if detail:
                record["detail"] = _bound_json_value(detail, max_str_len=512)

            self._events.append(record)
            if len(self._events) > self.max_events:
                self._events = self._events[-self.max_events :]

            if self.path is not None:
                line = json.dumps(record, separators=(",", ":")) + "\n"
                if self.path.exists() and self.path.stat().st_size + len(line.encode("utf-8")) > self.max_bytes:
                    self._compact_file_locked()
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            return record

    def _compact_file_locked(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        lines = self.path.read_text(encoding="utf-8").splitlines()
        keep = lines[-(self.max_events // 2) :]
        tmp = self.path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
        tmp.replace(self.path)

    def stage_started(self, stage: str, message: str = "", **detail: Any) -> Dict[str, Any]:
        return self.emit("stage_started", stage=stage, message=message, detail=detail or None)

    def fold_completed(
        self, fold: int, message: str = "", **detail: Any
    ) -> Dict[str, Any]:
        return self.emit("fold_completed", stage="cv", fold=fold, message=message, detail=detail or None)

    def oom_backoff(
        self, old_batch_size: int, new_batch_size: int, device: str = "", reason: str = ""
    ) -> Dict[str, Any]:
        return self.emit(
            "oom_backoff",
            stage="oom_guard",
            message=reason or f"Batch size reduced {old_batch_size} -> {new_batch_size}",
            detail={
                "old_batch_size": int(old_batch_size),
                "new_batch_size": int(new_batch_size),
                "device": device,
            },
        )

    def artifact_written(self, artifact_path: Path | str, kind: str = "artifact", **detail: Any) -> Dict[str, Any]:
        info = dict(detail)
        info["path"] = str(artifact_path)
        info["kind"] = kind
        return self.emit("artifact_written", stage="artifacts", message=f"Wrote {kind}", detail=info)

    def verified(self, score: float, metric: str, **detail: Any) -> Dict[str, Any]:
        info = dict(detail)
        info["score"] = float(score)
        info["metric"] = metric
        return self.emit("verified", stage="verify", message=f"{metric}={score:.6f}", detail=info)

    def events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._events)


def read_progress_events(path: Path | str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        out.append(json.loads(s))
    if limit is not None and limit > 0:
        return out[-limit:]
    return out


def _load_table(src: Union[Path, str, pd.DataFrame], *, forbid_holdout: bool = True) -> pd.DataFrame:
    if isinstance(src, pd.DataFrame):
        return src.copy()
    p = Path(src)
    if forbid_holdout and "holdout_labels" in p.name.lower():
        raise PermissionError(f"OOF forensics refuses holdout labels file: {p}")
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        return pd.DataFrame(raw)
    return pd.read_csv(p)


def _resolve_id_col(df: pd.DataFrame) -> str:
    for col in ("__mlr_row_id", "row_id", "id"):
        if col in df.columns:
            return col
    raise ValueError("DataFrame missing '__mlr_row_id' (or row_id/id) column")


def _infer_task_type(y_series: pd.Series, pred_df: pd.DataFrame, prob_cols: List[str]) -> str:
    if len(prob_cols) > 1:
        return "multiclass"
    y_num = pd.to_numeric(y_series, errors="coerce")
    if y_num.isna().any():
        return "binary" if y_series.astype(str).nunique() <= 2 else "multiclass"
    unique_vals = set(y_num.dropna().unique().tolist())
    if unique_vals.issubset({0, 1, 0.0, 1.0}) and len(unique_vals) <= 2:
        pred_col = [c for c in pred_df.columns if c not in ("__mlr_row_id", "row_id", "id", "fold")][0]
        p_num = pd.to_numeric(pred_df[pred_col], errors="coerce")
        if not p_num.isna().any() and (p_num >= 0.0).all() and (p_num <= 1.0).all():
            return "binary"
    return "regression"


def _compute_ece(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, List[Dict[str, Any]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_bin))
    bin_rows: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_p = float(probs[mask].mean())
        emp_rate = float(y_bin[mask].mean())
        ece += (cnt / n) * abs(mean_p - emp_rate)
        bin_rows.append(
            {
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "count": cnt,
                "mean_pred": round(mean_p, 6),
                "empirical_rate": round(emp_rate, 6),
            }
        )
    return float(ece), bin_rows


def _build_slice_diagnostics(
    merged: pd.DataFrame,
    dev_features: pd.DataFrame,
    id_col: str,
    target_col: str,
    row_errors: np.ndarray,
    max_slice_cols: int = 6,
    max_bins: int = 5,
) -> List[Dict[str, Any]]:
    feat_id = _resolve_id_col(dev_features)
    feat_df = dev_features.copy()
    if feat_id != id_col:
        feat_df = feat_df.rename(columns={feat_id: id_col})
    drop_cols = {id_col, target_col, "fold"}
    candidate_cols = [c for c in feat_df.columns if c not in drop_cols][: max_slice_cols * 2]
    if not candidate_cols:
        return []

    err_df = pd.DataFrame({id_col: merged[id_col].values, "_mlr_err": row_errors})
    joined = err_df.merge(feat_df[[id_col, *candidate_cols]], on=id_col, how="left")
    baseline_err = float(np.mean(row_errors)) if len(row_errors) else 0.0

    slices: List[Dict[str, Any]] = []
    inspected = 0
    for col in candidate_cols:
        if inspected >= max_slice_cols:
            break
        ser = joined[col]
        if ser.isna().all():
            continue
        if pd.api.types.is_numeric_dtype(ser) and ser.nunique(dropna=True) > max_bins:
            try:
                binned = pd.qcut(ser, q=min(max_bins, int(ser.nunique(dropna=True))), duplicates="drop")
            except Exception:
                continue
            groups = joined.groupby(binned, observed=True)["_mlr_err"]
        elif ser.nunique(dropna=True) <= 20:
            groups = joined.groupby(ser.fillna("<NA>").astype(str), observed=True)["_mlr_err"]
        else:
            top_vals = ser.fillna("<NA>").astype(str).value_counts().head(max_bins).index
            masked = ser.fillna("<NA>").astype(str).where(ser.fillna("<NA>").astype(str).isin(top_vals), "<OTHER>")
            groups = joined.groupby(masked, observed=True)["_mlr_err"]

        inspected += 1
        bucket_stats: List[Dict[str, Any]] = []
        for key, vals in groups:
            if len(vals) == 0:
                continue
            mean_e = float(vals.mean())
            bucket_stats.append(
                {
                    "slice_value": str(key)[:80],
                    "count": int(len(vals)),
                    "mean_error": round(mean_e, 6),
                    "relative_to_overall": round(mean_e - baseline_err, 6),
                }
            )
        bucket_stats.sort(key=lambda r: r["mean_error"], reverse=True)
        if bucket_stats:
            slices.append(
                {
                    "column": str(col),
                    "worst_slice": bucket_stats[0],
                    "buckets": bucket_stats[:max_bins],
                }
            )
    slices.sort(key=lambda s: s["worst_slice"]["mean_error"], reverse=True)
    return slices


def extract_error_forensics(
    labels: Union[Path, str, pd.DataFrame],
    oof_predictions: Union[Path, str, pd.DataFrame],
    *,
    dev_features: Optional[Union[Path, str, pd.DataFrame]] = None,
    target_column: Optional[str] = None,
    task_type: str = "auto",
    top_k_worst: int = 20,
    max_slice_cols: int = 6,
    max_bins: int = 5,
) -> Dict[str, Any]:
    """Extract compact, OOF-only residual/confusion/calibration/slice forensics for Critic & next iteration."""
    lbl_df = _load_table(labels, forbid_holdout=True)
    pred_df = _load_table(oof_predictions, forbid_holdout=True)

    lbl_id = _resolve_id_col(lbl_df)
    pred_id = _resolve_id_col(pred_df)
    if lbl_id != "__mlr_row_id":
        lbl_df = lbl_df.rename(columns={lbl_id: "__mlr_row_id"})
    if pred_id != "__mlr_row_id":
        pred_df = pred_df.rename(columns={pred_id: "__mlr_row_id"})

    if target_column is None:
        cand_targets = [c for c in lbl_df.columns if c not in ("__mlr_row_id", "fold")]
        if not cand_targets:
            raise ValueError("Labels table missing target column")
        target_column = cand_targets[0]

    pred_cols = [c for c in pred_df.columns if c not in ("__mlr_row_id", "fold")]
    if not pred_cols:
        raise ValueError("Predictions table missing prediction column(s)")
    prob_cols = [
        c for c in pred_cols if c.startswith("prob_") or c.startswith("p_") or c.startswith("class_")
    ]
    if len(pred_cols) > 1 and not prob_cols:
        prob_cols = pred_cols

    merged = lbl_df.merge(
        pred_df[["__mlr_row_id", *pred_cols]],
        on="__mlr_row_id",
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError("No overlapping '__mlr_row_id' rows between labels and OOF predictions")

    resolved_task = (
        _infer_task_type(merged[target_column], pred_df, prob_cols)
        if task_type == "auto"
        else task_type.lower()
    )
    has_fold = "fold" in merged.columns
    row_ids = merged["__mlr_row_id"].tolist()
    folds = merged["fold"].tolist() if has_fold else [0] * len(merged)

    forensics: Dict[str, Any] = {
        "scope": "oof_only",
        "task_type": resolved_task,
        "target_column": target_column,
        "n_rows": int(len(merged)),
    }

    if resolved_task == "multiclass":
        cls_names = [
            c.removeprefix("prob_").removeprefix("p_").removeprefix("class_") for c in prob_cols
        ]
        if len(prob_cols) > 1:
            probs = merged[prob_cols].to_numpy(dtype=float)
            row_sums = np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
            probs = np.clip(probs / row_sums, 1e-15, 1.0 - 1e-15)
            pred_idx = np.argmax(probs, axis=1)
            pred_labels = [cls_names[i] for i in pred_idx]
            true_str = merged[target_column].astype(str).tolist()
            cls_to_idx = {c: i for i, c in enumerate(cls_names)}
            row_losses = np.array(
                [
                    -math.log(probs[r, cls_to_idx[t]]) if t in cls_to_idx else 10.0
                    for r, t in enumerate(true_str)
                ],
                dtype=float,
            )
            correct = np.array([1.0 if p == t else 0.0 for p, t in zip(pred_labels, true_str)], dtype=float)
            max_conf = probs.max(axis=1)
            ece, cal_bins = _compute_ece(correct, max_conf)
            forensics["log_loss"] = round(float(row_losses.mean()), 6)
            forensics["ece"] = round(ece, 6)
            forensics["calibration_bins"] = cal_bins
        else:
            pcol = pred_cols[0]
            pred_labels = merged[pcol].astype(str).tolist()
            true_str = merged[target_column].astype(str).tolist()
            correct = np.array([1.0 if p == t else 0.0 for p, t in zip(pred_labels, true_str)], dtype=float)
            row_losses = 1.0 - correct

        forensics["accuracy"] = round(float(correct.mean()), 6)
        confused: Dict[tuple[str, str], int] = {}
        per_class_tot: Dict[str, int] = {}
        per_class_ok: Dict[str, int] = {}
        for t, p in zip(true_str, pred_labels):
            per_class_tot[t] = per_class_tot.get(t, 0) + 1
            if t == p:
                per_class_ok[t] = per_class_ok.get(t, 0) + 1
            else:
                confused[(t, p)] = confused.get((t, p), 0) + 1
        top_pairs = sorted(confused.items(), key=lambda kv: kv[1], reverse=True)[:10]
        forensics["top_confused_pairs"] = [
            {"true": k[0], "pred": k[1], "count": int(v)} for k, v in top_pairs
        ]
        forensics["per_class_accuracy"] = {
            cls: round(per_class_ok.get(cls, 0) / cnt, 6) for cls, cnt in sorted(per_class_tot.items())
        }
        worst_idx = np.argsort(-row_losses)[:top_k_worst]
        forensics["worst_errors"] = [
            {
                "__mlr_row_id": int(row_ids[i]),
                "fold": int(folds[i]),
                "y_true": true_str[i],
                "y_pred": pred_labels[i],
                "loss": round(float(row_losses[i]), 6),
            }
            for i in worst_idx
        ]
        slice_err = row_losses
    elif resolved_task == "binary":
        pcol = pred_cols[0]
        y_raw = merged[target_column]
        y_num = pd.to_numeric(y_raw, errors="coerce")
        if y_num.isna().any():
            uniq = sorted(y_raw.astype(str).unique().tolist())
            pos_label = uniq[-1]
            y_bin = (y_raw.astype(str) == pos_label).to_numpy(dtype=float)
        else:
            y_bin = (y_num.to_numpy(dtype=float) > 0.5).astype(float)
        probs = np.clip(pd.to_numeric(merged[pcol], errors="coerce").to_numpy(dtype=float), 1e-15, 1.0 - 1e-15)
        row_losses = -(y_bin * np.log(probs) + (1.0 - y_bin) * np.log(1.0 - probs))
        preds_cls = (probs >= 0.5).astype(float)
        tp = int(((preds_cls == 1.0) & (y_bin == 1.0)).sum())
        fp = int(((preds_cls == 1.0) & (y_bin == 0.0)).sum())
        tn = int(((preds_cls == 0.0) & (y_bin == 0.0)).sum())
        fn = int(((preds_cls == 0.0) & (y_bin == 1.0)).sum())
        ece, cal_bins = _compute_ece(y_bin, probs)
        forensics["accuracy_at_0_5"] = round(float((preds_cls == y_bin).mean()), 6)
        forensics["brier_score"] = round(float(np.mean((probs - y_bin) ** 2)), 6)
        forensics["log_loss"] = round(float(row_losses.mean()), 6)
        forensics["ece"] = round(ece, 6)
        forensics["calibration_bins"] = cal_bins
        forensics["confusion_at_0_5"] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
        worst_idx = np.argsort(-row_losses)[:top_k_worst]
        forensics["worst_errors"] = [
            {
                "__mlr_row_id": int(row_ids[i]),
                "fold": int(folds[i]),
                "y_true": int(y_bin[i]),
                "y_prob": round(float(probs[i]), 6),
                "log_loss": round(float(row_losses[i]), 6),
            }
            for i in worst_idx
        ]
        slice_err = row_losses
    else:
        pcol = pred_cols[0]
        y_true = pd.to_numeric(merged[target_column], errors="raise").to_numpy(dtype=float)
        y_pred = pd.to_numeric(merged[pcol], errors="raise").to_numpy(dtype=float)
        signed = y_pred - y_true
        abs_err = np.abs(signed)
        forensics["rmse"] = round(float(np.sqrt(np.mean(signed**2))), 6)
        forensics["mae"] = round(float(np.mean(abs_err)), 6)
        forensics["mean_bias"] = round(float(np.mean(signed)), 6)
        qs = np.quantile(signed, [0.05, 0.25, 0.50, 0.75, 0.95])
        forensics["residual_quantiles"] = {
            "p05": round(float(qs[0]), 6),
            "p25": round(float(qs[1]), 6),
            "p50": round(float(qs[2]), 6),
            "p75": round(float(qs[3]), 6),
            "p95": round(float(qs[4]), 6),
        }
        worst_idx = np.argsort(-abs_err)[:top_k_worst]
        forensics["worst_residuals"] = [
            {
                "__mlr_row_id": int(row_ids[i]),
                "fold": int(folds[i]),
                "y_true": round(float(y_true[i]), 6),
                "y_pred": round(float(y_pred[i]), 6),
                "signed_error": round(float(signed[i]), 6),
                "abs_error": round(float(abs_err[i]), 6),
            }
            for i in worst_idx
        ]
        slice_err = abs_err

    if has_fold:
        fold_summary: List[Dict[str, Any]] = []
        fold_arr = np.asarray(folds)
        for f in sorted(set(int(x) for x in folds)):
            mask = fold_arr == f
            fold_summary.append(
                {
                    "fold": f,
                    "n_rows": int(mask.sum()),
                    "mean_error": round(float(slice_err[mask].mean()), 6),
                }
            )
        forensics["fold_error_summary"] = fold_summary

    if dev_features is not None:
        feat_df = _load_table(dev_features, forbid_holdout=True)
        forensics["slice_diagnostics"] = _build_slice_diagnostics(
            merged=merged,
            dev_features=feat_df,
            id_col="__mlr_row_id",
            target_col=target_column,
            row_errors=slice_err,
            max_slice_cols=max_slice_cols,
            max_bins=max_bins,
        )

    return forensics
