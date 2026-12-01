"""Isolated subprocess runner and authoritative verifier for Universal Candidate v3."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import psutil

from ..kaggle_runner import resolve_kaggle_input_dir, write_output_manifest
from ..rust_bridge import RustHarnessBridge
from .candidate import FoldContext, bag_predictions, format_predictions_df, load_candidate
from .oom_guard import configure_torch_threads, select_device
from .telemetry import CancelSentinel, CancelledError, ProgressSink, extract_error_forensics


@dataclass
class VerificationReceipt:
    """Typed receipt combining isolated execution telemetry, OOF forensics, and Rust evaluation."""

    candidate_id: str
    family: str
    modality: str
    execution_mode: str
    eval_id: str
    metric_name: str
    higher_is_better: bool
    cv_score: float
    fold_scores: List[Dict[str, Any]]
    fold_mean: Optional[float]
    fold_std: Optional[float]
    fold_min: Optional[float]
    fold_max: Optional[float]
    train_score: Optional[float]
    train_val_gap: Optional[float]
    latency_ms: int
    peak_rss_bytes: int
    oof_predictions_path: Path
    holdout_predictions_path: Optional[Path]
    train_predictions_path: Optional[Path]
    progress_path: Path
    error_forensics_path: Path
    error_forensics: Dict[str, Any]
    holdout_eval_id: Optional[str] = None
    holdout_score: Optional[float] = None
    artifacts: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        for key in (
            "oof_predictions_path",
            "holdout_predictions_path",
            "train_predictions_path",
            "progress_path",
            "error_forensics_path",
        ):
            if raw[key] is not None:
                raw[key] = str(raw[key])
        return raw


def _assert_dev_dir_isolated(dev_dir: Path) -> None:
    if not dev_dir.is_dir():
        raise FileNotFoundError(f"dev_dir does not exist: {dev_dir}")
    for forbidden in ("lockbox", "holdout_labels.csv", "dev_labels.csv", "seal_manifest.json"):
        if (dev_dir / forbidden).exists():
            raise PermissionError(
                f"Isolation violation: forbidden lockbox artifact '{forbidden}' found inside dev_dir {dev_dir}"
            )


def _strip_target_columns(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    cols_to_drop = [c for c in (target_column, "fold") if c in df.columns]
    stripped = df.drop(columns=cols_to_drop)
    if target_column in stripped.columns:
        raise AssertionError(f"Target column '{target_column}' was not stripped")
    return stripped


def _validate_prediction_csv(pred_path: Path, expected_row_ids: Sequence[Any], label: str) -> None:
    if not pred_path.is_file():
        raise FileNotFoundError(f"Expected {label} predictions CSV at {pred_path}")
    df = pd.read_csv(pred_path)
    if "__mlr_row_id" not in df.columns:
        raise ValueError(f"{label} predictions missing '__mlr_row_id' column")
    pred_cols = [c for c in df.columns if c not in ("__mlr_row_id", "fold")]
    if not pred_cols:
        raise ValueError(f"{label} predictions missing prediction columns")
    if len(df) != len(expected_row_ids):
        raise ValueError(f"{label} prediction row count {len(df)} != expected {len(expected_row_ids)}")
    if set(df["__mlr_row_id"].tolist()) != set(expected_row_ids):
        raise ValueError(f"{label} prediction row IDs do not match expected IDs")
    for col in pred_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            arr = df[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{label} predictions contain NaN/Inf in column '{col}'")


def _persist_model_artifact(model: Any, artifact_dir: Path) -> Optional[Path]:
    """Persist trained fold/refit model to `model.joblib` when serializable for bundle packaging."""
    if model is None:
        return None
    target = artifact_dir / "model.joblib"
    if target.exists():
        return target
    try:
        import joblib

        joblib.dump(model, target)
        return target
    except Exception:
        target.unlink(missing_ok=True)
    try:
        import torch

        if isinstance(model, torch.nn.Module):
            pt_target = artifact_dir / "model.pt"
            torch.save(model.state_dict(), pt_target)
            return pt_target
    except Exception:
        pass
    return None


def _current_peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru if sys.platform == "darwin" else ru * 1024)


def _run_worker_in_process(
    *,
    candidate_path: Path,
    dev_dir: Path,
    output_dir: Path,
    progress_path: Path,
    cancel_sentinel_path: Path,
    execution_mode_override: Optional[str],
    device_pref: str,
    threads: int,
    seed: int,
    compute_train_predictions: bool,
) -> Dict[str, Any]:
    """Execute candidate fit_fold + predict strictly against `dev_dir` (zero lockbox access)."""
    _assert_dev_dir_isolated(dev_dir)
    configure_torch_threads(threads)
    resolved_device = select_device(device_pref)

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / "work"
    artifact_dir = output_dir / "artifacts"
    work_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    cv_contract = json.loads((dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
    target_column = str(cv_contract["target_column"])
    n_folds = int(cv_contract["n_folds"])

    train_df = pd.read_csv(dev_dir / "train.csv")
    folds_df = pd.read_csv(dev_dir / "folds.csv")
    if "__mlr_row_id" not in train_df.columns or "__mlr_row_id" not in folds_df.columns:
        raise ValueError("dev/train.csv and dev/folds.csv must contain '__mlr_row_id'")

    merged_folds = folds_df[["__mlr_row_id", "fold"]].drop_duplicates("__mlr_row_id")
    full_dev = train_df.merge(merged_folds, on="__mlr_row_id", how="inner", validate="one_to_one")
    if len(full_dev) != len(train_df):
        raise ValueError("Mismatch between dev/train.csv and dev/folds.csv row IDs")

    holdout_path = dev_dir / "holdout_features.csv"
    holdout_features_df: Optional[pd.DataFrame] = None
    if holdout_path.is_file():
        holdout_raw = pd.read_csv(holdout_path)
        if target_column in holdout_raw.columns:
            raise PermissionError(
                f"Isolation violation: holdout_features.csv contains target column '{target_column}'"
            )
        holdout_features_df = _strip_target_columns(holdout_raw, target_column)

    assets_dir = dev_dir / "assets"
    resolved_assets = assets_dir if assets_dir.is_dir() else None

    candidate = load_candidate(candidate_path)
    meta = candidate.metadata
    exec_mode = execution_mode_override or meta.execution_mode
    if exec_mode not in ("kfold_bag", "full_refit"):
        raise ValueError(f"Invalid execution_mode: {exec_mode}")

    progress = ProgressSink(path=progress_path, candidate_id=meta.candidate_id)
    cancel_sentinel = CancelSentinel(sentinel_path=cancel_sentinel_path)
    t0 = time.monotonic()

    progress.stage_started(
        stage="candidate_cv",
        message=f"Starting {meta.candidate_id} ({exec_mode}, device={resolved_device})",
        family=meta.family,
        modality=meta.modality,
        execution_mode=exec_mode,
        device=resolved_device,
        threads=threads,
        n_folds=n_folds,
    )

    unique_folds = sorted(int(f) for f in full_dev["fold"].unique().tolist() if int(f) >= 0)
    if not unique_folds:
        raise ValueError("No valid CV folds (>= 0) found in dev/folds.csv")

    oof_parts: List[pd.DataFrame] = []
    train_parts: List[pd.DataFrame] = []
    holdout_fold_parts: List[pd.DataFrame] = []
    collected_artifacts: Dict[str, Any] = {}
    classes_hint: Optional[List[str]] = None

    for fold in unique_folds:
        cancel_sentinel.check(f"before_fold_{fold}")

        tr_mask = full_dev["fold"] != fold
        va_mask = full_dev["fold"] == fold
        fold_train_df = full_dev.loc[tr_mask].drop(columns=["fold"]).reset_index(drop=True)
        fold_val_df = full_dev.loc[va_mask].drop(columns=["fold"]).reset_index(drop=True)
        fold_val_features_df = _strip_target_columns(fold_val_df, target_column)

        fold_work = work_dir / f"fold_{fold}"
        fold_art = artifact_dir / f"fold_{fold}"
        fold_work.mkdir(parents=True, exist_ok=True)
        fold_art.mkdir(parents=True, exist_ok=True)

        ctx = FoldContext(
            fold=fold,
            n_folds=len(unique_folds),
            dev_dir=dev_dir,
            work_dir=fold_work,
            artifact_dir=fold_art,
            target_column=target_column,
            id_column="__mlr_row_id",
            train_df=fold_train_df,
            val_df=fold_val_df,
            val_features_df=fold_val_features_df,
            assets_dir=resolved_assets,
            device=resolved_device,
            threads=threads,
            seed=seed + fold,
            progress=progress,
            cancel_sentinel=cancel_sentinel,
            extra={"cv_contract": cv_contract},
        )

        fit_res = candidate.fit_fold(ctx)
        cancel_sentinel.check(f"after_fit_fold_{fold}")

        if isinstance(fit_res.extra, dict) and "classes" in fit_res.extra:
            classes_hint = [str(c) for c in fit_res.extra["classes"]]

        raw_val_pred = candidate.predict(fit_res.model, fold_val_features_df.copy(), ctx)
        val_pred_df = format_predictions_df(
            fold_val_features_df["__mlr_row_id"].to_numpy(),
            raw_val_pred,
            classes=classes_hint,
        )
        oof_parts.append(val_pred_df)

        if compute_train_predictions:
            fold_train_features_df = _strip_target_columns(fold_train_df, target_column)
            raw_tr_pred = candidate.predict(fit_res.model, fold_train_features_df.copy(), ctx)
            tr_pred_df = format_predictions_df(
                fold_train_features_df["__mlr_row_id"].to_numpy(),
                raw_tr_pred,
                classes=classes_hint,
            )
            train_parts.append(tr_pred_df)

        if exec_mode == "kfold_bag" and holdout_features_df is not None:
            raw_h_pred = candidate.predict(fit_res.model, holdout_features_df.copy(), ctx)
            h_pred_df = format_predictions_df(
                holdout_features_df["__mlr_row_id"].to_numpy(),
                raw_h_pred,
                classes=classes_hint,
            )
            holdout_fold_parts.append(h_pred_df)

        fold_art_dict: Dict[str, Any] = (
            {str(k): str(v) if isinstance(v, Path) else v for k, v in fit_res.artifacts.items()}
            if fit_res.artifacts
            else {}
        )
        saved_model = _persist_model_artifact(fit_res.model, fold_art)
        if saved_model is not None and "model_artifact" not in fold_art_dict:
            fold_art_dict["model_artifact"] = str(saved_model)
        if fold_art_dict:
            collected_artifacts[f"fold_{fold}"] = fold_art_dict

        progress.fold_completed(
            fold=fold,
            message=f"Completed fold {fold} ({len(fold_val_features_df)} val rows)",
            n_train_rows=len(fold_train_df),
            n_val_rows=len(fold_val_features_df),
        )

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values("__mlr_row_id").reset_index(drop=True)
    oof_path = output_dir / "oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)
    progress.artifact_written(oof_path, kind="oof_predictions", n_rows=len(oof_df))

    train_pred_path: Optional[Path] = None
    if train_parts:
        # Average repeated out-of-fold-complement predictions per __mlr_row_id
        train_all = pd.concat(train_parts, ignore_index=True)
        train_bagged = bag_predictions([g for _, g in _group_by_occurrence(train_all)])
        train_pred_path = output_dir / "train_predictions.csv"
        train_bagged.to_csv(train_pred_path, index=False)
        progress.artifact_written(train_pred_path, kind="train_predictions", n_rows=len(train_bagged))

    holdout_pred_path: Optional[Path] = None
    if holdout_features_df is not None:
        if exec_mode == "kfold_bag":
            holdout_df = bag_predictions(holdout_fold_parts)
        else:
            cancel_sentinel.check("before_full_refit")
            progress.stage_started(stage="full_refit", message="Running full_refit on dev/train.csv")
            refit_work = work_dir / "full_refit"
            refit_art = artifact_dir / "full_refit"
            refit_work.mkdir(parents=True, exist_ok=True)
            refit_art.mkdir(parents=True, exist_ok=True)
            refit_train_df = full_dev.drop(columns=["fold"]).reset_index(drop=True)
            refit_ctx = FoldContext(
                fold=-1,
                n_folds=len(unique_folds),
                dev_dir=dev_dir,
                work_dir=refit_work,
                artifact_dir=refit_art,
                target_column=target_column,
                id_column="__mlr_row_id",
                train_df=refit_train_df,
                val_df=None,
                val_features_df=None,
                assets_dir=resolved_assets,
                device=resolved_device,
                threads=threads,
                seed=seed,
                progress=progress,
                cancel_sentinel=cancel_sentinel,
                extra={"cv_contract": cv_contract, "full_refit": True},
            )
            refit_res = candidate.fit_fold(refit_ctx)
            cancel_sentinel.check("after_full_refit")
            if isinstance(refit_res.extra, dict) and "classes" in refit_res.extra:
                classes_hint = [str(c) for c in refit_res.extra["classes"]]
            raw_h = candidate.predict(refit_res.model, holdout_features_df.copy(), refit_ctx)
            holdout_df = format_predictions_df(
                holdout_features_df["__mlr_row_id"].to_numpy(),
                raw_h,
                classes=classes_hint,
            )
            refit_art_dict: Dict[str, Any] = (
                {str(k): str(v) if isinstance(v, Path) else v for k, v in refit_res.artifacts.items()}
                if refit_res.artifacts
                else {}
            )
            saved_refit = _persist_model_artifact(refit_res.model, refit_art)
            if saved_refit is not None and "model_artifact" not in refit_art_dict:
                refit_art_dict["model_artifact"] = str(saved_refit)
            if refit_art_dict:
                collected_artifacts["full_refit"] = refit_art_dict
        holdout_pred_path = output_dir / "holdout_predictions.csv"
        holdout_df.to_csv(holdout_pred_path, index=False)
        progress.artifact_written(holdout_pred_path, kind="holdout_predictions", n_rows=len(holdout_df))

    latency_ms = int(round((time.monotonic() - t0) * 1000))
    peak_rss_bytes = _current_peak_rss_bytes()

    summary = {
        "candidate_id": meta.candidate_id,
        "family": meta.family,
        "modality": meta.modality,
        "execution_mode": exec_mode,
        "description": meta.description,
        "hyperparams": meta.hyperparams,
        "tags": meta.tags,
        "device": resolved_device,
        "threads": threads,
        "latency_ms": latency_ms,
        "peak_rss_bytes": peak_rss_bytes,
        "oof_predictions_path": str(oof_path),
        "train_predictions_path": str(train_pred_path) if train_pred_path else None,
        "holdout_predictions_path": str(holdout_pred_path) if holdout_pred_path else None,
        "artifacts": collected_artifacts,
    }
    summary_path = output_dir / "worker_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _group_by_occurrence(df: pd.DataFrame) -> List[tuple[int, pd.DataFrame]]:
    """Split stacked train-fold prediction slices into distinct DataFrames per fold occurrence."""
    occ = df.groupby("__mlr_row_id").cumcount()
    return [(int(k), g.reset_index(drop=True)) for k, g in df.groupby(occ, sort=True)]


def stage_kaggle_verified_outputs(
    output_dir: Path | str,
    files: Optional[Sequence[str]] = None,
) -> Path:
    """Generate SHA-256 `manifest.json` for Kaggle worker outputs using `kaggle_runner.write_output_manifest`."""
    return write_output_manifest(output_dir, files=files)


def resolve_dev_dir_for_runtime(
    local_dev_dir: Optional[Path | str] = None,
    kaggle_dataset_slug: Optional[str] = None,
) -> Path:
    """Resolve `dev/` directory locally or inside a Kaggle kernel mount."""
    if local_dev_dir is not None and Path(local_dev_dir).is_dir():
        return Path(local_dev_dir).resolve()
    if kaggle_dataset_slug:
        return resolve_kaggle_input_dir(kaggle_dataset_slug, marker_file="train.csv")
    raise FileNotFoundError("Could not resolve dev directory for local or Kaggle runtime")


class IsolatedVerifier:
    """Runs Universal Candidate v3 code in an isolated subprocess and scores OOF via Rust spine."""

    def __init__(self, bridge: RustHarnessBridge):
        self.bridge = bridge

    def verify(
        self,
        candidate_path: Path | str,
        dev_dir: Path | str,
        labels_path: Path | str,
        output_dir: Path | str,
        metric: str,
        *,
        execution_mode: Optional[str] = None,
        ram_mb: Optional[int] = None,
        threads: Optional[int] = None,
        device: str = "auto",
        seed: int = 42,
        timeout_seconds: Optional[float] = None,
        compute_train_predictions: bool = True,
        custom_metric_path: Optional[Path | str] = None,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
        higher_is_better: Optional[bool] = None,
        cancel_sentinel: Optional[CancelSentinel] = None,
        evaluate_holdout: bool = False,
        holdout_labels_path: Optional[Path | str] = None,
        write_kaggle_manifest: bool = False,
    ) -> VerificationReceipt:
        cand_path = Path(candidate_path).resolve()
        dev_path = Path(dev_dir).resolve()
        lbl_path = Path(labels_path).resolve()
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        _assert_dev_dir_isolated(dev_path)
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Sealed labels file not found: {lbl_path}")

        cfg = self.bridge.config
        req_ram = int(ram_mb or cfg.compute.default_local_worker_ram_mb)
        req_threads = max(1, int(threads or cfg.compute.default_local_worker_threads))
        req_timeout = float(timeout_seconds or cfg.compute.default_local_worker_timeout_seconds)
        resolved_device = select_device(device)

        progress_path = out_path / "progress.jsonl"
        sentinel_path = (
            cancel_sentinel.sentinel_path
            if cancel_sentinel is not None and cancel_sentinel.sentinel_path is not None
            else out_path / "cancel.sentinel"
        )
        active_sentinel = cancel_sentinel or CancelSentinel(sentinel_path=sentinel_path)
        if active_sentinel.is_cancelled():
            raise CancelledError(f"Cancelled before launch: {active_sentinel.reason()}")

        lease = self.bridge.acquire_lease(
            role="verifier_worker",
            ram_mb=req_ram,
            threads=req_threads,
            device=resolved_device.split(":", 1)[0],
            pid=os.getpid(),
            ttl_ms=max(60_000, int((req_timeout + 60.0) * 1000)),
        )
        lease_id = str(lease["lease_id"])

        try:
            env = os.environ.copy()
            # Scrub any lockbox/secret hints from child candidate process environment
            for key in list(env.keys()):
                low = key.lower()
                if any(tok in low for tok in ("lockbox", "holdout_labels", "deploy_api_key", "deepseek_api_key", "kaggle_key", "kaggle_api_token")):
                    env.pop(key, None)

            src_dir = str((Path(__file__).resolve().parents[2]))
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}:{existing_pp}" if existing_pp else src_dir

            thread_str = str(req_threads)
            for t_var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                env[t_var] = thread_str
            env["TOKENIZERS_PARALLELISM"] = "false"

            cmd = [
                sys.executable,
                "-m",
                "mlrescurix.sdk.verifier",
                "--worker",
                "--candidate",
                str(cand_path),
                "--dev-dir",
                str(dev_path),
                "--output-dir",
                str(out_path),
                "--progress",
                str(progress_path),
                "--cancel-sentinel",
                str(sentinel_path),
                "--device",
                resolved_device,
                "--threads",
                thread_str,
                "--seed",
                str(seed),
            ]
            if execution_mode:
                cmd.extend(["--execution-mode", execution_mode])
            if not compute_train_predictions:
                cmd.append("--no-train-predictions")

            t_start = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                cwd=str(out_path),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            observed_peak_rss = 0
            try:
                ps_proc = psutil.Process(proc.pid)
            except Exception:
                ps_proc = None

            deadline = t_start + req_timeout
            while True:
                if active_sentinel.is_cancelled():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise CancelledError(f"Cancelled during candidate execution: {active_sentinel.reason()}")

                if ps_proc is not None:
                    try:
                        rss = int(ps_proc.memory_info().rss)
                        for ch in ps_proc.children(recursive=True):
                            rss += int(ch.memory_info().rss)
                        observed_peak_rss = max(observed_peak_rss, rss)
                    except Exception:
                        pass

                ret = proc.poll()
                if ret is not None:
                    break
                if time.monotonic() >= deadline:
                    proc.kill()
                    raise TimeoutError(
                        f"Isolated verifier timed out after {req_timeout:.1f}s for {cand_path.name}"
                    )
                time.sleep(0.05)

            stdout, stderr = proc.communicate()
            wall_ms = int(round((time.monotonic() - t_start) * 1000))
            if proc.returncode != 0:
                if "CancelledError" in (stderr or ""):
                    raise CancelledError(stderr.strip())
                raise RuntimeError(
                    f"Isolated candidate worker failed (exit={proc.returncode}): "
                    f"{(stderr or stdout).strip()}"
                )

            summary_path = out_path / "worker_summary.json"
            if not summary_path.is_file():
                raise RuntimeError(f"Worker completed without writing {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            peak_rss_bytes = max(observed_peak_rss, int(summary.get("peak_rss_bytes") or 0))
            latency_ms = max(wall_ms, int(summary.get("latency_ms") or 0))

            folds_df = pd.read_csv(dev_path / "folds.csv")
            oof_path = Path(summary["oof_predictions_path"])
            _validate_prediction_csv(oof_path, folds_df["__mlr_row_id"].tolist(), "oof")

            train_pred_path = (
                Path(summary["train_predictions_path"])
                if summary.get("train_predictions_path")
                else None
            )
            if train_pred_path is not None:
                _validate_prediction_csv(train_pred_path, folds_df["__mlr_row_id"].tolist(), "train")

            holdout_pred_path = (
                Path(summary["holdout_predictions_path"])
                if summary.get("holdout_predictions_path")
                else None
            )
            holdout_feat_path = dev_path / "holdout_features.csv"
            if holdout_feat_path.is_file():
                if holdout_pred_path is None:
                    raise RuntimeError("dev/holdout_features.csv exists but worker produced no holdout predictions")
                h_feats = pd.read_csv(holdout_feat_path)
                _validate_prediction_csv(
                    holdout_pred_path, h_feats["__mlr_row_id"].tolist(), "holdout"
                )

            cand_id = str(summary["candidate_id"])
            eval_res = self.bridge.evaluate_predictions(
                candidate_id=cand_id,
                metric=metric,
                labels_path=lbl_path,
                predictions_path=oof_path,
                split_kind="oof",
                train_predictions_path=train_pred_path,
                custom_metric_path=custom_metric_path,
                positive_label=positive_label,
                threshold=threshold,
                higher_is_better=higher_is_better,
                latency_ms=latency_ms,
                peak_rss_bytes=peak_rss_bytes,
            )

            cv_contract = json.loads((dev_path / "cv_contract.json").read_text(encoding="utf-8"))
            forensics = extract_error_forensics(
                labels=lbl_path,
                oof_predictions=oof_path,
                dev_features=dev_path / "train.csv",
                target_column=str(cv_contract["target_column"]),
            )
            forensics_path = out_path / "error_forensics.json"
            forensics_path.write_text(json.dumps(forensics, indent=2), encoding="utf-8")

            holdout_eval_id: Optional[str] = None
            holdout_score: Optional[float] = None
            if evaluate_holdout:
                if holdout_labels_path is None or holdout_pred_path is None:
                    raise ValueError(
                        "evaluate_holdout=True requires both holdout_labels_path and holdout predictions"
                    )
                h_eval = self.bridge.evaluate_predictions(
                    candidate_id=cand_id,
                    metric=metric,
                    labels_path=holdout_labels_path,
                    predictions_path=holdout_pred_path,
                    split_kind="holdout",
                    custom_metric_path=custom_metric_path,
                    positive_label=positive_label,
                    threshold=threshold,
                    higher_is_better=higher_is_better,
                    latency_ms=latency_ms,
                    peak_rss_bytes=peak_rss_bytes,
                )
                holdout_eval_id = str(h_eval["eval_id"])
                holdout_score = float(h_eval["score"])

            sink = ProgressSink(path=progress_path, candidate_id=cand_id)
            sink.artifact_written(forensics_path, kind="error_forensics")
            sink.verified(
                score=float(eval_res["score"]),
                metric=str(eval_res["metric_name"]),
                eval_id=eval_res["eval_id"],
                fold_std=eval_res.get("fold_std"),
                train_val_gap=eval_res.get("train_val_gap"),
                latency_ms=latency_ms,
                peak_rss_bytes=peak_rss_bytes,
            )

            if write_kaggle_manifest:
                stage_kaggle_verified_outputs(out_path)

            return VerificationReceipt(
                candidate_id=cand_id,
                family=str(summary.get("family", "custom")),
                modality=str(summary.get("modality", "tabular")),
                execution_mode=str(summary.get("execution_mode", "kfold_bag")),
                eval_id=str(eval_res["eval_id"]),
                metric_name=str(eval_res["metric_name"]),
                higher_is_better=bool(eval_res["higher_is_better"]),
                cv_score=float(eval_res["score"]),
                fold_scores=list(eval_res.get("fold_scores", [])),
                fold_mean=eval_res.get("fold_mean"),
                fold_std=eval_res.get("fold_std"),
                fold_min=eval_res.get("fold_min"),
                fold_max=eval_res.get("fold_max"),
                train_score=eval_res.get("train_score"),
                train_val_gap=eval_res.get("train_val_gap"),
                holdout_eval_id=holdout_eval_id,
                holdout_score=holdout_score,
                latency_ms=latency_ms,
                peak_rss_bytes=peak_rss_bytes,
                oof_predictions_path=oof_path,
                holdout_predictions_path=holdout_pred_path,
                train_predictions_path=train_pred_path,
                progress_path=progress_path,
                error_forensics_path=forensics_path,
                error_forensics=forensics,
                artifacts=dict(summary.get("artifacts", {})),
                metadata={
                    "description": summary.get("description", ""),
                    "hyperparams": summary.get("hyperparams", {}),
                    "tags": summary.get("tags", []),
                    "device": summary.get("device", resolved_device),
                    "threads": req_threads,
                },
            )
        finally:
            self.bridge.release_lease(lease_id)


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MLRescurix isolated candidate worker")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--dev-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--cancel-sentinel", required=True)
    parser.add_argument("--execution-mode", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-train-predictions", action="store_true")
    args = parser.parse_args(argv)

    summary = _run_worker_in_process(
        candidate_path=Path(args.candidate),
        dev_dir=Path(args.dev_dir),
        output_dir=Path(args.output_dir),
        progress_path=Path(args.progress),
        cancel_sentinel_path=Path(args.cancel_sentinel),
        execution_mode_override=args.execution_mode,
        device_pref=args.device,
        threads=args.threads,
        seed=args.seed,
        compute_train_predictions=not args.no_train_predictions,
    )
    print(json.dumps({"ok": True, "candidate_id": summary["candidate_id"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
