"""Problem-agnostic micro-pilot fidelity gate for measuring empirical throughput, RSS, and OOM behavior."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import psutil

from ..rust_bridge import RustHarnessBridge
from ..sdk.candidate import FoldContext, format_predictions_df, load_candidate
from ..sdk.oom_guard import configure_torch_threads, is_oom_error, select_device
from ..sdk.telemetry import CancelSentinel, ProgressSink


@dataclass
class MicroPilotReport:
    """Empirical throughput, peak memory, device, and extrapolation report from a bounded probe."""

    candidate_id: str
    family: str
    modality: str
    device: str
    probe_rows: int
    probe_folds: int
    total_dev_rows: int
    total_folds: int
    probe_wall_ms: int
    peak_rss_bytes: int
    peak_rss_mb: float
    oom_observed: bool
    throughput_rows_per_sec: float
    estimated_full_wall_seconds: float
    estimated_full_ram_mb: float
    passed: bool
    reason: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _assert_dev_dir_isolated(dev_dir: Path) -> None:
    if not dev_dir.is_dir():
        raise FileNotFoundError(f"dev_dir does not exist: {dev_dir}")
    for forbidden in ("lockbox", "holdout_labels.csv", "dev_labels.csv", "seal_manifest.json"):
        if (dev_dir / forbidden).exists():
            raise PermissionError(
                f"Isolation violation: forbidden lockbox artifact '{forbidden}' found inside {dev_dir}"
            )


def _current_peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru if sys.platform == "darwin" else ru * 1024)


def _sample_probe_indices(
    full_dev: pd.DataFrame,
    target_column: str,
    max_probe_rows: int,
    seed: int,
) -> pd.DataFrame:
    """Select a bounded, problem-agnostic stratified/representative subset for probing."""
    if len(full_dev) <= max_probe_rows:
        return full_dev.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    target_series = full_dev[target_column]
    n_unique = int(target_series.nunique(dropna=True))

    # Preserve class coverage for discrete/low-cardinality targets without hardcoding task types
    if 2 <= n_unique <= 32 and len(full_dev) >= n_unique * 2:
        chosen_idx: List[int] = []
        per_class = max(2, max_probe_rows // n_unique)
        for _, grp in full_dev.groupby(target_column, sort=False):
            take = min(len(grp), per_class)
            idx = rng.choice(grp.index.to_numpy(), size=take, replace=False).tolist()
            chosen_idx.extend(idx)
        if len(chosen_idx) < max_probe_rows:
            rem = full_dev.index.difference(chosen_idx).to_numpy()
            if len(rem) > 0:
                extra = rng.choice(
                    rem, size=min(len(rem), max_probe_rows - len(chosen_idx)), replace=False
                ).tolist()
                chosen_idx.extend(extra)
        chosen_idx = chosen_idx[:max_probe_rows]
        return full_dev.loc[sorted(chosen_idx)].reset_index(drop=True)

    idx = sorted(rng.choice(full_dev.index.to_numpy(), size=max_probe_rows, replace=False).tolist())
    return full_dev.loc[idx].reset_index(drop=True)


def _run_probe_worker(
    *,
    candidate_path: Path,
    dev_dir: Path,
    output_dir: Path,
    max_probe_rows: int,
    probe_folds: int,
    device_pref: str,
    threads: int,
    seed: int,
) -> Dict[str, Any]:
    _assert_dev_dir_isolated(dev_dir)
    configure_torch_threads(threads)
    resolved_device = select_device(device_pref)

    output_dir.mkdir(parents=True, exist_ok=True)
    cv_contract = json.loads((dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
    target_column = str(cv_contract["target_column"])

    train_df = pd.read_csv(dev_dir / "train.csv")
    folds_df = pd.read_csv(dev_dir / "folds.csv")
    merged = folds_df[["__mlr_row_id", "fold"]].drop_duplicates("__mlr_row_id")
    full_dev = train_df.merge(merged, on="__mlr_row_id", how="inner", validate="one_to_one")

    total_dev_rows = len(full_dev)
    unique_folds = sorted(int(f) for f in full_dev["fold"].unique().tolist() if int(f) >= 0)
    total_folds = max(1, len(unique_folds))

    probe_df = _sample_probe_indices(full_dev, target_column, max(16, int(max_probe_rows)), seed)
    probe_folds_avail = sorted(int(f) for f in probe_df["fold"].unique().tolist() if int(f) >= 0)
    if not probe_folds_avail:
        probe_df["fold"] = np.arange(len(probe_df)) % max(2, min(total_folds, 5))
        probe_folds_avail = sorted(int(f) for f in probe_df["fold"].unique().tolist())
    if len(probe_folds_avail) < 2 and len(probe_df) >= 4:
        probe_df["fold"] = np.arange(len(probe_df)) % 2
        probe_folds_avail = [0, 1]

    folds_to_run = probe_folds_avail[: max(1, min(int(probe_folds), len(probe_folds_avail)))]
    candidate = load_candidate(candidate_path)
    meta = candidate.metadata

    assets_dir = dev_dir / "assets"
    resolved_assets = assets_dir if assets_dir.is_dir() else None
    progress = ProgressSink(path=output_dir / "pilot_progress.jsonl", candidate_id=meta.candidate_id)
    sentinel = CancelSentinel(sentinel_path=output_dir / "pilot_cancel.sentinel")

    t0 = time.monotonic()
    oom_observed = False
    error_msg: Optional[str] = None
    folds_completed = 0

    try:
        for fold in folds_to_run:
            tr_mask = probe_df["fold"] != fold
            va_mask = probe_df["fold"] == fold
            fold_train = probe_df.loc[tr_mask].drop(columns=["fold"]).reset_index(drop=True)
            fold_val = probe_df.loc[va_mask].drop(columns=["fold"]).reset_index(drop=True)
            if fold_train.empty or fold_val.empty:
                split_pt = max(1, len(probe_df) // 2)
                fold_train = probe_df.iloc[:split_pt].drop(columns=["fold"]).reset_index(drop=True)
                fold_val = probe_df.iloc[split_pt:].drop(columns=["fold"]).reset_index(drop=True)

            val_features = fold_val.drop(columns=[c for c in (target_column, "fold") if c in fold_val.columns])
            ctx = FoldContext(
                fold=fold,
                n_folds=len(folds_to_run),
                dev_dir=dev_dir,
                work_dir=output_dir / f"work_{fold}",
                artifact_dir=output_dir / f"art_{fold}",
                target_column=target_column,
                id_column="__mlr_row_id",
                train_df=fold_train,
                val_df=fold_val,
                val_features_df=val_features,
                assets_dir=resolved_assets,
                device=resolved_device,
                threads=threads,
                seed=seed + fold,
                progress=progress,
                cancel_sentinel=sentinel,
                extra={"cv_contract": cv_contract, "micro_pilot": True},
            )
            ctx.work_dir.mkdir(parents=True, exist_ok=True)
            ctx.artifact_dir.mkdir(parents=True, exist_ok=True)

            fit_res = candidate.fit_fold(ctx)
            raw_pred = candidate.predict(fit_res.model, val_features.copy(), ctx)
            _ = format_predictions_df(val_features["__mlr_row_id"].to_numpy(), raw_pred)
            folds_completed += 1
    except Exception as exc:
        if is_oom_error(exc):
            oom_observed = True
        error_msg = f"{type(exc).__name__}: {exc}"

    wall_ms = max(1, int(round((time.monotonic() - t0) * 1000)))
    peak_rss = _current_peak_rss_bytes()

    payload = {
        "candidate_id": meta.candidate_id,
        "family": meta.family,
        "modality": meta.modality,
        "device": resolved_device,
        "probe_rows": len(probe_df),
        "probe_folds": max(1, folds_completed if folds_completed > 0 else len(folds_to_run)),
        "total_dev_rows": total_dev_rows,
        "total_folds": total_folds,
        "probe_wall_ms": wall_ms,
        "peak_rss_bytes": peak_rss,
        "oom_observed": oom_observed,
        "error": error_msg,
    }
    (output_dir / "micro_pilot_raw.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _extrapolate_report(
    raw: Dict[str, Any],
    *,
    safe_ram_budget_mb: Optional[float] = None,
    max_wall_seconds: Optional[float] = None,
) -> MicroPilotReport:
    probe_rows = max(1, int(raw["probe_rows"]))
    probe_folds = max(1, int(raw["probe_folds"]))
    total_rows = max(1, int(raw["total_dev_rows"]))
    total_folds = max(1, int(raw["total_folds"]))
    wall_ms = max(1, int(raw["probe_wall_ms"]))
    wall_s = wall_ms / 1000.0
    peak_bytes = max(0, int(raw["peak_rss_bytes"]))
    peak_mb = round(peak_bytes / (1024 * 1024), 2)
    oom = bool(raw.get("oom_observed", False))
    err = raw.get("error")

    throughput = round((probe_rows * probe_folds) / max(wall_s, 1e-4), 3)
    row_scale = max(1.0, total_rows / float(probe_rows))
    fold_scale = max(1.0, total_folds / float(probe_folds))
    est_wall_s = round(wall_s * row_scale * fold_scale, 3)

    # Separate ~80 MB Python/framework baseline RSS from data/model RSS scaling
    baseline_mb = min(peak_mb, 96.0)
    data_delta_mb = max(0.0, peak_mb - baseline_mb)
    est_ram_mb = round(baseline_mb + data_delta_mb * row_scale, 2)

    if oom:
        passed = False
        reason = f"OOM observed during micro-pilot on {raw['device']}: {err}"
    elif err:
        passed = False
        reason = f"Micro-pilot probe failed: {err}"
    elif safe_ram_budget_mb is not None and est_ram_mb > safe_ram_budget_mb:
        passed = False
        reason = (
            f"Estimated full-CV RAM {est_ram_mb:.1f} MB exceeds safe host budget {safe_ram_budget_mb:.1f} MB"
        )
    elif max_wall_seconds is not None and est_wall_s > max_wall_seconds:
        passed = False
        reason = (
            f"Estimated full-CV runtime {est_wall_s:.1f}s exceeds local timeout {max_wall_seconds:.1f}s"
        )
    else:
        passed = True
        reason = (
            f"Probe passed on {raw['device']} ({probe_rows} rows x {probe_folds} fold(s), "
            f"{peak_mb:.1f} MB peak RSS, est {est_wall_s:.2f}s / {est_ram_mb:.1f} MB full CV)"
        )

    return MicroPilotReport(
        candidate_id=str(raw["candidate_id"]),
        family=str(raw["family"]),
        modality=str(raw["modality"]),
        device=str(raw["device"]),
        probe_rows=probe_rows,
        probe_folds=probe_folds,
        total_dev_rows=total_rows,
        total_folds=total_folds,
        probe_wall_ms=wall_ms,
        peak_rss_bytes=peak_bytes,
        peak_rss_mb=peak_mb,
        oom_observed=oom,
        throughput_rows_per_sec=throughput,
        estimated_full_wall_seconds=est_wall_s,
        estimated_full_ram_mb=est_ram_mb,
        passed=passed,
        reason=reason,
        error=err,
    )


def run_micro_pilot(
    candidate_path: Path | str,
    dev_dir: Path | str,
    *,
    output_dir: Optional[Path | str] = None,
    bridge: Optional[RustHarnessBridge] = None,
    max_probe_rows: int = 256,
    probe_folds: int = 1,
    device: str = "auto",
    threads: Optional[int] = None,
    seed: int = 42,
    timeout_seconds: float = 120.0,
    in_process: bool = False,
) -> MicroPilotReport:
    """Execute a bounded micro-pilot probe on `dev_dir` (never `lockbox/`) to measure RSS, device, and runtime."""
    cand_p = Path(candidate_path).resolve()
    dev_p = Path(dev_dir).resolve()
    _assert_dev_dir_isolated(dev_p)

    req_threads = max(
        1,
        int(threads or (bridge.config.compute.default_local_worker_threads if bridge else 2)),
    )
    safe_budget_mb: Optional[float] = None
    max_wall_s: Optional[float] = None
    if bridge is not None:
        st = bridge.resource_status()
        safe_budget_mb = float(st.get("remaining_safe_ram_mb", st.get("safe_worker_budget_mb", 0)))
        max_wall_s = float(bridge.config.compute.default_local_worker_timeout_seconds)

    cleanup_tmp = False
    if output_dir is None:
        out_p = Path(tempfile.mkdtemp(prefix="mlr_pilot_")).resolve()
        cleanup_tmp = True
    else:
        out_p = Path(output_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)

    try:
        if in_process:
            raw = _run_probe_worker(
                candidate_path=cand_p,
                dev_dir=dev_p,
                output_dir=out_p,
                max_probe_rows=max_probe_rows,
                probe_folds=probe_folds,
                device_pref=device,
                threads=req_threads,
                seed=seed,
            )
            return _extrapolate_report(
                raw,
                safe_ram_budget_mb=safe_budget_mb,
                max_wall_seconds=max_wall_s,
            )

        env = os.environ.copy()
        for key in list(env.keys()):
            low = key.lower()
            if any(
                tok in low
                for tok in (
                    "lockbox",
                    "holdout_labels",
                    "deploy_api_key",
                    "deepseek_api_key",
                    "kaggle_key",
                    "kaggle_api_token",
                )
            ):
                env.pop(key, None)
        src_dir = str(Path(__file__).resolve().parents[2])
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}:{existing_pp}" if existing_pp else src_dir
        t_str = str(req_threads)
        for v in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[v] = t_str
        env["TOKENIZERS_PARALLELISM"] = "false"

        cmd = [
            sys.executable,
            "-m",
            "mlrescurix.compute.micro_pilot",
            "--candidate",
            str(cand_p),
            "--dev-dir",
            str(dev_p),
            "--output-dir",
            str(out_p),
            "--max-probe-rows",
            str(max_probe_rows),
            "--probe-folds",
            str(probe_folds),
            "--device",
            device,
            "--threads",
            t_str,
            "--seed",
            str(seed),
        ]

        t_start = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(out_p),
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

        deadline = t_start + float(timeout_seconds)
        timed_out = False
        while proc.poll() is None:
            if ps_proc is not None:
                try:
                    rss = int(ps_proc.memory_info().rss)
                    for ch in ps_proc.children(recursive=True):
                        rss += int(ch.memory_info().rss)
                    observed_peak_rss = max(observed_peak_rss, rss)
                except Exception:
                    pass
            if time.monotonic() >= deadline:
                proc.kill()
                timed_out = True
                break
            time.sleep(0.03)

        stdout, stderr = proc.communicate()
        raw_path = out_p / "micro_pilot_raw.json"
        if raw_path.is_file():
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            raw["peak_rss_bytes"] = max(int(raw.get("peak_rss_bytes") or 0), observed_peak_rss)
            return _extrapolate_report(
                raw,
                safe_ram_budget_mb=safe_budget_mb,
                max_wall_seconds=max_wall_s,
            )

        wall_ms = max(1, int(round((time.monotonic() - t_start) * 1000)))
        err_text = (stderr or stdout or "").strip()
        if timed_out:
            err_text = f"Micro-pilot timed out after {timeout_seconds:.1f}s"
        oom_flag = is_oom_error(RuntimeError(err_text))
        cv_contract = json.loads((dev_p / "cv_contract.json").read_text(encoding="utf-8"))
        total_rows = int(cv_contract.get("dev_rows") or 100)
        total_folds = int(cv_contract.get("n_folds") or 5)
        fallback_raw = {
            "candidate_id": cand_p.stem,
            "family": "unknown",
            "modality": "unknown",
            "device": select_device(device),
            "probe_rows": min(max_probe_rows, total_rows),
            "probe_folds": max(1, probe_folds),
            "total_dev_rows": total_rows,
            "total_folds": total_folds,
            "probe_wall_ms": wall_ms,
            "peak_rss_bytes": observed_peak_rss,
            "oom_observed": oom_flag,
            "error": err_text or f"Worker exited with code {proc.returncode}",
        }
        return _extrapolate_report(
            fallback_raw,
            safe_ram_budget_mb=safe_budget_mb,
            max_wall_seconds=max_wall_s,
        )
    finally:
        if cleanup_tmp:
            shutil.rmtree(out_p, ignore_errors=True)


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MLRescurix micro-pilot probe worker")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--dev-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-probe-rows", type=int, default=256)
    parser.add_argument("--probe-folds", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    raw = _run_probe_worker(
        candidate_path=Path(args.candidate),
        dev_dir=Path(args.dev_dir),
        output_dir=Path(args.output_dir),
        max_probe_rows=args.max_probe_rows,
        probe_folds=args.probe_folds,
        device_pref=args.device,
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
