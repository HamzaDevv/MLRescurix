"""Hybrid Compute Router deciding dynamically between Local MPS/CPU and Async Kaggle Cloud GPU/TPU."""

from __future__ import annotations

import asyncio
import json
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from ..kaggle_runner import AsyncKaggleRunner
from ..rust_bridge import RustHarnessBridge
from ..sdk.oom_guard import select_device
from ..sdk.telemetry import CancelSentinel, ProgressSink, extract_error_forensics
from ..sdk.verifier import IsolatedVerifier, VerificationReceipt, _validate_prediction_csv
from .micro_pilot import MicroPilotReport, _assert_dev_dir_isolated, run_micro_pilot


@dataclass
class RoutingDecision:
    """Deterministic + dynamic routing outcome from `HybridComputeRouter`."""

    target: str  # "local" | "kaggle"
    reason: str
    device: str  # "mps" | "cpu" | "cuda"
    accelerator: str  # "mps" | "cpu" | "gpu" | "tpu"
    ram_mb: int
    threads: int
    kaggle_account: Optional[str] = None
    kaggle_gpu_hours_remaining: Optional[float] = None
    micro_pilot: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _render_kaggle_candidate_script(
    *,
    candidate_code: str,
    dataset_slug: str,
    execution_mode: Optional[str],
    seed: int,
    threads: int,
) -> str:
    """Build a self-contained Kaggle kernel script executing Universal Candidate v3 + manifest.json."""
    indented_cand = textwrap.indent(candidate_code.rstrip(), "    ")
    mode_lit = repr(execution_mode)
    return f'''"""Auto-generated MLRescurix v4 Kaggle GPU/TPU execution script."""
import hashlib
import json
import os
import resource
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
DATASET_SLUG = {dataset_slug!r}
EXECUTION_MODE_OVERRIDE = {mode_lit}
SEED = {int(seed)}
THREADS = {int(threads)}

def _resolve_input_dir(slug: str) -> Path:
    root = Path("/kaggle/input")
    parts = [p for p in slug.strip("/").split("/") if p]
    short = parts[-1] if parts else slug
    cands = [root / short]
    if len(parts) == 2:
        cands.extend([root / "datasets" / parts[0] / parts[1], root / parts[0] / parts[1]])
    for c in cands:
        if (c / "train.csv").is_file():
            return c
    for m in sorted(root.rglob("train.csv")):
        return m.parent
    raise FileNotFoundError(f"Mounted Kaggle dataset not found for {{slug}}")

def _write_manifest(out_dir: Path) -> None:
    entries = {{}}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and not p.is_symlink() and p.name != "manifest.json":
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            entries[p.name] = h.hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps({{"files": entries}}, indent=2))

def _load_candidate_module():
    mod = types.ModuleType("mlr_remote_candidate")
    code = {candidate_code!r}
    exec(compile(code, "candidate.py", "exec"), mod.__dict__)
    return mod

def main() -> None:
    try:
        from mlrescurix.sdk.verifier import _run_worker_in_process, stage_kaggle_verified_outputs
        dev_dir = _resolve_input_dir(DATASET_SLUG)
        out_dir = Path("/kaggle/working")
        cand_file = Path("candidate_src.py")
        cand_file.write_text({candidate_code!r}, encoding="utf-8")
        _run_worker_in_process(
            candidate_path=cand_file,
            dev_dir=dev_dir,
            output_dir=out_dir,
            progress_path=out_dir / "progress.jsonl",
            cancel_sentinel_path=out_dir / "cancel.sentinel",
            execution_mode_override=EXECUTION_MODE_OVERRIDE,
            device_pref="auto",
            threads=THREADS,
            seed=SEED,
            compute_train_predictions=True,
        )
        stage_kaggle_verified_outputs(out_dir)
    except ImportError:
        from mlrescurix.sdk.candidate import FoldContext, format_predictions_df, bag_predictions  # type: ignore
        raise

if __name__ == "__main__":
    main()
'''


class HybridComputeRouter:
    """Routes candidate verification between local MPS/CPU (ResourceGuardian) and async Kaggle Cloud GPU."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        kaggle_runner: Optional[AsyncKaggleRunner] = None,
    ):
        self.bridge = bridge
        self.kaggle_runner = kaggle_runner or AsyncKaggleRunner(bridge)
        self.verifier = IsolatedVerifier(bridge)

    def _discover_kaggle_accounts(self) -> List[Dict[str, Any]]:
        cfg = self.bridge.config
        config_dir = cfg.repo_root / ".config"
        if not config_dir.is_dir():
            return []
        try:
            return self.kaggle_runner.discover(
                config_dir=config_dir,
                enable_secondary=cfg.compute.kaggle_enable_secondary_accounts,
            )
        except Exception:
            return []

    def _select_best_kaggle_account(
        self, accounts: Sequence[Dict[str, Any]], accelerator: str = "gpu"
    ) -> Optional[Dict[str, Any]]:
        quota_key = "tpu_hours_remaining" if accelerator == "tpu" else "gpu_hours_remaining"
        eligible = [a for a in accounts if float(a.get(quota_key, 0.0)) > 0.1]
        if not eligible:
            return None
        # Prefer compute-only secondary accounts before anchor to isolate competition submission identity
        eligible.sort(
            key=lambda a: (bool(a.get("is_anchor", False)), -float(a.get(quota_key, 0.0)))
        )
        return eligible[0]

    def decide(
        self,
        micro_pilot: Optional[MicroPilotReport] = None,
        *,
        preferred_accelerator: str = "gpu",
        required_ram_mb: Optional[int] = None,
        estimated_runtime_seconds: Optional[float] = None,
        requires_cuda: bool = False,
        kaggle_accounts_override: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> RoutingDecision:
        cfg = self.bridge.config.compute
        mode = cfg.kaggle_mode.strip().lower()
        if mode not in ("auto", "local_only", "kaggle_prefer"):
            mode = "auto"

        host = self.bridge.resource_status()
        remaining_ram = int(host.get("remaining_safe_ram_mb", 0))
        safe_budget = int(host.get("safe_worker_budget_mb", remaining_ram))
        active_leases = int(host.get("active_leases", 0))
        rec_workers = int(host.get("recommended_max_workers", 1))
        local_worker_cap = min(max(1, cfg.max_concurrent_local_workers), max(1, rec_workers))

        local_device = select_device("auto")
        local_acc = "mps" if local_device.startswith("mps") else ("cuda" if local_device.startswith("cuda") else "cpu")

        est_ram = float(
            required_ram_mb
            if required_ram_mb is not None
            else (
                micro_pilot.estimated_full_ram_mb
                if micro_pilot is not None
                else cfg.default_local_worker_ram_mb
            )
        )
        est_wall = float(
            estimated_runtime_seconds
            if estimated_runtime_seconds is not None
            else (micro_pilot.estimated_full_wall_seconds if micro_pilot is not None else 0.0)
        )

        # Adapt requested local lease RAM to measured micro-pilot RAM (+ 128 MB headroom), capped by default
        if required_ram_mb is not None:
            lease_ram_mb = int(required_ram_mb)
        elif micro_pilot is not None:
            measured_with_headroom = int(round(max(256.0, micro_pilot.estimated_full_ram_mb + 128.0)))
            lease_ram_mb = min(int(cfg.default_local_worker_ram_mb), measured_with_headroom)
        else:
            lease_ram_mb = int(cfg.default_local_worker_ram_mb)

        # Ensure safe local lease request fits when host has enough for micro-scale work
        if remaining_ram > 256 and lease_ram_mb > remaining_ram and est_ram <= remaining_ram:
            lease_ram_mb = max(256, remaining_ram)

        accounts = (
            list(kaggle_accounts_override)
            if kaggle_accounts_override is not None
            else self._discover_kaggle_accounts()
        )
        best_acct = self._select_best_kaggle_account(accounts, accelerator=preferred_accelerator)

        pilot_dict = micro_pilot.to_dict() if micro_pilot is not None else None

        if mode == "local_only":
            return RoutingDecision(
                target="local",
                reason=f"compute.kaggle_mode=local_only -> local {local_device}",
                device=local_device,
                accelerator=local_acc,
                ram_mb=min(lease_ram_mb, max(256, remaining_ram)) if remaining_ram >= 256 else lease_ram_mb,
                threads=int(cfg.default_local_worker_threads),
                micro_pilot=pilot_dict,
            )

        if mode == "kaggle_prefer":
            if best_acct is not None:
                return RoutingDecision(
                    target="kaggle",
                    reason=(
                        f"compute.kaggle_mode=kaggle_prefer -> async Kaggle {preferred_accelerator.upper()} "
                        f"on '{best_acct['username']}'"
                    ),
                    device="cuda" if preferred_accelerator == "gpu" else preferred_accelerator,
                    accelerator=preferred_accelerator,
                    ram_mb=lease_ram_mb,
                    threads=int(cfg.default_local_worker_threads),
                    kaggle_account=str(best_acct["username"]),
                    kaggle_gpu_hours_remaining=float(best_acct.get("gpu_hours_remaining", 0.0)),
                    micro_pilot=pilot_dict,
                )
            return RoutingDecision(
                target="local",
                reason="kaggle_prefer requested but no Kaggle quota/accounts available -> local fallback",
                device=local_device,
                accelerator=local_acc,
                ram_mb=lease_ram_mb,
                threads=int(cfg.default_local_worker_threads),
                micro_pilot=pilot_dict,
            )

        # mode == "auto"
        kaggle_reasons: List[str] = []
        if micro_pilot is not None and micro_pilot.oom_observed:
            kaggle_reasons.append("micro-pilot OOM on local host")
        if requires_cuda and not local_device.startswith("cuda"):
            kaggle_reasons.append("candidate requires CUDA")
        if est_ram > max(remaining_ram, 1) or est_ram > max(safe_budget, 1):
            kaggle_reasons.append(
                f"estimated RAM {est_ram:.0f} MB exceeds remaining safe host RAM {remaining_ram} MB"
            )
        if est_wall > float(cfg.default_local_worker_timeout_seconds):
            kaggle_reasons.append(
                f"estimated runtime {est_wall:.1f}s exceeds local timeout {cfg.default_local_worker_timeout_seconds}s"
            )
        if active_leases >= local_worker_cap:
            kaggle_reasons.append(
                f"active local leases ({active_leases}) reached local cap ({local_worker_cap})"
            )

        if kaggle_reasons and best_acct is not None:
            return RoutingDecision(
                target="kaggle",
                reason="; ".join(kaggle_reasons) + f" -> routing async to Kaggle '{best_acct['username']}'",
                device="cuda" if preferred_accelerator == "gpu" else preferred_accelerator,
                accelerator=preferred_accelerator,
                ram_mb=lease_ram_mb,
                threads=int(cfg.default_local_worker_threads),
                kaggle_account=str(best_acct["username"]),
                kaggle_gpu_hours_remaining=float(best_acct.get("gpu_hours_remaining", 0.0)),
                micro_pilot=pilot_dict,
            )

        reason_local = (
            f"within local host safety budget (est_ram={est_ram:.1f} MB <= {remaining_ram} MB, "
            f"est_wall={est_wall:.2f}s, device={local_device})"
        )
        if kaggle_reasons and best_acct is None:
            reason_local = f"{'; '.join(kaggle_reasons)}, but no Kaggle quota available -> local {local_device}"

        return RoutingDecision(
            target="local",
            reason=reason_local,
            device=local_device,
            accelerator=local_acc,
            ram_mb=lease_ram_mb,
            threads=int(cfg.default_local_worker_threads),
            micro_pilot=pilot_dict,
        )

    def _finalize_collected_outputs(
        self,
        *,
        candidate_id: str,
        family: str,
        modality: str,
        execution_mode: str,
        dev_dir: Path,
        labels_path: Path,
        output_dir: Path,
        metric: str,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
        higher_is_better: Optional[bool] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> VerificationReceipt:
        folds_df = pd.read_csv(dev_dir / "folds.csv")
        oof_path = output_dir / "oof_predictions.csv"
        _validate_prediction_csv(oof_path, folds_df["__mlr_row_id"].tolist(), "oof")

        train_pred_path = output_dir / "train_predictions.csv"
        if train_pred_path.is_file():
            _validate_prediction_csv(train_pred_path, folds_df["__mlr_row_id"].tolist(), "train")
        else:
            train_pred_path = None

        holdout_pred_path = output_dir / "holdout_predictions.csv"
        holdout_feat_path = dev_dir / "holdout_features.csv"
        if holdout_feat_path.is_file() and holdout_pred_path.is_file():
            h_feats = pd.read_csv(holdout_feat_path)
            _validate_prediction_csv(holdout_pred_path, h_feats["__mlr_row_id"].tolist(), "holdout")
        elif not holdout_pred_path.is_file():
            holdout_pred_path = None

        summary: Dict[str, Any] = {}
        summary_path = output_dir / "worker_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

        latency_ms = int(summary.get("latency_ms") or 0)
        peak_rss_bytes = int(summary.get("peak_rss_bytes") or 0)

        eval_res = self.bridge.evaluate_predictions(
            candidate_id=candidate_id,
            metric=metric,
            labels_path=labels_path,
            predictions_path=oof_path,
            split_kind="oof",
            train_predictions_path=train_pred_path,
            positive_label=positive_label,
            threshold=threshold,
            higher_is_better=higher_is_better,
            latency_ms=latency_ms,
            peak_rss_bytes=peak_rss_bytes,
        )

        cv_contract = json.loads((dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
        forensics = extract_error_forensics(
            labels=labels_path,
            oof_predictions=oof_path,
            dev_features=dev_dir / "train.csv",
            target_column=str(cv_contract["target_column"]),
        )
        forensics_path = output_dir / "error_forensics.json"
        forensics_path.write_text(json.dumps(forensics, indent=2), encoding="utf-8")

        progress_path = output_dir / "progress.jsonl"
        sink = ProgressSink(path=progress_path, candidate_id=candidate_id)
        sink.verified(
            score=float(eval_res["score"]),
            metric=str(eval_res["metric_name"]),
            eval_id=eval_res["eval_id"],
            fold_std=eval_res.get("fold_std"),
            train_val_gap=eval_res.get("train_val_gap"),
            latency_ms=latency_ms,
            peak_rss_bytes=peak_rss_bytes,
        )

        meta = dict(summary.get("metadata") or {})
        meta.update(extra_metadata or {})

        return VerificationReceipt(
            candidate_id=str(summary.get("candidate_id") or candidate_id),
            family=str(summary.get("family") or family),
            modality=str(summary.get("modality") or modality),
            execution_mode=str(summary.get("execution_mode") or execution_mode),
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
            latency_ms=latency_ms,
            peak_rss_bytes=peak_rss_bytes,
            oof_predictions_path=oof_path,
            holdout_predictions_path=holdout_pred_path,
            train_predictions_path=train_pred_path,
            progress_path=progress_path,
            error_forensics_path=forensics_path,
            error_forensics=forensics,
            artifacts=dict(summary.get("artifacts") or {}),
            metadata=meta,
        )

    async def execute_on_kaggle_async(
        self,
        *,
        candidate_id: str,
        candidate_path: Path | str,
        dev_dir: Path | str,
        labels_path: Path | str,
        output_dir: Path | str,
        metric: str,
        accelerator: str = "gpu",
        execution_mode: Optional[str] = None,
        seed: int = 42,
        threads: int = 2,
        poll_interval_seconds: float = 5.0,
        timeout_seconds: float = 1800.0,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
        higher_is_better: Optional[bool] = None,
        mock_path: Optional[Path | str] = None,
        family: str = "custom",
        modality: str = "tabular",
    ) -> VerificationReceipt:
        """Non-blocking async Kaggle GPU/TPU execution + manifest SHA-256 + Rust OOF evaluation."""
        cand_p = Path(candidate_path).resolve()
        dev_p = Path(dev_dir).resolve()
        lbl_p = Path(labels_path).resolve()
        out_p = Path(output_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        _assert_dev_dir_isolated(dev_p)

        cfg = self.bridge.config.compute
        sync_res = await asyncio.to_thread(
            self.kaggle_runner.sync_dev_dataset,
            dev_p,
            allow_secondary=cfg.kaggle_enable_secondary_accounts,
            mock_path=mock_path,
        )
        dataset_slug = str(sync_res["dataset_slug"])

        cand_code = cand_p.read_text(encoding="utf-8")
        wrapper_script = out_p / f"kaggle_entry_{candidate_id}.py"
        wrapper_script.write_text(
            _render_kaggle_candidate_script(
                candidate_code=cand_code,
                dataset_slug=dataset_slug,
                execution_mode=execution_mode,
                seed=seed,
                threads=threads,
            ),
            encoding="utf-8",
        )

        submit_res = await asyncio.to_thread(
            self.kaggle_runner.submit_async,
            wrapper_script,
            accelerator=accelerator,
            dataset_sources=[dataset_slug],
            enable_internet=True,
            allow_secondary=cfg.kaggle_enable_secondary_accounts,
            mock_path=mock_path,
        )
        job_id = str(submit_res["job_id"])
        lease_token = str(submit_res["lease_token"])

        deadline = asyncio.get_running_loop().time() + float(timeout_seconds)
        while True:
            st = await asyncio.to_thread(self.kaggle_runner.status, job_id, mock_path=mock_path)
            state = str(st["state"]).lower()
            if state == "complete":
                collect_res = await asyncio.to_thread(
                    self.kaggle_runner.collect,
                    job_id,
                    out_p,
                    lease_token=lease_token,
                    mock_path=mock_path,
                )
                break
            if state in ("failed", "cancelled", "cancel_requested"):
                raise RuntimeError(
                    f"Kaggle job '{job_id}' ended in state '{state}': {st.get('error')}"
                )
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"Timed out awaiting Kaggle job '{job_id}' (state={state})")
            await asyncio.sleep(max(0.02, float(poll_interval_seconds)))

        return self._finalize_collected_outputs(
            candidate_id=candidate_id,
            family=family,
            modality=modality,
            execution_mode=execution_mode or "kfold_bag",
            dev_dir=dev_p,
            labels_path=lbl_p,
            output_dir=out_p,
            metric=metric,
            positive_label=positive_label,
            threshold=threshold,
            higher_is_better=higher_is_better,
            extra_metadata={
                "compute_target": "kaggle",
                "kaggle_job_id": job_id,
                "kaggle_account": submit_res.get("account_username"),
                "dataset_slug": dataset_slug,
                "manifest_sha256": collect_res.get("manifest_sha256"),
            },
        )

    async def reattach_running_jobs(
        self,
        *,
        dev_dir: Path | str,
        labels_path: Path | str,
        output_root: Path | str,
        metric: str,
        poll_interval_seconds: float = 5.0,
        timeout_seconds: float = 600.0,
        mock_path: Optional[Path | str] = None,
    ) -> List[Dict[str, Any]]:
        """Reattach to active `kaggle_jobs` after crash/resume, collect outputs, and evaluate OOF."""
        dev_p = Path(dev_dir).resolve()
        lbl_p = Path(labels_path).resolve()
        out_root = Path(output_root).resolve()
        _assert_dev_dir_isolated(dev_p)

        jobs = self.bridge.list_kaggle_jobs()
        active_jobs = [
            j
            for j in jobs
            if str(j.get("state", "")).lower() in ("submitted", "queued", "running")
        ]
        results: List[Dict[str, Any]] = []
        for job in active_jobs:
            job_id = str(job["job_id"])
            lease_token = str(job.get("lease_token") or "")
            dest_dir = out_root / f"reattached_{job_id}"
            dest_dir.mkdir(parents=True, exist_ok=True)
            deadline = asyncio.get_running_loop().time() + float(timeout_seconds)
            while True:
                st = await asyncio.to_thread(
                    self.kaggle_runner.status, job_id, mock_path=mock_path
                )
                state = str(st["state"]).lower()
                if state == "complete":
                    collect_res = await asyncio.to_thread(
                        self.kaggle_runner.collect,
                        job_id,
                        dest_dir,
                        lease_token=lease_token or None,
                        mock_path=mock_path,
                    )
                    cand_id = f"kaggle_{job_id}"
                    receipt = self._finalize_collected_outputs(
                        candidate_id=cand_id,
                        family="kaggle_reattached",
                        modality="custom",
                        execution_mode="kfold_bag",
                        dev_dir=dev_p,
                        labels_path=lbl_p,
                        output_dir=dest_dir,
                        metric=metric,
                        extra_metadata={
                            "compute_target": "kaggle_reattached",
                            "kaggle_job_id": job_id,
                            "manifest_sha256": collect_res.get("manifest_sha256"),
                        },
                    )
                    results.append(
                        {
                            "job_id": job_id,
                            "status": "collected",
                            "eval_id": receipt.eval_id,
                            "cv_score": receipt.cv_score,
                            "output_dir": str(dest_dir),
                        }
                    )
                    break
                if state in ("failed", "cancelled", "cancel_requested"):
                    results.append(
                        {"job_id": job_id, "status": state, "error": st.get("error")}
                    )
                    break
                if asyncio.get_running_loop().time() >= deadline:
                    results.append({"job_id": job_id, "status": "timeout", "last_state": state})
                    break
                await asyncio.sleep(max(0.02, float(poll_interval_seconds)))
        return results

    async def execute_candidate(
        self,
        *,
        candidate_id: str,
        candidate_path: Path | str,
        dev_dir: Path | str,
        labels_path: Path | str,
        output_dir: Path | str,
        metric: str,
        run_pilot: bool = True,
        execution_target: str = "auto",  # "auto" | "local" | "kaggle"
        execution_mode: Optional[str] = None,
        ram_mb: Optional[int] = None,
        threads: Optional[int] = None,
        preferred_accelerator: str = "gpu",
        requires_cuda: bool = False,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
        higher_is_better: Optional[bool] = None,
        cancel_sentinel: Optional[CancelSentinel] = None,
        kaggle_mock_path: Optional[Path | str] = None,
        kaggle_poll_interval: float = 5.0,
        kaggle_timeout_seconds: float = 1800.0,
    ) -> tuple[VerificationReceipt, RoutingDecision]:
        """Run optional micro-pilot gate, route compute, and return authoritative VerificationReceipt."""
        cand_p = Path(candidate_path).resolve()
        dev_p = Path(dev_dir).resolve()
        lbl_p = Path(labels_path).resolve()
        out_p = Path(output_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)

        pilot_report: Optional[MicroPilotReport] = None
        if run_pilot:
            pilot_report = await asyncio.to_thread(
                run_micro_pilot,
                cand_p,
                dev_p,
                output_dir=out_p / "micro_pilot",
                bridge=self.bridge,
                threads=threads,
            )

        decision = self.decide(
            pilot_report,
            preferred_accelerator=preferred_accelerator,
            required_ram_mb=ram_mb,
            requires_cuda=requires_cuda,
        )
        if execution_target in ("local", "kaggle"):
            decision.target = execution_target
            decision.reason = f"explicit execution_target={execution_target}"

        if decision.target == "kaggle":
            receipt = await self.execute_on_kaggle_async(
                candidate_id=candidate_id,
                candidate_path=cand_p,
                dev_dir=dev_p,
                labels_path=lbl_p,
                output_dir=out_p,
                metric=metric,
                accelerator=decision.accelerator if decision.accelerator in ("gpu", "tpu", "cpu") else "gpu",
                execution_mode=execution_mode,
                threads=threads or decision.threads,
                poll_interval_seconds=kaggle_poll_interval,
                timeout_seconds=kaggle_timeout_seconds,
                positive_label=positive_label,
                threshold=threshold,
                higher_is_better=higher_is_better,
                mock_path=kaggle_mock_path,
                family=pilot_report.family if pilot_report else "custom",
                modality=pilot_report.modality if pilot_report else "tabular",
            )
            receipt.metadata["routing_decision"] = decision.to_dict()
            return receipt, decision

        receipt = await asyncio.to_thread(
            self.verifier.verify,
            candidate_path=cand_p,
            dev_dir=dev_p,
            labels_path=lbl_p,
            output_dir=out_p,
            metric=metric,
            execution_mode=execution_mode,
            ram_mb=ram_mb if ram_mb is not None else decision.ram_mb,
            threads=threads if threads is not None else decision.threads,
            device=decision.device,
            positive_label=positive_label,
            threshold=threshold,
            higher_is_better=higher_is_better,
            cancel_sentinel=cancel_sentinel,
            evaluate_holdout=False,
        )
        receipt.metadata["routing_decision"] = decision.to_dict()
        return receipt, decision
