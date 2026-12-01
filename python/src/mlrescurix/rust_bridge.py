"""Typed Python wrapper over the compiled `mlrescurix-harness` Rust control spine."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import MLRescurixConfig, load_config


def find_harness_binary(
    custom_path: Optional[Path | str] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    if custom_path is not None:
        p = Path(custom_path)
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
        raise FileNotFoundError(f"Requested mlrescurix-harness binary not found/executable: {p}")

    env_bin = os.environ.get("MLRESCURIX_HARNESS_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()

    root = repo_root or load_config().repo_root
    candidates = [
        root / "target" / "release" / "mlrescurix-harness",
        root / "target" / "debug" / "mlrescurix-harness",
    ]
    existing = [c.resolve() for c in candidates if c.is_file() and os.access(c, os.X_OK)]
    if existing:
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return existing[0]

    which_bin = shutil.which("mlrescurix-harness")
    if which_bin:
        return Path(which_bin).resolve()

    raise FileNotFoundError(
        "mlrescurix-harness binary not found. Build it with 'cargo build --locked --offline -p mlrescurix-harness'."
    )


class RustHarnessBridge:
    """Thin, safe subprocess bridge to the deterministic Rust control plane."""

    def __init__(
        self,
        state_dir: Optional[Path | str] = None,
        project_id: str = "default",
        config: Optional[MLRescurixConfig] = None,
        binary_path: Optional[Path | str] = None,
    ):
        self.config = config or load_config(state_dir=Path(state_dir) if state_dir else None)
        self.state_dir = Path(state_dir).resolve() if state_dir else self.config.state_dir
        self.project_id = project_id
        self.binary = find_harness_binary(binary_path, repo_root=self.config.repo_root)

    def _run_json(self, args: Sequence[str], timeout_seconds: float = 120.0) -> Dict[str, Any]:
        env = os.environ.copy()
        if self.config.provider.api_key:
            key_var = {
                "deploy": "DEPLOY_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
            }.get(self.config.provider.provider, "DEPLOY_API_KEY")
            env.setdefault(key_var, self.config.provider.api_key)
        if self.config.provider.access_key_id:
            env.setdefault("DEPLOY_ACCESS_KEY_ID", self.config.provider.access_key_id)
        if self.config.search.api_key:
            env.setdefault("DEEPSEEK_API_KEY", self.config.search.api_key)
        env.setdefault("M2_PROVIDER", self.config.provider.provider)
        env.setdefault("M2_BASE_URL", self.config.provider.base_url)
        env.setdefault("M2_MODEL_NAME", self.config.provider.model)
        env.setdefault("M2_REQUESTS_PER_SECOND", str(self.config.provider.requests_per_second))

        proc = subprocess.run(
            [str(self.binary), *args],
            cwd=str(self.config.repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if proc.returncode != 0:
            err = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            raise RuntimeError(f"mlrescurix-harness {args[0]} failed: {err}")
        return json.loads(proc.stdout)

    def init_state(self) -> Dict[str, Any]:
        return self._run_json(["init-state", "--state", str(self.state_dir)])

    def capabilities(self) -> Dict[str, Any]:
        return self._run_json(["capabilities"])

    def resource_status(self) -> Dict[str, Any]:
        return self._run_json(["resource-status", "--state", str(self.state_dir)])

    def acquire_lease(
        self,
        role: str,
        ram_mb: int,
        threads: int = 2,
        device: str = "cpu",
        pid: Optional[int] = None,
        ttl_ms: int = 600_000,
    ) -> Dict[str, Any]:
        args = [
            "acquire-lease",
            "--state", str(self.state_dir),
            "--project", self.project_id,
            "--role", role,
            "--ram-mb", str(ram_mb),
            "--threads", str(threads),
            "--device", device,
            "--ttl-ms", str(ttl_ms),
        ]
        if pid is not None:
            args.extend(["--pid", str(pid)])
        return self._run_json(args)

    def release_lease(self, lease_id: str) -> Dict[str, Any]:
        return self._run_json([
            "release-lease",
            "--state", str(self.state_dir),
            "--lease-id", lease_id,
        ])

    def chat(
        self,
        messages: List[Dict[str, Any]],
        request_id: str,
        role: str = "director",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        model: Optional[str] = None,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model or self.config.provider.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools

        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(payload, tf)
            req_file = Path(tf.name)
        try:
            args = [
                "gateway-chat",
                "--state", str(self.state_dir),
                "--project", self.project_id,
                "--role", role,
                "--request-id", request_id,
                "--request", str(req_file),
            ]
            if mock_path is not None:
                args.extend(["--mock", str(mock_path)])
            return self._run_json(args, timeout_seconds=120.0)
        finally:
            req_file.unlink(missing_ok=True)

    def web_search(
        self,
        query: str,
        max_results: int = 5,
        forbidden_tokens: Optional[Sequence[str]] = None,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        args = [
            "web-search",
            "--state", str(self.state_dir),
            "--project", self.project_id,
            "--query", query,
            "--max-results", str(max_results),
        ]
        for tok in forbidden_tokens or ():
            args.extend(["--forbidden-token", tok])
        if mock_path is not None:
            args.extend(["--mock", str(mock_path)])
        return self._run_json(args, timeout_seconds=60.0)

    def seal_data(
        self,
        input_path: Path | str,
        target_column: str,
        strategy: str = "auto",
        n_folds: int = 5,
        holdout_fraction: float = 0.15,
        purge_gap: int = 0,
        seed: int = 42,
        id_column: Optional[str] = None,
        group_column: Optional[str] = None,
        time_column: Optional[str] = None,
        train_file: Optional[str] = None,
        output_dir: Optional[Path | str] = None,
        fail_on_leakage: bool = False,
    ) -> Dict[str, Any]:
        args = [
            "seal-data",
            "--state", str(self.state_dir),
            "--project", self.project_id,
            "--input", str(input_path),
            "--target-column", target_column,
            "--strategy", strategy,
            "--n-folds", str(n_folds),
            "--holdout-fraction", str(holdout_fraction),
            "--purge-gap", str(purge_gap),
            "--seed", str(seed),
        ]
        if id_column:
            args.extend(["--id-column", id_column])
        if group_column:
            args.extend(["--group-column", group_column])
        if time_column:
            args.extend(["--time-column", time_column])
        if train_file:
            args.extend(["--train-file", train_file])
        if output_dir is not None:
            args.extend(["--output-dir", str(output_dir)])
        if fail_on_leakage:
            args.append("--fail-on-leakage")
        return self._run_json(args, timeout_seconds=120.0)

    def evaluate_predictions(
        self,
        candidate_id: str,
        metric: str,
        labels_path: Path | str,
        predictions_path: Path | str,
        split_kind: str = "oof",
        train_predictions_path: Optional[Path | str] = None,
        custom_metric_path: Optional[Path | str] = None,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
        higher_is_better: Optional[bool] = None,
        latency_ms: Optional[int] = None,
        peak_rss_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        args = [
            "evaluate",
            "--state", str(self.state_dir),
            "--project", self.project_id,
            "--candidate-id", candidate_id,
            "--split-kind", split_kind,
            "--metric", metric,
            "--labels", str(labels_path),
            "--predictions", str(predictions_path),
        ]
        if train_predictions_path is not None:
            args.extend(["--train-predictions", str(train_predictions_path)])
        if custom_metric_path is not None:
            args.extend(["--custom-metric", str(custom_metric_path)])
        if positive_label is not None:
            args.extend(["--positive-label", positive_label])
        if threshold is not None:
            args.extend(["--threshold", str(threshold)])
        if higher_is_better is not None:
            args.extend(["--higher-is-better", "true" if higher_is_better else "false"])
        if latency_ms is not None:
            args.extend(["--latency-ms", str(latency_ms)])
        if peak_rss_bytes is not None:
            args.extend(["--peak-rss-bytes", str(peak_rss_bytes)])
        return self._run_json(args, timeout_seconds=120.0)

    def kaggle_discover(
        self,
        config_dir: Optional[Path | str] = None,
        enable_secondary: bool = False,
    ) -> List[Dict[str, Any]]:
        args = ["kaggle-discover", "--state", str(self.state_dir)]
        if config_dir is not None:
            args.extend(["--config-dir", str(config_dir)])
        if enable_secondary:
            args.append("--enable-secondary")
        return self._run_json(args, timeout_seconds=30.0).get("accounts", [])

    def kaggle_sync_dataset(
        self,
        source_dir: Path | str,
        account_username: Optional[str] = None,
        allow_secondary: bool = False,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        args = [
            "kaggle-sync-dataset",
            "--state", str(self.state_dir),
            "--source-dir", str(source_dir),
        ]
        if account_username:
            args.extend(["--account", account_username])
        if allow_secondary:
            args.append("--allow-secondary")
        if mock_path is not None:
            args.extend(["--mock", str(mock_path)])
        return self._run_json(args, timeout_seconds=300.0)

    def kaggle_submit(
        self,
        script_path: Path | str,
        accelerator: str = "gpu",
        dataset_sources: Optional[Sequence[str]] = None,
        competition_sources: Optional[Sequence[str]] = None,
        extra_files: Optional[Sequence[Path | str]] = None,
        enable_internet: bool = True,
        allow_secondary: bool = False,
        job_id: Optional[str] = None,
        title: Optional[str] = None,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        args = [
            "kaggle-submit",
            "--state", str(self.state_dir),
            "--project", self.project_id,
            "--script", str(script_path),
            "--accelerator", accelerator,
            "--enable-internet", "true" if enable_internet else "false",
        ]
        if job_id:
            args.extend(["--job-id", job_id])
        if title:
            args.extend(["--title", title])
        if allow_secondary:
            args.append("--allow-secondary")
        for ds in dataset_sources or ():
            args.extend(["--dataset", ds])
        for comp in competition_sources or ():
            args.extend(["--competition", comp])
        for ef in extra_files or ():
            args.extend(["--extra-file", str(ef)])
        if mock_path is not None:
            args.extend(["--mock", str(mock_path)])
        return self._run_json(args, timeout_seconds=120.0)

    def kaggle_status(
        self,
        job_id: str,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        args = [
            "kaggle-status",
            "--state", str(self.state_dir),
            "--job-id", job_id,
        ]
        if mock_path is not None:
            args.extend(["--mock", str(mock_path)])
        return self._run_json(args, timeout_seconds=60.0)

    def kaggle_collect(
        self,
        job_id: str,
        dest_dir: Path | str,
        lease_token: Optional[str] = None,
        mock_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        args = [
            "kaggle-collect",
            "--state", str(self.state_dir),
            "--job-id", job_id,
            "--dest-dir", str(dest_dir),
        ]
        if lease_token:
            args.extend(["--lease-token", lease_token])
        if mock_path is not None:
            args.extend(["--mock", str(mock_path)])
        return self._run_json(args, timeout_seconds=180.0)

    def kaggle_cancel(self, job_id: str) -> Dict[str, Any]:
        return self._run_json(
            ["kaggle-cancel", "--state", str(self.state_dir), "--job-id", job_id],
            timeout_seconds=30.0,
        )

    def _run_json_with_payload(
        self,
        subcommand: str,
        payload: Any,
        extra_args: Sequence[str] = (),
        timeout_seconds: float = 60.0,
    ) -> Dict[str, Any]:
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(payload, tf)
            payload_file = Path(tf.name)
        try:
            args = [
                subcommand,
                "--state",
                str(self.state_dir),
                *extra_args,
                "--payload",
                str(payload_file),
            ]
            return self._run_json(args, timeout_seconds=timeout_seconds)
        finally:
            payload_file.unlink(missing_ok=True)

    def reap_stale_leases(self) -> Dict[str, Any]:
        return self._run_json(["reap-leases", "--state", str(self.state_dir)], timeout_seconds=30.0)

    def recover_state(self) -> Dict[str, Any]:
        return self._run_json(
            ["recover-state", "--state", str(self.state_dir), "--project", self.project_id],
            timeout_seconds=30.0,
        )

    def register_candidate(
        self,
        candidate_id: str,
        family: str,
        modality: str,
        source_sha256: str,
        *,
        branch_id: str = "main",
        spec_json: Optional[Dict[str, Any]] = None,
        oof_path: Optional[str] = None,
        oof_sha256: Optional[str] = None,
        status: str = "registered",
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "register-candidate",
            {
                "candidate_id": candidate_id,
                "project_id": self.project_id,
                "branch_id": branch_id,
                "family": family,
                "modality": modality,
                "source_sha256": source_sha256,
                "spec_json": spec_json or {},
                "oof_path": oof_path,
                "oof_sha256": oof_sha256,
                "status": status,
            },
        )

    def list_evaluations(
        self,
        split_kind: Optional[str] = "oof",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        args = [
            "list-evaluations",
            "--state",
            str(self.state_dir),
            "--project",
            self.project_id,
            "--limit",
            str(limit),
        ]
        if split_kind is not None:
            args.extend(["--split-kind", split_kind])
        return self._run_json(args).get("evaluations", [])

    def update_evaluation_critic(
        self,
        eval_id: str,
        critic_status: str,
        critic_json: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "update-evaluation-critic",
            critic_json,
            extra_args=["--eval-id", eval_id, "--critic-status", critic_status],
        )

    def upsert_director(
        self,
        director_id: str,
        track_name: str,
        paradigm_focus: str,
        workspace_dir: Path | str,
        *,
        status: str = "running",
        turn_epoch: int = 0,
        budget_json: Optional[Dict[str, Any]] = None,
        last_report_json: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "upsert-director",
            {
                "director_id": director_id,
                "project_id": self.project_id,
                "track_name": track_name,
                "paradigm_focus": paradigm_focus,
                "workspace_dir": str(workspace_dir),
                "status": status,
                "turn_epoch": int(turn_epoch),
                "budget_json": budget_json or {},
                "last_report_json": last_report_json,
            },
        )

    def get_director(self, director_id: str) -> Optional[Dict[str, Any]]:
        return self._run_json(
            ["get-director", "--state", str(self.state_dir), "--director-id", director_id]
        )

    def list_directors(self) -> List[Dict[str, Any]]:
        return self._run_json(
            ["list-directors", "--state", str(self.state_dir), "--project", self.project_id]
        ).get("directors", [])

    def enqueue_directive(
        self,
        director_id: str,
        directive_text: str,
        *,
        min_epoch: int = 0,
        directive_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "enqueue-directive",
            {
                "directive_id": directive_id,
                "director_id": director_id,
                "project_id": self.project_id,
                "min_epoch": int(min_epoch),
                "directive_text": directive_text,
            },
        )

    def consume_directives(self, director_id: str, epoch: int) -> List[Dict[str, Any]]:
        return self._run_json(
            [
                "consume-directives",
                "--state",
                str(self.state_dir),
                "--director-id",
                director_id,
                "--epoch",
                str(epoch),
            ]
        ).get("directives", [])

    def list_directives(self, director_id: str) -> List[Dict[str, Any]]:
        return self._run_json(
            ["list-directives", "--state", str(self.state_dir), "--director-id", director_id]
        ).get("directives", [])

    def record_event(
        self,
        role: str,
        event_type: str,
        payload_json: Optional[Dict[str, Any]] = None,
        *,
        director_id: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "record-event",
            {
                "event_id": event_id,
                "project_id": self.project_id,
                "director_id": director_id,
                "role": role,
                "event_type": event_type,
                "payload_json": payload_json or {},
            },
        )

    def list_events(
        self,
        director_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        args = [
            "list-events",
            "--state",
            str(self.state_dir),
            "--project",
            self.project_id,
            "--limit",
            str(limit),
        ]
        if director_id is not None:
            args.extend(["--director-id", director_id])
        return self._run_json(args).get("events", [])

    def save_checkpoint(
        self,
        state_json: Dict[str, Any],
        *,
        director_id: Optional[str] = None,
        turn_epoch: int = 0,
        candidate_id: Optional[str] = None,
        eval_id: Optional[str] = None,
        source_sha256: Optional[str] = None,
        workspace_snapshot_dir: Optional[Path | str] = None,
        checkpoint_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "save-checkpoint",
            {
                "checkpoint_id": checkpoint_id,
                "project_id": self.project_id,
                "director_id": director_id,
                "turn_epoch": int(turn_epoch),
                "candidate_id": candidate_id,
                "eval_id": eval_id,
                "source_sha256": source_sha256,
                "state_json": state_json,
                "workspace_snapshot_dir": (
                    str(workspace_snapshot_dir) if workspace_snapshot_dir is not None else None
                ),
            },
        )

    def get_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        return self._run_json(
            ["get-checkpoint", "--state", str(self.state_dir), "--checkpoint-id", checkpoint_id]
        )

    def list_checkpoints(self, director_id: Optional[str] = None) -> List[Dict[str, Any]]:
        args = [
            "list-checkpoints",
            "--state",
            str(self.state_dir),
            "--project",
            self.project_id,
        ]
        if director_id is not None:
            args.extend(["--director-id", director_id])
        return self._run_json(args).get("checkpoints", [])

    def register_artifact(
        self,
        kind: str,
        path: Path | str,
        sha256: str,
        summary: str,
        producer: str,
        *,
        director_id: Optional[str] = None,
        candidate_id: Optional[str] = None,
        artifact_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "register-artifact",
            {
                "artifact_id": artifact_id,
                "project_id": self.project_id,
                "director_id": director_id,
                "candidate_id": candidate_id,
                "kind": kind,
                "path": str(path),
                "sha256": sha256,
                "summary": summary,
                "producer": producer,
            },
        )

    def list_artifacts(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        args = [
            "list-artifacts",
            "--state",
            str(self.state_dir),
            "--project",
            self.project_id,
        ]
        if kind is not None:
            args.extend(["--kind", kind])
        return self._run_json(args).get("artifacts", [])

    def record_lineage(
        self,
        candidate_id: str,
        mutation_kind: str,
        hypothesis_summary: str,
        diff_sha256: str,
        *,
        director_id: Optional[str] = None,
        parent_candidate_id: Optional[str] = None,
        eval_id: Optional[str] = None,
        cv_score: Optional[float] = None,
        delta_cv_score: Optional[float] = None,
        verdict: str = "pending",
    ) -> Dict[str, Any]:
        return self._run_json_with_payload(
            "record-lineage",
            {
                "candidate_id": candidate_id,
                "project_id": self.project_id,
                "director_id": director_id,
                "parent_candidate_id": parent_candidate_id,
                "mutation_kind": mutation_kind,
                "hypothesis_summary": hypothesis_summary,
                "diff_sha256": diff_sha256,
                "eval_id": eval_id,
                "cv_score": cv_score,
                "delta_cv_score": delta_cv_score,
                "verdict": verdict,
            },
        )

    def list_lineage(self) -> List[Dict[str, Any]]:
        return self._run_json(
            ["list-lineage", "--state", str(self.state_dir), "--project", self.project_id]
        ).get("lineage", [])

    def replace_apex(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return self._run_json_with_payload(
            "replace-apex",
            entries,
            extra_args=["--project", self.project_id],
        ).get("apex", [])

    def list_apex(self) -> List[Dict[str, Any]]:
        return self._run_json(
            ["list-apex", "--state", str(self.state_dir), "--project", self.project_id]
        ).get("apex", [])

    def list_kaggle_jobs(self) -> List[Dict[str, Any]]:
        return self._run_json(
            ["list-kaggle-jobs", "--state", str(self.state_dir), "--project", self.project_id]
        ).get("kaggle_jobs", [])

    def verify_bundle(
        self,
        bundle_dir: Path | str,
        project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        args = [
            "verify-bundle",
            "--state",
            str(self.state_dir),
            "--bundle-dir",
            str(bundle_dir),
        ]
        proj = project_id if project_id is not None else self.project_id
        if proj:
            args.extend(["--project", proj])
        return self._run_json(args, timeout_seconds=60.0)

    def list_bundles(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        args = ["list-bundles", "--state", str(self.state_dir)]
        proj = project_id if project_id is not None else self.project_id
        if proj:
            args.extend(["--project", proj])
        return self._run_json(args, timeout_seconds=30.0).get("bundles", [])
