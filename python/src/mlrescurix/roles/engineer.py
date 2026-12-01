"""Fresh-context MLEngineerSubagent authoring custom Python candidates under IsolatedVerifier."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from ..agent.artifacts import ArtifactRegistry, file_sha256
from ..agent.lineage import LineageGraph
from ..agent.react_loop import MockPathProvider, ReActResult, ToolRegistry, run_react_loop
from ..agent.skills import SkillLoader
from ..compute import HybridComputeRouter, run_micro_pilot
from ..rust_bridge import RustHarnessBridge
from ..sdk.verifier import IsolatedVerifier, VerificationReceipt

ENGINEER_SYSTEM_PROMPT = """You are MLRescurix's MLEngineerSubagent.
You write bespoke, problem-agnostic Python ML pipelines directly under the Universal Candidate v3 contract (`fit_fold(ctx)` + `predict(model, features_df, ctx)` or `BaseCandidate`).
Strict rules:
1. Never access `lockbox/`, `holdout_labels.csv`, or `dev_labels.csv` directly. Read only `dev/`.
2. Fit all preprocessing, scalers, tokenizers, and target encoders strictly on `ctx.train_df`.
3. Never evaluate on holdout; verify exclusively via `verify_candidate` (which runs IsolatedVerifier on OOF CV).
4. Load `SKILL.md` playbooks or call `web_search` whenever you need specialized techniques."""


@dataclass
class EngineerOutcome:
    """Structured result emitted by an `MLEngineerSubagent` execution."""

    candidate_id: str
    director_id: str
    family: str
    modality: str
    source_path: Path
    source_sha256: str
    eval_id: Optional[str]
    cv_score: Optional[float]
    fold_std: Optional[float]
    train_val_gap: Optional[float]
    higher_is_better: bool
    oof_predictions_path: Optional[Path]
    holdout_predictions_path: Optional[Path]
    error_forensics_path: Optional[Path]
    error_forensics: Dict[str, Any]
    receipt: Optional[VerificationReceipt]
    turns_used: int
    final_text: str
    status: str


class MLEngineerSubagent:
    """Authors and verifies a custom Python candidate inside an isolated track candidate workspace."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        skill_loader: SkillLoader,
        artifact_registry: ArtifactRegistry,
        lineage: LineageGraph,
        *,
        dev_dir: Path | str,
        labels_path: Path | str,
        metric: str,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
        higher_is_better: Optional[bool] = None,
    ):
        self.bridge = bridge
        self.skills = skill_loader
        self.artifacts = artifact_registry
        self.lineage = lineage
        self.dev_dir = Path(dev_dir).resolve()
        self.labels_path = Path(labels_path).resolve()
        self.metric = metric
        self.positive_label = positive_label
        self.threshold = threshold
        self.higher_is_better = higher_is_better
        self.verifier = IsolatedVerifier(bridge)
        self.compute_router = HybridComputeRouter(bridge)

    def _safe_candidate_path(self, workspace_dir: Path, rel_path: str) -> Path:
        candidate = (workspace_dir / rel_path).resolve()
        if workspace_dir not in candidate.parents and candidate != workspace_dir:
            raise PermissionError(f"Path '{rel_path}' escapes candidate workspace")
        if "lockbox" in candidate.parts or candidate.name in ("holdout_labels.csv", "dev_labels.csv"):
            raise PermissionError(f"Lockbox guard blocked path '{rel_path}'")
        return candidate

    async def run(
        self,
        *,
        director_id: str,
        candidate_id: str,
        track_workspace_dir: Path | str,
        task_brief: str,
        parent_candidate_id: Optional[str] = None,
        parent_source_path: Optional[Path | str] = None,
        mutation_kind: str = "initial",
        hypothesis_summary: str = "",
        data_dossier: Optional[Dict[str, Any]] = None,
        forbidden_tokens: Sequence[str] = (),
        max_turns: Optional[int] = None,
        search_mock_path: Optional[Path | str] = None,
        mock_path_provider: Optional[MockPathProvider] = None,
    ) -> EngineerOutcome:
        track_ws = Path(track_workspace_dir).resolve()
        cand_ws = (track_ws / "candidates" / candidate_id).resolve()
        cand_ws.mkdir(parents=True, exist_ok=True)
        out_dir = cand_ws / "verified_run"
        out_dir.mkdir(parents=True, exist_ok=True)

        last_receipt: Optional[VerificationReceipt] = None
        last_source_path: Optional[Path] = None

        registry = ToolRegistry()

        def inspect_dev_schema() -> Dict[str, Any]:
            cv_contract = json.loads((self.dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
            train_head = pd.read_csv(self.dev_dir / "train.csv", nrows=5)
            return {
                "dev_dir": str(self.dev_dir),
                "cv_contract": cv_contract,
                "columns": list(train_head.columns),
                "dtypes": {c: str(train_head[c].dtype) for c in train_head.columns},
                "sample_rows_count": len(train_head),
            }

        def list_skills() -> List[Dict[str, str]]:
            return self.skills.list_skills()

        def load_skill(name: str) -> str:
            return self.skills.load_skill(name)

        def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
            return self.bridge.web_search(
                query=query,
                max_results=max_results,
                forbidden_tokens=list(forbidden_tokens),
                mock_path=search_mock_path,
            )

        def write_candidate_code(filename: str, code: str) -> Dict[str, Any]:
            nonlocal last_source_path
            target = self._safe_candidate_path(cand_ws, filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(code, encoding="utf-8")
            last_source_path = target
            return {"written": str(target), "sha256": file_sha256(target)}

        def read_workspace_file(filename: str) -> str:
            target = self._safe_candidate_path(cand_ws, filename)
            if not target.is_file():
                raise FileNotFoundError(f"Workspace file not found: {filename}")
            return target.read_text(encoding="utf-8")

        async def run_pilot(
            filename: str = "candidate.py",
            max_probe_rows: int = 256,
            probe_folds: int = 1,
            device: str = "auto",
        ) -> Dict[str, Any]:
            cand_file = self._safe_candidate_path(cand_ws, filename)
            if not cand_file.is_file():
                raise FileNotFoundError(f"Candidate script not found: {cand_file}")
            report = await asyncio.to_thread(
                run_micro_pilot,
                cand_file,
                self.dev_dir,
                output_dir=out_dir / "micro_pilot",
                bridge=self.bridge,
                max_probe_rows=max_probe_rows,
                probe_folds=probe_folds,
                device=device,
            )
            decision = self.compute_router.decide(report)
            return {"micro_pilot": report.to_dict(), "routing_decision": decision.to_dict()}

        async def verify_candidate(
            filename: str = "candidate.py",
            execution_mode: Optional[str] = None,
            threads: Optional[int] = None,
            ram_mb: Optional[int] = None,
            execution_target: Optional[str] = None,
            run_pilot_gate: bool = True,
            requires_cuda: bool = False,
        ) -> Dict[str, Any]:
            nonlocal last_receipt, last_source_path
            cand_file = self._safe_candidate_path(cand_ws, filename)
            if not cand_file.is_file():
                raise FileNotFoundError(f"Candidate script not found: {cand_file}")
            last_source_path = cand_file
            eff_target = execution_target or (
                "local" if mock_path_provider is not None else "auto"
            )
            # Lockbox guard: engineer subagents NEVER run evaluate_holdout=True
            receipt, decision = await self.compute_router.execute_candidate(
                candidate_id=candidate_id,
                candidate_path=cand_file,
                dev_dir=self.dev_dir,
                labels_path=self.labels_path,
                output_dir=out_dir,
                metric=self.metric,
                run_pilot=run_pilot_gate,
                execution_target=eff_target,
                execution_mode=execution_mode,
                ram_mb=ram_mb,
                threads=threads,
                requires_cuda=requires_cuda,
                positive_label=self.positive_label,
                threshold=self.threshold,
                higher_is_better=self.higher_is_better,
            )
            last_receipt = receipt
            return {
                "candidate_id": receipt.candidate_id,
                "eval_id": receipt.eval_id,
                "family": receipt.family,
                "modality": receipt.modality,
                "cv_score": receipt.cv_score,
                "fold_std": receipt.fold_std,
                "train_score": receipt.train_score,
                "train_val_gap": receipt.train_val_gap,
                "higher_is_better": receipt.higher_is_better,
                "latency_ms": receipt.latency_ms,
                "peak_rss_bytes": receipt.peak_rss_bytes,
                "routing_decision": decision.to_dict(),
                "error_forensics_summary": {
                    k: receipt.error_forensics.get(k)
                    for k in ("task_type", "n_rows", "worst_errors", "worst_residuals", "slice_diagnostics")
                    if k in receipt.error_forensics
                },
            }

        def register_artifact(rel_path: str, kind: str, summary: str) -> Dict[str, Any]:
            target = self._safe_candidate_path(cand_ws, rel_path)
            return self.artifacts.register(
                target,
                kind=kind,
                summary=summary,
                producer=f"engineer:{candidate_id}",
                director_id=director_id,
                candidate_id=candidate_id,
            )

        registry.add(
            "inspect_dev_schema",
            "Inspect sealed dev/ CV contract and train.csv column schema (zero lockbox access).",
            {"type": "object", "properties": {}},
            inspect_dev_schema,
        )
        registry.add(
            "list_skills",
            "List available SKILL.md playbooks.",
            {"type": "object", "properties": {}},
            list_skills,
        )
        registry.add(
            "load_skill",
            "Load a SKILL.md playbook by name.",
            {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            load_skill,
        )
        registry.add(
            "web_search",
            "Query privacy-scrubbed DeepSeek web search.",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}, "max_results": {"type": "integer", "default": 5}},
                "required": ["query"],
            },
            web_search,
        )
        registry.add(
            "write_candidate_code",
            "Write custom Python Candidate v3 code inside the isolated candidate workspace.",
            {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "default": "candidate.py"},
                    "code": {"type": "string"},
                },
                "required": ["filename", "code"],
            },
            write_candidate_code,
        )
        registry.add(
            "read_workspace_file",
            "Read a file inside the isolated candidate workspace.",
            {"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]},
            read_workspace_file,
        )
        registry.add(
            "run_micro_pilot",
            "Run bounded micro-pilot probe to measure RSS, throughput, device, and local-vs-Kaggle routing.",
            {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "default": "candidate.py"},
                    "max_probe_rows": {"type": "integer", "default": 256},
                    "probe_folds": {"type": "integer", "default": 1},
                    "device": {"type": "string", "default": "auto"},
                },
            },
            run_pilot,
        )
        registry.add(
            "verify_candidate",
            "Route compute (local MPS/CPU or async Kaggle GPU) and verify candidate on authoritative OOF CV.",
            {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "default": "candidate.py"},
                    "execution_mode": {"type": "string"},
                    "threads": {"type": "integer"},
                    "ram_mb": {"type": "integer"},
                    "execution_target": {"type": "string", "enum": ["auto", "local", "kaggle"]},
                    "run_pilot_gate": {"type": "boolean", "default": True},
                    "requires_cuda": {"type": "boolean", "default": False},
                },
            },
            verify_candidate,
        )
        registry.add(
            "register_artifact",
            "Register a generated plot, report, or diagnostic artifact into artifacts/INDEX.md.",
            {
                "type": "object",
                "properties": {
                    "rel_path": {"type": "string"},
                    "kind": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["rel_path", "kind", "summary"],
            },
            register_artifact,
        )

        prompt_parts = [
            f"Candidate ID: `{candidate_id}` (Track `{director_id}`)",
            f"Workspace: `{cand_ws}`",
            f"Target metric: `{self.metric}`",
            f"Task brief: {task_brief}",
        ]
        if data_dossier:
            prompt_parts.append(f"DataDossier: {json.dumps(data_dossier, default=str)[:2500]}")

        turns_cap = max_turns or self.bridge.config.orchestrator.max_engineer_turns
        react_res: ReActResult = await run_react_loop(
            self.bridge,
            role="engineer",
            system_prompt=ENGINEER_SYSTEM_PROMPT,
            user_prompt="\n\n".join(prompt_parts),
            registry=registry,
            max_turns=turns_cap,
            mock_path_provider=mock_path_provider,
        )

        src_path = last_source_path or (cand_ws / "candidate.py")
        src_sha = file_sha256(src_path) if src_path.is_file() else ""

        if last_receipt is not None:
            oof_sha = file_sha256(last_receipt.oof_predictions_path)
            self.bridge.register_candidate(
                candidate_id=candidate_id,
                family=last_receipt.family,
                modality=last_receipt.modality,
                source_sha256=src_sha,
                branch_id=director_id,
                spec_json={
                    "source_path": str(src_path),
                    "execution_mode": last_receipt.execution_mode,
                    "metadata": last_receipt.metadata,
                },
                oof_path=str(last_receipt.oof_predictions_path),
                oof_sha256=oof_sha,
                status="verified",
            )
            self.artifacts.register(
                last_receipt.error_forensics_path,
                kind="error_forensics",
                summary=f"OOF error forensics for {candidate_id} ({self.metric}={last_receipt.cv_score:.6f})",
                producer=f"verifier:{candidate_id}",
                director_id=director_id,
                candidate_id=candidate_id,
            )
            self.lineage.record(
                candidate_id=candidate_id,
                mutation_kind=mutation_kind,
                hypothesis_summary=hypothesis_summary or task_brief[:160],
                current_source_path=src_path,
                parent_source_path=parent_source_path,
                parent_candidate_id=parent_candidate_id,
                director_id=director_id,
                eval_id=last_receipt.eval_id,
                cv_score=last_receipt.cv_score,
                verdict="verified_pending_critic",
            )
            return EngineerOutcome(
                candidate_id=candidate_id,
                director_id=director_id,
                family=last_receipt.family,
                modality=last_receipt.modality,
                source_path=src_path,
                source_sha256=src_sha,
                eval_id=last_receipt.eval_id,
                cv_score=last_receipt.cv_score,
                fold_std=last_receipt.fold_std,
                train_val_gap=last_receipt.train_val_gap,
                higher_is_better=last_receipt.higher_is_better,
                oof_predictions_path=last_receipt.oof_predictions_path,
                holdout_predictions_path=last_receipt.holdout_predictions_path,
                error_forensics_path=last_receipt.error_forensics_path,
                error_forensics=last_receipt.error_forensics,
                receipt=last_receipt,
                turns_used=react_res.turns_used,
                final_text=react_res.final_text,
                status="verified",
            )

        self.lineage.record(
            candidate_id=candidate_id,
            mutation_kind=mutation_kind,
            hypothesis_summary=hypothesis_summary or task_brief[:160],
            current_source_path=src_path,
            parent_source_path=parent_source_path,
            parent_candidate_id=parent_candidate_id,
            director_id=director_id,
            eval_id=None,
            cv_score=None,
            verdict="failed",
        )
        return EngineerOutcome(
            candidate_id=candidate_id,
            director_id=director_id,
            family="unknown",
            modality="unknown",
            source_path=src_path,
            source_sha256=src_sha,
            eval_id=None,
            cv_score=None,
            fold_std=None,
            train_val_gap=None,
            higher_is_better=True,
            oof_predictions_path=None,
            holdout_predictions_path=None,
            error_forensics_path=None,
            error_forensics={},
            receipt=None,
            turns_used=react_res.turns_used,
            final_text=react_res.final_text,
            status="failed",
        )
