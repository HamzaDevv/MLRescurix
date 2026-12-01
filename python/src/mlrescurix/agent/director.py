"""GrandmasterDirector track execution campaign with SQLite epoch-fenced turn-boundary steering."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..roles.critic import IndependentCritic
from ..roles.engineer import EngineerOutcome, MLEngineerSubagent
from ..rust_bridge import RustHarnessBridge
from .apex import ApexCandidateInput, ApexTable
from .artifacts import ArtifactRegistry
from .checkpoints import CheckpointManager
from .gc import gc_prune
from .lineage import LineageGraph, compute_source_diff
from .react_loop import MockPathProvider, ReActResult, ToolRegistry, run_react_loop
from .skills import ProjectMemoryManager, SkillLoader

DIRECTOR_SYSTEM_PROMPT = """You are a MLRescurix GrandmasterDirector owning one specialized modeling track.
Inside your isolated track workspace:
1. Consult `SKILL.md` playbooks (`load_skill`) and `web_search` when needed.
2. Dispatch parallel `MLEngineerSubagent`s (`invoke_engineer` / `invoke_engineers_parallel`) to write custom Python pipelines verified by `IsolatedVerifier` on OOF CV.
3. Send verified candidates to `IndependentCritic` (`invoke_critic`) for unbiased leakage/overfitting audit.
4. Adapt cleanly to any `[STEERING_DIRECTIVE]` injected at turn boundaries without discarding ongoing progress.
5. Periodically emit concise `DirectorReport` snapshots via `emit_report`."""


@dataclass
class DirectorReport:
    """Concise structured snapshot returned by a `GrandmasterDirector` to `MainOrchestrator`."""

    director_id: str
    track_name: str
    paradigm_focus: str
    status: str
    turn_epoch: int
    best_candidate_id: Optional[str] = None
    best_cv_score: Optional[float] = None
    summary: str = ""
    candidates_evaluated: int = 0
    blockers: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GrandmasterDirector:
    """Executes an isolated modeling track with epoch-fenced steering, checkpoints, and Apex updates."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        *,
        director_id: str,
        track_name: str,
        paradigm_focus: str,
        project_dir: Path | str,
        dev_dir: Path | str,
        labels_path: Path | str,
        metric: str,
        data_dossier: Dict[str, Any],
        skill_loader: SkillLoader,
        memory: ProjectMemoryManager,
        artifacts: ArtifactRegistry,
        lineage: LineageGraph,
        apex: ApexTable,
        checkpoints: CheckpointManager,
        shared_verified_pool: Optional[Dict[str, ApexCandidateInput]] = None,
        pool_lock: Optional[asyncio.Lock] = None,
        higher_is_better: Optional[bool] = None,
        positive_label: Optional[str] = None,
        threshold: Optional[float] = None,
        budget: Optional[Dict[str, Any]] = None,
    ):
        self.bridge = bridge
        self.director_id = director_id
        self.track_name = track_name
        self.paradigm_focus = paradigm_focus
        self.project_dir = Path(project_dir).resolve()
        self.workspace_dir = (self.project_dir / "tracks" / director_id).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.dev_dir = Path(dev_dir).resolve()
        self.labels_path = Path(labels_path).resolve()
        self.metric = metric
        self.data_dossier = dict(data_dossier)
        self.skills = skill_loader
        self.memory = memory
        self.artifacts = artifacts
        self.lineage = lineage
        self.apex = apex
        self.checkpoints = checkpoints
        self.shared_verified_pool = shared_verified_pool if shared_verified_pool is not None else {}
        self.pool_lock = pool_lock or asyncio.Lock()
        self.higher_is_better = higher_is_better
        self.positive_label = positive_label
        self.threshold = threshold
        self.budget = dict(budget or {})

        self.outcomes: Dict[str, EngineerOutcome] = {}
        self.last_report: Optional[DirectorReport] = None
        self.turn_epoch: int = 0

    def _sync_apex(self) -> List[Dict[str, Any]]:
        if not self.shared_verified_pool:
            return []
        cv_contract = json.loads((self.dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
        return self.apex.recompute(
            list(self.shared_verified_pool.values()),
            labels_path=self.labels_path,
            target_column=str(cv_contract.get("target_column") or ""),
            higher_is_better=self.higher_is_better,
        )

    async def _run_single_engineer(
        self,
        *,
        candidate_id: str,
        task_brief: str,
        parent_candidate_id: Optional[str] = None,
        mutation_kind: str = "initial",
        hypothesis_summary: str = "",
        forbidden_tokens: Sequence[str] = (),
        search_mock_path: Optional[Path | str] = None,
        mock_path_provider: Optional[MockPathProvider] = None,
    ) -> EngineerOutcome:
        parent_src: Optional[Path] = None
        if parent_candidate_id and parent_candidate_id in self.outcomes:
            parent_src = self.outcomes[parent_candidate_id].source_path
        elif parent_candidate_id and parent_candidate_id in self.shared_verified_pool:
            parent_src = Path(self.shared_verified_pool[parent_candidate_id].source_path)

        engineer = MLEngineerSubagent(
            self.bridge,
            self.skills,
            self.artifacts,
            self.lineage,
            dev_dir=self.dev_dir,
            labels_path=self.labels_path,
            metric=self.metric,
            positive_label=self.positive_label,
            threshold=self.threshold,
            higher_is_better=self.higher_is_better,
        )
        outcome = await engineer.run(
            director_id=self.director_id,
            candidate_id=candidate_id,
            track_workspace_dir=self.workspace_dir,
            task_brief=task_brief,
            parent_candidate_id=parent_candidate_id,
            parent_source_path=parent_src,
            mutation_kind=mutation_kind,
            hypothesis_summary=hypothesis_summary,
            data_dossier=self.data_dossier,
            forbidden_tokens=forbidden_tokens,
            search_mock_path=search_mock_path,
            mock_path_provider=mock_path_provider,
        )
        self.outcomes[candidate_id] = outcome
        if outcome.status == "verified" and outcome.eval_id and outcome.oof_predictions_path:
            async with self.pool_lock:
                self.shared_verified_pool[candidate_id] = ApexCandidateInput(
                    candidate_id=candidate_id,
                    family=outcome.family,
                    modality=outcome.modality,
                    eval_id=outcome.eval_id,
                    cv_score=float(outcome.cv_score or 0.0),
                    fold_std=float(outcome.fold_std or 0.0),
                    oof_path=str(outcome.oof_predictions_path),
                    source_path=str(outcome.source_path),
                    higher_is_better=outcome.higher_is_better,
                )
                self._sync_apex()
        return outcome

    async def run(
        self,
        objective: str,
        *,
        resume_epoch: Optional[int] = None,
        initial_messages: Optional[List[Dict[str, Any]]] = None,
        forbidden_tokens: Sequence[str] = (),
        search_mock_path: Optional[Path | str] = None,
        mock_path_provider: Optional[MockPathProvider] = None,
    ) -> DirectorReport:
        cfg = self.bridge.config.orchestrator
        apex_cfg = self.bridge.config.apex_and_gc
        max_turns = int(self.budget.get("max_turns") or cfg.max_director_turns)
        max_eng = int(self.budget.get("max_engineers") or cfg.max_engineers_per_director)

        if resume_epoch is not None:
            self.turn_epoch = int(resume_epoch)
        else:
            existing = self.bridge.get_director(self.director_id)
            if existing is not None:
                self.turn_epoch = int(existing.get("turn_epoch") or 0)

        self.bridge.upsert_director(
            director_id=self.director_id,
            track_name=self.track_name,
            paradigm_focus=self.paradigm_focus,
            workspace_dir=self.workspace_dir,
            status="running",
            turn_epoch=self.turn_epoch,
            budget_json={"max_turns": max_turns, "max_engineers": max_eng, **self.budget},
        )
        self.bridge.record_event(
            role="director",
            event_type="director_started",
            director_id=self.director_id,
            payload_json={"track_name": self.track_name, "paradigm_focus": self.paradigm_focus},
        )

        registry = ToolRegistry()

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

        async def invoke_engineer(
            candidate_id: str,
            task_brief: str,
            parent_candidate_id: Optional[str] = None,
            mutation_kind: str = "initial",
            hypothesis_summary: str = "",
        ) -> Dict[str, Any]:
            out = await self._run_single_engineer(
                candidate_id=candidate_id,
                task_brief=task_brief,
                parent_candidate_id=parent_candidate_id,
                mutation_kind=mutation_kind,
                hypothesis_summary=hypothesis_summary,
                forbidden_tokens=forbidden_tokens,
                search_mock_path=search_mock_path,
                mock_path_provider=mock_path_provider,
            )
            return {
                "candidate_id": out.candidate_id,
                "status": out.status,
                "family": out.family,
                "modality": out.modality,
                "eval_id": out.eval_id,
                "cv_score": out.cv_score,
                "fold_std": out.fold_std,
                "train_val_gap": out.train_val_gap,
                "error_forensics_summary": {
                    k: out.error_forensics.get(k)
                    for k in ("task_type", "n_rows", "worst_errors", "worst_residuals")
                    if k in out.error_forensics
                },
            }

        async def invoke_engineers_parallel(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            capped = list(tasks)[:max_eng]
            coros = [
                invoke_engineer(
                    candidate_id=str(t["candidate_id"]),
                    task_brief=str(t["task_brief"]),
                    parent_candidate_id=t.get("parent_candidate_id"),
                    mutation_kind=str(t.get("mutation_kind") or "initial"),
                    hypothesis_summary=str(t.get("hypothesis_summary") or ""),
                )
                for t in capped
            ]
            return list(await asyncio.gather(*coros))

        async def invoke_critic(candidate_id: str) -> Dict[str, Any]:
            out = self.outcomes.get(candidate_id)
            if out is None or out.status != "verified" or not out.eval_id or out.receipt is None:
                raise ValueError(f"Verified outcome for '{candidate_id}' not found on track '{self.director_id}'")

            # Strictly empirical evidence ONLY — ZERO hypothesis_summary or director/engineer rationale!
            cv_contract = json.loads((self.dev_dir / "cv_contract.json").read_text(encoding="utf-8"))
            parent_src: Optional[Path] = None
            lineage_rows = {r["candidate_id"]: r for r in self.lineage.list_lineage()}
            node = lineage_rows.get(candidate_id)
            par_id = node.get("parent_candidate_id") if node else None
            if par_id and par_id in self.outcomes:
                parent_src = self.outcomes[par_id].source_path
            diff_text, _ = compute_source_diff(parent_src, out.source_path)

            metrics_bundle = {
                "metric_name": out.receipt.metric_name,
                "higher_is_better": out.receipt.higher_is_better,
                "cv_score": out.receipt.cv_score,
                "fold_scores": out.receipt.fold_scores,
                "fold_std": out.receipt.fold_std,
                "train_score": out.receipt.train_score,
                "train_val_gap": out.receipt.train_val_gap,
                "latency_ms": out.receipt.latency_ms,
                "peak_rss_bytes": out.receipt.peak_rss_bytes,
            }
            critic = IndependentCritic(self.bridge)
            verdict = await critic.review(
                candidate_id=candidate_id,
                eval_id=out.eval_id,
                data_dossier=self.data_dossier,
                cv_contract=cv_contract,
                code_diff=diff_text,
                metrics=metrics_bundle,
                error_forensics=out.error_forensics,
                mock_path_provider=mock_path_provider,
            )
            # Update lineage verdict cleanly
            if node is not None:
                self.lineage.record(
                    candidate_id=candidate_id,
                    mutation_kind=str(node.get("mutation_kind") or "mutation"),
                    hypothesis_summary=str(node.get("hypothesis_summary") or ""),
                    current_source_path=out.source_path,
                    parent_source_path=parent_src,
                    parent_candidate_id=par_id,
                    director_id=self.director_id,
                    eval_id=out.eval_id,
                    cv_score=out.cv_score,
                    delta_cv_score=node.get("delta_cv_score"),
                    verdict=str(verdict.get("verdict") or "revise"),
                    diff_sha256=str(node.get("diff_sha256") or ""),
                )
            return verdict

        def inspect_artifacts(kind: Optional[str] = None) -> List[Dict[str, Any]]:
            return self.artifacts.list_artifacts(kind=kind)

        def inspect_lineage() -> List[Dict[str, Any]]:
            return self.lineage.list_lineage()

        def inspect_apex() -> List[Dict[str, Any]]:
            return self.apex.list_entries()

        def read_memory() -> str:
            return self.memory.read()

        def append_memory(entry: str, category: str = "lesson") -> str:
            return self.memory.append(entry, category=category, author=f"director:{self.director_id}")

        def emit_report(
            summary: str,
            best_candidate_id: Optional[str] = None,
            best_cv_score: Optional[float] = None,
            blockers: Optional[List[str]] = None,
            next_steps: Optional[List[str]] = None,
        ) -> Dict[str, Any]:
            rep = DirectorReport(
                director_id=self.director_id,
                track_name=self.track_name,
                paradigm_focus=self.paradigm_focus,
                status="running",
                turn_epoch=self.turn_epoch,
                best_candidate_id=best_candidate_id,
                best_cv_score=best_cv_score,
                summary=summary,
                candidates_evaluated=len(self.outcomes),
                blockers=list(blockers or []),
                next_steps=list(next_steps or []),
            )
            self.last_report = rep
            self.bridge.upsert_director(
                director_id=self.director_id,
                track_name=self.track_name,
                paradigm_focus=self.paradigm_focus,
                workspace_dir=self.workspace_dir,
                status="running",
                turn_epoch=self.turn_epoch,
                budget_json={"max_turns": max_turns, "max_engineers": max_eng, **self.budget},
                last_report_json=rep.to_dict(),
            )
            self.bridge.record_event(
                role="director",
                event_type="director_report",
                director_id=self.director_id,
                payload_json=rep.to_dict(),
            )
            return rep.to_dict()

        registry.add("list_skills", "List available SKILL.md playbooks.", {"type": "object", "properties": {}}, list_skills)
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
            "invoke_engineer",
            "Run one MLEngineerSubagent to write and verify a Candidate v3 script on OOF CV.",
            {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "task_brief": {"type": "string"},
                    "parent_candidate_id": {"type": "string"},
                    "mutation_kind": {"type": "string", "default": "initial"},
                    "hypothesis_summary": {"type": "string", "default": ""},
                },
                "required": ["candidate_id", "task_brief"],
            },
            invoke_engineer,
        )
        registry.add(
            "invoke_engineers_parallel",
            f"Run up to {max_eng} MLEngineerSubagents in parallel.",
            {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "candidate_id": {"type": "string"},
                                "task_brief": {"type": "string"},
                                "parent_candidate_id": {"type": "string"},
                                "mutation_kind": {"type": "string"},
                                "hypothesis_summary": {"type": "string"},
                            },
                            "required": ["candidate_id", "task_brief"],
                        },
                    }
                },
                "required": ["tasks"],
            },
            invoke_engineers_parallel,
        )
        registry.add(
            "invoke_critic",
            "Spawn an unbiased fresh-context IndependentCritic for a verified candidate.",
            {"type": "object", "properties": {"candidate_id": {"type": "string"}}, "required": ["candidate_id"]},
            invoke_critic,
        )
        registry.add(
            "inspect_artifacts",
            "Inspect registered project artifacts.",
            {"type": "object", "properties": {"kind": {"type": "string"}}},
            inspect_artifacts,
        )
        registry.add("inspect_lineage", "Inspect Experiment Lineage Graph.", {"type": "object", "properties": {}}, inspect_lineage)
        registry.add("inspect_apex", "Inspect Quality-Diversity Apex Table.", {"type": "object", "properties": {}}, inspect_apex)
        registry.add("read_memory", "Read project MEMORY.md.", {"type": "object", "properties": {}}, read_memory)
        registry.add(
            "append_memory",
            "Append a verified non-holdout lesson to MEMORY.md.",
            {
                "type": "object",
                "properties": {"entry": {"type": "string"}, "category": {"type": "string", "default": "lesson"}},
                "required": ["entry"],
            },
            append_memory,
        )
        registry.add(
            "emit_report",
            "Emit a concise DirectorReport snapshot for MainOrchestrator.",
            {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "best_candidate_id": {"type": "string"},
                    "best_cv_score": {"type": "number"},
                    "blockers": {"type": "array", "items": {"type": "string"}},
                    "next_steps": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["summary"],
            },
            emit_report,
        )

        async def on_turn_start(turn: int, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
            # Check SQLite control-plane state at turn boundary
            row = self.bridge.get_director(self.director_id)
            if row is not None:
                st = str(row.get("status") or "running")
                if st == "cancelled":
                    return {"stop": True, "reason": "cancelled"}
                if st == "paused":
                    return {"stop": True, "reason": "paused"}

            self.turn_epoch += 1
            self.bridge.upsert_director(
                director_id=self.director_id,
                track_name=self.track_name,
                paradigm_focus=self.paradigm_focus,
                workspace_dir=self.workspace_dir,
                status="running",
                turn_epoch=self.turn_epoch,
                budget_json={"max_turns": max_turns, "max_engineers": max_eng, **self.budget},
            )

            # Atomically consume epoch-fenced directives cleanly between turns
            consumed = self.bridge.consume_directives(self.director_id, self.turn_epoch)
            injected: List[Dict[str, Any]] = []
            for d in consumed:
                injected.append(
                    {
                        "role": "user",
                        "content": (
                            f"[STEERING_DIRECTIVE id={d['directive_id']} epoch={self.turn_epoch}] "
                            f"{d['directive_text']}"
                        ),
                    }
                )
                self.bridge.record_event(
                    role="director",
                    event_type="directive_consumed",
                    director_id=self.director_id,
                    payload_json={"directive_id": d["directive_id"], "turn_epoch": self.turn_epoch},
                )

            if self.turn_epoch % cfg.checkpoint_interval_turns == 0:
                best_cid = None
                if self.outcomes:
                    verified = [o for o in self.outcomes.values() if o.cv_score is not None]
                    if verified:
                        best_o = max(verified, key=lambda o: float(o.cv_score or 0.0)) if verified[0].higher_is_better else min(verified, key=lambda o: float(o.cv_score or 0.0))
                        best_cid = best_o.candidate_id
                self.checkpoints.save_checkpoint(
                    director_id=self.director_id,
                    turn_epoch=self.turn_epoch,
                    candidate_id=best_cid,
                    state_json={
                        "director_id": self.director_id,
                        "track_name": self.track_name,
                        "paradigm_focus": self.paradigm_focus,
                        "turn_epoch": self.turn_epoch,
                        "objective": objective,
                        "messages": messages[-12:],
                    },
                    workspace_dir=self.workspace_dir,
                    snapshot_workspace=True,
                )

            if self.turn_epoch % apex_cfg.prune_interval_turns == 0:
                gc_prune(
                    self.bridge,
                    self.project_dir,
                    active_candidate_ids=set(self.outcomes.keys()),
                    keep_failed_checkpoints=apex_cfg.keep_failed_checkpoints,
                )

            return {"inject_messages": injected}

        user_prompt = (
            f"Track `{self.track_name}` (`{self.director_id}`), paradigm focus: `{self.paradigm_focus}`.\n"
            f"Metric: `{self.metric}`. Workspace: `{self.workspace_dir}`.\n"
            f"Objective: {objective}\n\n"
            f"DataDossier:\n{json.dumps(self.data_dossier, indent=2, default=str)[:3000]}"
        )

        react_res: ReActResult = await run_react_loop(
            self.bridge,
            role="director",
            system_prompt=DIRECTOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            registry=registry,
            max_turns=max_turns,
            on_turn_start=on_turn_start,
            mock_path_provider=mock_path_provider,
            initial_messages=initial_messages,
            run_tag=self.director_id,
        )

        verified = [o for o in self.outcomes.values() if o.status == "verified" and o.cv_score is not None]
        best_cid: Optional[str] = None
        best_score: Optional[float] = None
        if verified:
            hib = verified[0].higher_is_better
            best_o = (
                max(verified, key=lambda o: float(o.cv_score or 0.0))
                if hib
                else min(verified, key=lambda o: float(o.cv_score or 0.0))
            )
            best_cid = best_o.candidate_id
            best_score = best_o.cv_score

        final_status = (
            react_res.stopped_reason
            if react_res.stopped_reason in ("paused", "cancelled")
            else "completed"
        )
        rep = DirectorReport(
            director_id=self.director_id,
            track_name=self.track_name,
            paradigm_focus=self.paradigm_focus,
            status=final_status,
            turn_epoch=self.turn_epoch,
            best_candidate_id=best_cid or (self.last_report.best_candidate_id if self.last_report else None),
            best_cv_score=best_score if best_score is not None else (self.last_report.best_cv_score if self.last_report else None),
            summary=react_res.final_text or (self.last_report.summary if self.last_report else "Track finished"),
            candidates_evaluated=len(self.outcomes),
        )
        self.last_report = rep
        self.bridge.upsert_director(
            director_id=self.director_id,
            track_name=self.track_name,
            paradigm_focus=self.paradigm_focus,
            workspace_dir=self.workspace_dir,
            status=final_status,
            turn_epoch=self.turn_epoch,
            budget_json={"max_turns": max_turns, "max_engineers": max_eng, **self.budget},
            last_report_json=rep.to_dict(),
        )
        self.checkpoints.save_checkpoint(
            director_id=self.director_id,
            turn_epoch=self.turn_epoch,
            candidate_id=rep.best_candidate_id,
            state_json={
                "director_id": self.director_id,
                "track_name": self.track_name,
                "paradigm_focus": self.paradigm_focus,
                "turn_epoch": self.turn_epoch,
                "status": final_status,
                "objective": objective,
                "messages": react_res.messages[-12:],
            },
            workspace_dir=self.workspace_dir,
            snapshot_workspace=True,
        )
        self.bridge.record_event(
            role="director",
            event_type=f"director_{final_status}",
            director_id=self.director_id,
            payload_json=rep.to_dict(),
        )
        return rep
