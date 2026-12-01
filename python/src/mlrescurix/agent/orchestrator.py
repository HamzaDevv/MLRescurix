"""MainOrchestrator: always-active interactive control plane spawning & steering GrandmasterDirectors."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..bundle import package_bundle
from ..roles.data_detective import DataDetective
from ..roles.ensembler import GrandmasterEnsembler
from ..roles.kaggle_researcher import KaggleResearcher
from ..rust_bridge import RustHarnessBridge
from .apex import ApexCandidateInput, ApexTable
from .artifacts import ArtifactRegistry
from .checkpoints import CheckpointManager
from .director import DirectorReport, GrandmasterDirector
from .gc import gc_prune
from .lineage import LineageGraph
from .react_loop import MockPathProvider, ReActResult, ToolRegistry, run_react_loop
from .skills import ProjectMemoryManager, SkillLoader

ORCHESTRATOR_SYSTEM_PROMPT = """You are MLRescurix's MainOrchestrator — the top-level interactive ML engineering lead.
Core rules:
1. Inspect the dataset via `invoke_data_detective`, check host capacity via `inspect_resources`, and seal data via `seal_data`.
2. Decide dynamically via reasoning how many parallel `GrandmasterDirector` tracks (`1..=max_parallel_directors`) to spawn based on DataDossier modalities, dataset complexity, and host resources — NEVER assume a fixed track count.
3. Steer running directors cleanly at turn boundaries (`steer_director`), inspect `APEX.md` (`inspect_apex`), `LINEAGE.md` (`inspect_lineage`), and OOF leaderboard (`inspect_leaderboard`).
4. LOCKBOX GUARD: Never access or evaluate `holdout_labels.csv` during iteration; holdout evaluation is strictly gated to `certify_and_bundle`.
5. When complementary Apex models exist, invoke `invoke_ensembler` before final certification."""


class MainOrchestrator:
    """Interactive two-tier async orchestrator managing directors, artifacts, checkpoints, and certification."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        project_dir: Path | str,
        *,
        skills_dir: Optional[Path | str] = None,
        mock_path_provider: Optional[MockPathProvider] = None,
    ):
        self.bridge = bridge
        self.bridge.init_state()
        self.project_dir = Path(project_dir).resolve()
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.mock_path_provider = mock_path_provider

        cfg = bridge.config
        resolved_skills = (
            Path(skills_dir).resolve()
            if skills_dir is not None
            else (cfg.repo_root / cfg.skills_and_memory.skills_dir).resolve()
        )
        self.skills = SkillLoader(resolved_skills)
        self.memory = ProjectMemoryManager(
            self.project_dir / cfg.skills_and_memory.project_memory_filename
        )
        self.memory.ensure_initialized(bridge.project_id)
        self.artifacts = ArtifactRegistry(
            bridge,
            self.project_dir,
            index_relpath=cfg.skills_and_memory.artifacts_index_filename,
        )
        self.lineage = LineageGraph(
            bridge,
            self.project_dir,
            lineage_relpath=cfg.skills_and_memory.lineage_filename,
        )
        self.apex = ApexTable(
            bridge,
            self.project_dir,
            top_k=cfg.apex_and_gc.apex_top_k,
            per_paradigm_k=cfg.apex_and_gc.apex_per_paradigm_k,
            fold_std_penalty_lambda=cfg.apex_and_gc.fold_std_penalty_lambda,
        )
        self.checkpoints = CheckpointManager(bridge, self.project_dir)

        self.data_dossier: Dict[str, Any] = {}
        self.seal_info: Dict[str, Any] = {}
        self.metric: str = "roc_auc"
        self.higher_is_better: Optional[bool] = None
        self.positive_label: Optional[str] = None
        self.threshold: Optional[float] = None
        self.search_mock_path: Optional[Path | str] = None

        self.shared_verified_pool: Dict[str, ApexCandidateInput] = {}
        self.pool_lock = asyncio.Lock()
        self.last_ensemble_result: Optional[Dict[str, Any]] = None

        self._directors: Dict[str, GrandmasterDirector] = {}
        self._director_tasks: Dict[str, asyncio.Task[DirectorReport]] = {}
        self._user_inbox: asyncio.Queue[str] = asyncio.Queue()

    async def submit_user_message(self, message: str) -> None:
        """Queue an interactive user message/steering input that preempts background waits."""
        await self._user_inbox.put(message)

    def submit_user_message_nowait(self, message: str) -> None:
        self._user_inbox.put_nowait(message)

    def active_director_ids(self) -> List[str]:
        return [did for did, task in self._director_tasks.items() if not task.done()]

    def _build_registry(self) -> ToolRegistry:
        registry = ToolRegistry()

        async def invoke_data_detective(raw_data_path: str, target_hint: str = "") -> Dict[str, Any]:
            detective = DataDetective(self.bridge, self.artifacts)
            res = await detective.run(
                raw_data_path,
                target_hint=target_hint,
                mock_path_provider=self.mock_path_provider,
            )
            self.data_dossier = dict(res["dossier"])
            return res

        async def invoke_researcher(
            topic: str,
            forbidden_tokens: Optional[List[str]] = None,
        ) -> Dict[str, Any]:
            researcher = KaggleResearcher(self.bridge, self.skills, self.artifacts)
            return await researcher.run(
                topic,
                data_dossier=self.data_dossier or None,
                forbidden_tokens=forbidden_tokens or (),
                search_mock_path=self.search_mock_path,
                mock_path_provider=self.mock_path_provider,
            )

        def seal_data(
            input_path: str,
            target_column: str,
            metric: str = "roc_auc",
            strategy: str = "auto",
            n_folds: Optional[int] = None,
            holdout_fraction: Optional[float] = None,
            group_column: Optional[str] = None,
            time_column: Optional[str] = None,
            id_column: Optional[str] = None,
            purge_gap: int = 0,
            seed: int = 42,
        ) -> Dict[str, Any]:
            sealer_cfg = self.bridge.config.data_sealer
            self.metric = metric
            res = self.bridge.seal_data(
                input_path=input_path,
                target_column=target_column,
                strategy=strategy,
                n_folds=n_folds or sealer_cfg.default_n_folds,
                holdout_fraction=(
                    sealer_cfg.default_holdout_fraction
                    if holdout_fraction is None
                    else holdout_fraction
                ),
                purge_gap=purge_gap,
                seed=seed,
                id_column=id_column,
                group_column=group_column,
                time_column=time_column,
                output_dir=self.project_dir / "sealed_data",
                fail_on_leakage=sealer_cfg.fail_on_leakage,
            )
            self.seal_info = res
            # Strip holdout_labels_path from orchestrator LLM-visible summary
            return {
                "dev_dir": res["dev_dir"],
                "strategy_used": res["strategy_used"],
                "n_folds": res["n_folds"],
                "dev_rows": res.get("dev_rows"),
                "holdout_rows": res.get("holdout_rows"),
                "leakage_audit": res["leakage_audit"],
                "metric": self.metric,
            }

        def inspect_resources() -> Dict[str, Any]:
            res = self.bridge.resource_status()
            res["max_parallel_directors_config"] = self.bridge.config.orchestrator.max_parallel_directors
            res["active_directors"] = len(self.active_director_ids())
            return res

        def inspect_leaderboard(limit: int = 20) -> List[Dict[str, Any]]:
            # Lockbox guard: iterative leaderboard is STRICTLY OOF only
            rows = self.bridge.list_evaluations(split_kind="oof", limit=limit)
            return [
                {
                    "eval_id": r["eval_id"],
                    "candidate_id": r["candidate_id"],
                    "metric_name": r["metric_name"],
                    "cv_score": r["cv_score"],
                    "train_val_gap": r["train_val_gap"],
                    "critic_status": r["critic_status"],
                }
                for r in rows
            ]

        def inspect_artifacts(kind: Optional[str] = None) -> List[Dict[str, Any]]:
            return self.artifacts.list_artifacts(kind=kind)

        def inspect_lineage() -> List[Dict[str, Any]]:
            return self.lineage.list_lineage()

        def inspect_apex() -> List[Dict[str, Any]]:
            return self.apex.list_entries()

        def list_skills() -> List[Dict[str, str]]:
            return self.skills.list_skills()

        def load_skill(name: str) -> str:
            return self.skills.load_skill(name)

        def read_memory() -> str:
            return self.memory.read()

        def append_memory(entry: str, category: str = "lesson") -> str:
            return self.memory.append(entry, category=category, author="main_orchestrator")

        async def spawn_director(
            track_name: str,
            paradigm_focus: str,
            objective: str,
            director_id: Optional[str] = None,
            max_turns: Optional[int] = None,
            max_engineers: Optional[int] = None,
        ) -> Dict[str, Any]:
            if not self.seal_info:
                raise RuntimeError("Call `seal_data` before spawning directors")
            max_parallel = self.bridge.config.orchestrator.max_parallel_directors
            active = self.active_director_ids()
            if len(active) >= max_parallel:
                raise RuntimeError(
                    f"Cannot spawn director: active={len(active)} reached orchestrator.max_parallel_directors={max_parallel}"
                )

            did = director_id or f"dir_{uuid.uuid4().hex[:8]}"
            budget: Dict[str, Any] = {}
            if max_turns is not None:
                budget["max_turns"] = int(max_turns)
            if max_engineers is not None:
                budget["max_engineers"] = int(max_engineers)

            director = GrandmasterDirector(
                self.bridge,
                director_id=did,
                track_name=track_name,
                paradigm_focus=paradigm_focus,
                project_dir=self.project_dir,
                dev_dir=self.seal_info["dev_dir"],
                labels_path=self.seal_info["dev_labels_path"],
                metric=self.metric,
                data_dossier=self.data_dossier,
                skill_loader=self.skills,
                memory=self.memory,
                artifacts=self.artifacts,
                lineage=self.lineage,
                apex=self.apex,
                checkpoints=self.checkpoints,
                shared_verified_pool=self.shared_verified_pool,
                pool_lock=self.pool_lock,
                higher_is_better=self.higher_is_better,
                positive_label=self.positive_label,
                threshold=self.threshold,
                budget=budget,
            )
            self._directors[did] = director
            task = asyncio.create_task(
                director.run(
                    objective,
                    search_mock_path=self.search_mock_path,
                    mock_path_provider=self.mock_path_provider,
                ),
                name=f"director:{did}",
            )
            self._director_tasks[did] = task
            # Yield once so SQLite director row is registered promptly
            await asyncio.sleep(0)
            return {
                "spawned": True,
                "director_id": did,
                "track_name": track_name,
                "paradigm_focus": paradigm_focus,
                "active_directors": len(self.active_director_ids()),
                "max_parallel_directors": max_parallel,
            }

        async def await_directors(
            director_ids: Optional[List[str]] = None,
            timeout_seconds: float = 30.0,
        ) -> Dict[str, Any]:
            targets = (
                [self._director_tasks[d] for d in director_ids if d in self._director_tasks]
                if director_ids
                else list(self._director_tasks.values())
            )
            pending_tasks = {t for t in targets if not t.done()}
            if not pending_tasks:
                return {
                    "completed": {
                        d: t.result().to_dict()
                        for d, t in self._director_tasks.items()
                        if t.done() and not t.cancelled() and t.exception() is None
                    },
                    "preempted_by_user": False,
                }

            inbox_task = asyncio.create_task(self._user_inbox.get())
            try:
                done, _ = await asyncio.wait(
                    pending_tasks | {inbox_task},
                    timeout=timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not inbox_task.done():
                    inbox_task.cancel()
                    try:
                        await inbox_task
                    except asyncio.CancelledError:
                        pass

            if inbox_task in done and not inbox_task.cancelled():
                user_msg = inbox_task.result()
                return {
                    "preempted_by_user": True,
                    "user_message": user_msg,
                    "still_running": self.active_director_ids(),
                }

            # If no user message preempted, optionally wait for remaining director tasks when not preempted
            still_running = [t for t in targets if not t.done()]
            if still_running and not self._user_inbox.empty():
                return {
                    "preempted_by_user": True,
                    "user_message": self._user_inbox.get_nowait(),
                    "still_running": self.active_director_ids(),
                }

            # Drain remaining target tasks cleanly unless user message arrives
            while True:
                rem = {t for t in targets if not t.done()}
                if not rem:
                    break
                inbox_wait = asyncio.create_task(self._user_inbox.get())
                try:
                    d_set, _ = await asyncio.wait(
                        rem | {inbox_wait},
                        timeout=timeout_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not inbox_wait.done():
                        inbox_wait.cancel()
                        try:
                            await inbox_wait
                        except asyncio.CancelledError:
                            pass
                if inbox_wait in d_set and not inbox_wait.cancelled():
                    return {
                        "preempted_by_user": True,
                        "user_message": inbox_wait.result(),
                        "still_running": self.active_director_ids(),
                    }
                if not d_set:
                    break

            completed: Dict[str, Any] = {}
            for d, t in self._director_tasks.items():
                if director_ids and d not in director_ids:
                    continue
                if t.done() and not t.cancelled():
                    exc = t.exception()
                    if exc is not None:
                        completed[d] = {"status": "error", "error": str(exc)}
                    else:
                        completed[d] = t.result().to_dict()
            return {"preempted_by_user": False, "completed": completed, "still_running": self.active_director_ids()}

        def director_status(director_id: Optional[str] = None) -> Any:
            if director_id:
                return self.bridge.get_director(director_id)
            return self.bridge.list_directors()

        def steer_director(
            director_id: str,
            directive_text: str,
            min_epoch: Optional[int] = None,
        ) -> Dict[str, Any]:
            row = self.bridge.get_director(director_id)
            epoch = int(min_epoch) if min_epoch is not None else int((row or {}).get("turn_epoch") or 0)
            return self.bridge.enqueue_directive(
                director_id=director_id,
                directive_text=directive_text,
                min_epoch=epoch,
            )

        def request_report(director_id: str) -> Dict[str, Any]:
            row = self.bridge.get_director(director_id)
            events = self.bridge.list_events(director_id=director_id, limit=10)
            return {"director": row, "recent_events": events}

        def pause_director(director_id: str) -> Dict[str, Any]:
            row = self.bridge.get_director(director_id)
            if not row:
                raise ValueError(f"Director '{director_id}' not found")
            return self.bridge.upsert_director(
                director_id=director_id,
                track_name=row["track_name"],
                paradigm_focus=row["paradigm_focus"],
                workspace_dir=row["workspace_dir"],
                status="paused",
                turn_epoch=row["turn_epoch"],
                budget_json=row["budget_json"],
            )

        def cancel_director(director_id: str) -> Dict[str, Any]:
            row = self.bridge.get_director(director_id)
            if not row:
                raise ValueError(f"Director '{director_id}' not found")
            return self.bridge.upsert_director(
                director_id=director_id,
                track_name=row["track_name"],
                paradigm_focus=row["paradigm_focus"],
                workspace_dir=row["workspace_dir"],
                status="cancelled",
                turn_epoch=row["turn_epoch"],
                budget_json=row["budget_json"],
            )

        def restore_checkpoint(
            checkpoint_id: str,
            director_id: Optional[str] = None,
        ) -> Dict[str, Any]:
            target_ws = (self.project_dir / "tracks" / director_id) if director_id else self.project_dir
            return self.checkpoints.restore_checkpoint(checkpoint_id, target_workspace_dir=target_ws)

        def run_gc_prune(dry_run: bool = False) -> Dict[str, Any]:
            active_cids: set[str] = set()
            for did in self.active_director_ids():
                d = self._directors.get(did)
                if d:
                    active_cids.update(d.outcomes.keys())
            rep = gc_prune(
                self.bridge,
                self.project_dir,
                active_candidate_ids=active_cids,
                keep_failed_checkpoints=self.bridge.config.apex_and_gc.keep_failed_checkpoints,
                dry_run=dry_run,
            )
            return rep.to_dict()

        async def invoke_ensembler(
            candidate_ids: Optional[List[str]] = None,
            method: str = "auto",
            calibrate: bool = True,
        ) -> Dict[str, Any]:
            if not self.seal_info:
                raise RuntimeError("Call `seal_data` before `invoke_ensembler`")
            ensembler = GrandmasterEnsembler(
                self.bridge,
                self.apex,
                self.artifacts,
                dev_dir=self.seal_info["dev_dir"],
                labels_path=self.seal_info["dev_labels_path"],
                metric=self.metric,
                higher_is_better=self.higher_is_better,
                positive_label=self.positive_label,
                threshold=self.threshold,
            )
            res = await ensembler.run(
                candidate_ids=candidate_ids,
                method=method,
                calibrate=calibrate,
                mock_path_provider=self.mock_path_provider,
            )
            self.last_ensemble_result = res
            return res

        def _resolve_candidate_files(cid: str) -> tuple[Optional[Path], Optional[Path], str, str, str]:
            for director in self._directors.values():
                if cid in director.outcomes:
                    out = director.outcomes[cid]
                    art_dir = out.oof_predictions_path.parent / "artifacts" if out.oof_predictions_path else None
                    exec_mode = out.receipt.execution_mode if out.receipt else "kfold_bag"
                    return out.source_path, art_dir, exec_mode, out.family, out.modality
            if cid in self.shared_verified_pool:
                entry = self.shared_verified_pool[cid]
                oof_p = Path(entry.oof_path)
                return Path(entry.source_path), oof_p.parent / "artifacts", "kfold_bag", entry.family, entry.modality
            for cand_file in sorted(self.project_dir.glob(f"tracks/*/candidates/{cid}/candidate.py")):
                art_dir = cand_file.parent / "verified_run" / "artifacts"
                return cand_file, art_dir if art_dir.is_dir() else None, "kfold_bag", "custom", "tabular"
            return None, None, "kfold_bag", "custom", "tabular"

        def certify_and_bundle(
            candidate_id: str,
            holdout_predictions_path: Optional[str] = None,
            test_features_path: Optional[str] = None,
            bundle_dir: Optional[str] = None,
        ) -> Dict[str, Any]:
            """Final certification handoff hook: gated holdout evaluation -> bundle v3 packager -> Rust verify."""
            if not self.seal_info:
                raise RuntimeError("Call `seal_data` before certification")
            holdout_labels = self.seal_info.get("holdout_labels_path")

            resolved_holdout_pred: Optional[str] = holdout_predictions_path
            is_ensemble = (
                self.last_ensemble_result is not None
                and str(self.last_ensemble_result.get("ensemble_id")) == candidate_id
            )
            if not resolved_holdout_pred:
                if is_ensemble and self.last_ensemble_result.get("holdout_predictions_path"):
                    resolved_holdout_pred = str(self.last_ensemble_result["holdout_predictions_path"])
                else:
                    src_p, art_d, _, _, _ = _resolve_candidate_files(candidate_id)
                    if art_d is not None:
                        cand_hp = art_d.parent / "holdout_predictions.csv"
                        if cand_hp.is_file():
                            resolved_holdout_pred = str(cand_hp)

            holdout_eval: Optional[Dict[str, Any]] = None
            if holdout_labels and resolved_holdout_pred:
                holdout_eval = self.bridge.evaluate_predictions(
                    candidate_id=candidate_id,
                    metric=self.metric,
                    labels_path=holdout_labels,
                    predictions_path=resolved_holdout_pred,
                    split_kind="holdout",
                    positive_label=self.positive_label,
                    threshold=self.threshold,
                    higher_is_better=self.higher_is_better,
                )

            all_oof = self.bridge.list_evaluations(split_kind="oof", limit=100)
            oof_eval = next((e for e in all_oof if e.get("candidate_id") == candidate_id), None)
            critic_summary = None
            if oof_eval and oof_eval.get("critic_json"):
                critic_summary = oof_eval.get("critic_json")

            target_bundle_dir = (
                Path(bundle_dir).resolve()
                if bundle_dir
                else (self.project_dir / "bundles" / candidate_id)
            )
            apex_rows = self.apex.list_entries()
            lineage_rows = self.lineage.list_lineage()

            bundle_res: Optional[Dict[str, Any]] = None
            if is_ensemble and self.last_ensemble_result is not None:
                member_sources: Dict[str, tuple[Path | str, Optional[Path | str], str]] = {}
                for mid in self.last_ensemble_result.get("member_ids", []):
                    src_p, art_d, exec_m, _, _ = _resolve_candidate_files(str(mid))
                    if src_p is not None and src_p.is_file():
                        member_sources[str(mid)] = (src_p, art_d, exec_m)
                if member_sources:
                    bundle_res = package_bundle(
                        self.bridge,
                        bundle_dir=target_bundle_dir,
                        candidate_id=candidate_id,
                        metric=self.metric,
                        dev_dir=self.seal_info["dev_dir"],
                        oof_eval=oof_eval or self.last_ensemble_result,
                        holdout_eval=holdout_eval,
                        ensemble_spec=self.last_ensemble_result,
                        member_sources=member_sources,
                        test_features_path=test_features_path,
                        critic_summary=critic_summary,
                        apex_entries=apex_rows,
                        lineage_entries=lineage_rows,
                        family="ensemble",
                        modality=str(self.data_dossier.get("primary_modality", "tabular")),
                        verify_with_rust=True,
                    )
            else:
                src_p, art_d, exec_m, fam, mod = _resolve_candidate_files(candidate_id)
                if src_p is not None and src_p.is_file():
                    forensics_obj = None
                    if art_d is not None:
                        ef_path = art_d.parent / "error_forensics.json"
                        if ef_path.is_file():
                            forensics_obj = json.loads(ef_path.read_text(encoding="utf-8"))
                    bundle_res = package_bundle(
                        self.bridge,
                        bundle_dir=target_bundle_dir,
                        candidate_id=candidate_id,
                        metric=self.metric,
                        dev_dir=self.seal_info["dev_dir"],
                        oof_eval=oof_eval,
                        holdout_eval=holdout_eval,
                        source_path=src_p,
                        artifacts_dir=art_d,
                        test_features_path=test_features_path,
                        critic_summary=critic_summary,
                        error_forensics=forensics_obj,
                        apex_entries=apex_rows,
                        lineage_entries=lineage_rows,
                        execution_mode=exec_m,
                        family=fam,
                        modality=mod,
                        verify_with_rust=True,
                    )

            return {
                "certified": True,
                "candidate_id": candidate_id,
                "metric": self.metric,
                "holdout_evaluation": holdout_eval,
                "bundle": bundle_res,
                "apex_entries": apex_rows,
                "artifacts_index": str(self.artifacts.index_path),
                "lineage_path": str(self.lineage.lineage_path),
            }

        registry.add(
            "invoke_data_detective",
            "Spawn fresh-context DataDetective to inspect raw/dev data and build DataDossier + EDA report.",
            {
                "type": "object",
                "properties": {
                    "raw_data_path": {"type": "string"},
                    "target_hint": {"type": "string", "default": ""},
                },
                "required": ["raw_data_path"],
            },
            invoke_data_detective,
        )
        registry.add(
            "invoke_researcher",
            "Spawn fresh-context KaggleResearcher using DeepSeek web_search + SKILL.md playbooks.",
            {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "forbidden_tokens": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["topic"],
            },
            invoke_researcher,
        )
        registry.add(
            "seal_data",
            "Seal raw dataset into dev/ and lockbox/ via Rust DataSealer.",
            {
                "type": "object",
                "properties": {
                    "input_path": {"type": "string"},
                    "target_column": {"type": "string"},
                    "metric": {"type": "string", "default": "roc_auc"},
                    "strategy": {"type": "string", "default": "auto"},
                    "n_folds": {"type": "integer"},
                    "holdout_fraction": {"type": "number"},
                    "group_column": {"type": "string"},
                    "time_column": {"type": "string"},
                    "id_column": {"type": "string"},
                    "purge_gap": {"type": "integer", "default": 0},
                    "seed": {"type": "integer", "default": 42},
                },
                "required": ["input_path", "target_column"],
            },
            seal_data,
        )
        registry.add("inspect_resources", "Probe host RAM/CPU/MPS and parallel director limits.", {"type": "object", "properties": {}}, inspect_resources)
        registry.add(
            "inspect_leaderboard",
            "Inspect OOF CV leaderboard (strictly OOF only, never holdout).",
            {"type": "object", "properties": {"limit": {"type": "integer", "default": 20}}},
            inspect_leaderboard,
        )
        registry.add(
            "inspect_artifacts",
            "List registered artifacts from artifacts/INDEX.md.",
            {"type": "object", "properties": {"kind": {"type": "string"}}},
            inspect_artifacts,
        )
        registry.add("inspect_lineage", "Inspect Experiment Lineage Graph.", {"type": "object", "properties": {}}, inspect_lineage)
        registry.add("inspect_apex", "Inspect Quality-Diversity Apex Table.", {"type": "object", "properties": {}}, inspect_apex)
        registry.add("list_skills", "List available SKILL.md playbooks.", {"type": "object", "properties": {}}, list_skills)
        registry.add(
            "load_skill",
            "Load a SKILL.md playbook by name.",
            {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            load_skill,
        )
        registry.add("read_memory", "Read per-project MEMORY.md.", {"type": "object", "properties": {}}, read_memory)
        registry.add(
            "append_memory",
            "Append verified non-holdout lesson to MEMORY.md.",
            {
                "type": "object",
                "properties": {"entry": {"type": "string"}, "category": {"type": "string", "default": "lesson"}},
                "required": ["entry"],
            },
            append_memory,
        )
        registry.add(
            "spawn_director",
            "Spawn a parallel GrandmasterDirector track (capped by orchestrator.max_parallel_directors).",
            {
                "type": "object",
                "properties": {
                    "track_name": {"type": "string"},
                    "paradigm_focus": {"type": "string"},
                    "objective": {"type": "string"},
                    "director_id": {"type": "string"},
                    "max_turns": {"type": "integer"},
                    "max_engineers": {"type": "integer"},
                },
                "required": ["track_name", "paradigm_focus", "objective"],
            },
            spawn_director,
        )
        registry.add(
            "await_directors",
            "Await running director tasks while allowing interactive user input to preempt immediately.",
            {
                "type": "object",
                "properties": {
                    "director_ids": {"type": "array", "items": {"type": "string"}},
                    "timeout_seconds": {"type": "number", "default": 30.0},
                },
            },
            await_directors,
        )
        registry.add(
            "director_status",
            "Check director SQLite status and turn_epoch.",
            {"type": "object", "properties": {"director_id": {"type": "string"}}},
            director_status,
        )
        registry.add(
            "steer_director",
            "Enqueue an epoch-fenced steering directive consumed cleanly at the director's next turn boundary.",
            {
                "type": "object",
                "properties": {
                    "director_id": {"type": "string"},
                    "directive_text": {"type": "string"},
                    "min_epoch": {"type": "integer"},
                },
                "required": ["director_id", "directive_text"],
            },
            steer_director,
        )
        registry.add(
            "request_report",
            "Fetch latest DirectorReport and recent agent events.",
            {"type": "object", "properties": {"director_id": {"type": "string"}}, "required": ["director_id"]},
            request_report,
        )
        registry.add(
            "pause_director",
            "Pause a running director cleanly at its next turn boundary.",
            {"type": "object", "properties": {"director_id": {"type": "string"}}, "required": ["director_id"]},
            pause_director,
        )
        registry.add(
            "cancel_director",
            "Cancel a director cleanly at its next turn boundary.",
            {"type": "object", "properties": {"director_id": {"type": "string"}}, "required": ["director_id"]},
            cancel_director,
        )
        registry.add(
            "restore_checkpoint",
            "Restore state and workspace snapshot from a historical checkpoint.",
            {
                "type": "object",
                "properties": {
                    "checkpoint_id": {"type": "string"},
                    "director_id": {"type": "string"},
                },
                "required": ["checkpoint_id"],
            },
            restore_checkpoint,
        )
        registry.add(
            "gc_prune",
            "Run Apex-protected garbage collection on non-Apex heavy weights and failed scratch directories.",
            {"type": "object", "properties": {"dry_run": {"type": "boolean", "default": False}}},
            run_gc_prune,
        )
        registry.add(
            "invoke_ensembler",
            "Run GrandmasterEnsembler over Apex OOF predictions via mlrescurix.sdk.ensemble_math.",
            {
                "type": "object",
                "properties": {
                    "candidate_ids": {"type": "array", "items": {"type": "string"}},
                    "method": {"type": "string", "default": "auto"},
                    "calibrate": {"type": "boolean", "default": True},
                },
            },
            invoke_ensembler,
        )
        registry.add(
            "certify_and_bundle",
            "Final certification handoff hook (gated holdout eval -> mlrescurix.bundle.v3 -> Rust verify_bundle).",
            {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "holdout_predictions_path": {"type": "string"},
                    "test_features_path": {"type": "string"},
                    "bundle_dir": {"type": "string"},
                },
                "required": ["candidate_id"],
            },
            certify_and_bundle,
        )
        return registry

    def recover_on_resume(self) -> Dict[str, Any]:
        """Reap dead leases and collect interrupted directors/Kaggle jobs/checkpoints."""
        return self.checkpoints.recover_on_resume()

    async def run(
        self,
        user_goal: str,
        *,
        max_turns: int = 20,
        search_mock_path: Optional[Path | str] = None,
    ) -> ReActResult:
        if search_mock_path is not None:
            self.search_mock_path = search_mock_path

        registry = self._build_registry()

        async def on_turn_start(turn: int, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
            injected: List[Dict[str, Any]] = []
            while not self._user_inbox.empty():
                msg = self._user_inbox.get_nowait()
                injected.append({"role": "user", "content": f"[USER_PREEMPT] {msg}"})
            return {"inject_messages": injected}

        try:
            return await run_react_loop(
                self.bridge,
                role="orchestrator",
                system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
                user_prompt=user_goal,
                registry=registry,
                max_turns=max_turns,
                on_turn_start=on_turn_start,
                mock_path_provider=self.mock_path_provider,
                run_tag="main_orchestrator",
            )
        finally:
            # Ensure any still-running background director tasks are awaited cleanly on exit
            pending = [t for t in self._director_tasks.values() if not t.done()]
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
