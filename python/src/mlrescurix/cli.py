"""Interactive & scriptable `mlrescurix` CLI entrypoint for MLRescurix v4."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .agent.artifacts import ArtifactRegistry
from .agent.checkpoints import CheckpointManager
from .agent.gc import gc_prune
from .agent.orchestrator import MainOrchestrator
from .agent.react_loop import ScriptedChatMockRouter
from .agent.skills import ProjectMemoryManager
from .compute import HybridComputeRouter
from .config import load_config
from .rust_bridge import RustHarnessBridge


def _make_bridge(args: argparse.Namespace) -> RustHarnessBridge:
    cfg = load_config(
        state_dir=Path(args.state_dir) if args.state_dir else None,
        config_path=args.config if args.config else None,
    )
    return RustHarnessBridge(
        state_dir=args.state_dir or cfg.state_dir,
        project_id=args.project_id,
        config=cfg,
        binary_path=args.harness_bin,
    )


def _resolve_project_dir(args: argparse.Namespace, bridge: RustHarnessBridge) -> Path:
    if args.project_dir:
        return Path(args.project_dir).resolve()
    return (bridge.state_dir / "projects" / bridge.project_id).resolve()


def _emit(payload: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    print(json.dumps(payload, indent=2, default=str))


def _cmd_init(args: argparse.Namespace) -> int:
    bridge = _make_bridge(args)
    init_res = bridge.init_state()
    proj_dir = _resolve_project_dir(args, bridge)
    proj_dir.mkdir(parents=True, exist_ok=True)
    mem = ProjectMemoryManager(proj_dir / bridge.config.skills_and_memory.project_memory_filename)
    mem.ensure_initialized(bridge.project_id)
    ArtifactRegistry(
        bridge, proj_dir, index_relpath=bridge.config.skills_and_memory.artifacts_index_filename
    )
    res_status = bridge.resource_status()
    caps = bridge.capabilities()
    _emit(
        {
            "initialized": True,
            "project_id": bridge.project_id,
            "state_dir": str(bridge.state_dir),
            "project_dir": str(proj_dir),
            "state": init_res,
            "resources": res_status,
            "capabilities": caps,
        },
        args.json,
    )
    return 0


def _build_mock_provider(mock_spec: Optional[str]):
    if not mock_spec:
        return None
    p = Path(mock_spec).resolve()
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            router = ScriptedChatMockRouter(p.parent / ".mock_tmp", data)
            return lambda role, turn, msgs, tools: router.next_mock_path(role, turn, msgs, tools)
        return lambda role, turn, msgs, tools: p
    if p.is_dir():
        def _dir_provider(role: str, turn: int, msgs: List[Dict[str, Any]], tools: Any) -> Optional[Path]:
            cand = p / f"{role}_t{turn}.json"
            if cand.is_file():
                return cand
            fallback = p / f"{role}.json"
            return fallback if fallback.is_file() else None
        return _dir_provider
    raise FileNotFoundError(f"Mock fixture path not found: {mock_spec}")


async def _run_interactive_session(args: argparse.Namespace) -> Dict[str, Any]:
    bridge = _make_bridge(args)
    proj_dir = _resolve_project_dir(args, bridge)
    mock_provider = _build_mock_provider(args.mock)
    orch = MainOrchestrator(bridge, proj_dir, mock_path_provider=mock_provider)

    goal = args.goal or ""
    if not goal and args.data:
        goal = (
            f"Inspect and solve dataset at {args.data} "
            f"(target={args.target or 'infer'}, metric={args.metric or 'auto'})."
        )
    if not goal:
        raise ValueError("Provide --goal or --data for `mlrescurix run`")

    interactive_stdin = (
        not args.once
        and not args.auto
        and sys.stdin is not None
        and sys.stdin.isatty()
    )

    stop_reader = asyncio.Event()
    reader_task: Optional[asyncio.Task[None]] = None

    if interactive_stdin:
        loop = asyncio.get_running_loop()

        async def _stdin_pump() -> None:
            while not stop_reader.is_set():
                try:
                    line = await asyncio.wait_for(
                        loop.run_in_executor(None, sys.stdin.readline),
                        timeout=0.5,
                    )
                except asyncio.TimeoutError:
                    continue
                if not line:
                    break
                text = line.strip()
                if text:
                    await orch.submit_user_message(text)

        reader_task = asyncio.create_task(_stdin_pump())

    try:
        res = await orch.run(
            goal,
            max_turns=args.max_turns,
            search_mock_path=args.search_mock,
        )
    finally:
        stop_reader.set()
        if reader_task is not None:
            reader_task.cancel()
            try:
                await reader_task
            except asyncio.CancelledError:
                pass

    return {
        "stopped_reason": res.stopped_reason,
        "turns_used": res.turns_used,
        "tool_calls_executed": res.tool_calls_executed,
        "final_text": res.final_text,
        "project_dir": str(proj_dir),
        "apex": orch.apex.list_entries(),
    }


def _cmd_run(args: argparse.Namespace) -> int:
    out = asyncio.run(_run_interactive_session(args))
    _emit(out, args.json)
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    bridge = _make_bridge(args)
    proj_dir = _resolve_project_dir(args, bridge)
    ckpt_mgr = CheckpointManager(bridge, proj_dir)
    snap = ckpt_mgr.recover_on_resume()

    reattached: List[Dict[str, Any]] = []
    if args.reattach_kaggle:
        dev_dir = Path(args.dev_dir).resolve() if args.dev_dir else (proj_dir / "sealed_data" / "dev")
        labels_path = (
            Path(args.labels).resolve()
            if args.labels
            else (proj_dir / "sealed_data" / "lockbox" / "dev_labels.csv")
        )
        if dev_dir.is_dir() and labels_path.is_file():
            router = HybridComputeRouter(bridge)
            reattached = asyncio.run(
                router.reattach_running_jobs(
                    dev_dir=dev_dir,
                    labels_path=labels_path,
                    output_root=proj_dir / "kaggle_reattached",
                    metric=args.metric or "roc_auc",
                    poll_interval_seconds=0.05 if args.kaggle_mock else 5.0,
                    mock_path=args.kaggle_mock,
                )
            )

    _emit(
        {
            "project_id": bridge.project_id,
            "project_dir": str(proj_dir),
            "recovery": snap,
            "reattached_kaggle_jobs": reattached,
        },
        args.json,
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    bridge = _make_bridge(args)
    proj_dir = _resolve_project_dir(args, bridge)
    cfg = bridge.config.skills_and_memory

    payload: Dict[str, Any] = {
        "project_id": bridge.project_id,
        "state_dir": str(bridge.state_dir),
        "project_dir": str(proj_dir),
        "resources": bridge.resource_status(),
        "directors": bridge.list_directors(),
        "oof_leaderboard": bridge.list_evaluations(split_kind="oof", limit=20),
        "apex": bridge.list_apex(),
        "lineage_count": len(bridge.list_lineage()),
        "artifacts_count": len(bridge.list_artifacts()),
        "kaggle_jobs": bridge.list_kaggle_jobs(),
        "bundles": bridge.list_bundles(),
        "docs": {
            "apex_md_exists": (proj_dir / "APEX.md").is_file(),
            "lineage_md_exists": (proj_dir / cfg.lineage_filename).is_file(),
            "artifacts_index_exists": (proj_dir / cfg.artifacts_index_filename).is_file(),
            "memory_md_exists": (proj_dir / cfg.project_memory_filename).is_file(),
        },
    }
    _emit(payload, args.json)
    return 0


def _cmd_steer(args: argparse.Namespace) -> int:
    bridge = _make_bridge(args)
    row = bridge.get_director(args.director_id)
    epoch = (
        int(args.min_epoch)
        if args.min_epoch is not None
        else int((row or {}).get("turn_epoch") or 0)
    )
    rec = bridge.enqueue_directive(
        director_id=args.director_id,
        directive_text=args.directive,
        min_epoch=epoch,
    )
    _emit({"enqueued": True, "directive": rec}, args.json)
    return 0


def _cmd_set_director_status(args: argparse.Namespace, new_status: str) -> int:
    bridge = _make_bridge(args)
    row = bridge.get_director(args.director_id)
    if row is None:
        raise ValueError(f"Director '{args.director_id}' not found")
    updated = bridge.upsert_director(
        director_id=args.director_id,
        track_name=str(row["track_name"]),
        paradigm_focus=str(row["paradigm_focus"]),
        workspace_dir=str(row["workspace_dir"]),
        status=new_status,
        turn_epoch=int(row.get("turn_epoch") or 0),
        budget_json=row.get("budget_json") or {},
        last_report_json=row.get("last_report_json"),
    )
    _emit({"updated": True, "status": new_status, "director": updated}, args.json)
    return 0


def _cmd_verify_bundle(args: argparse.Namespace) -> int:
    bridge = _make_bridge(args)
    receipt = bridge.verify_bundle(args.bundle_dir, project_id=args.project_id)
    _emit(receipt, args.json)
    return 0


def _cmd_gc(args: argparse.Namespace) -> int:
    bridge = _make_bridge(args)
    proj_dir = _resolve_project_dir(args, bridge)
    report = gc_prune(
        bridge,
        proj_dir,
        keep_failed_checkpoints=bridge.config.apex_and_gc.keep_failed_checkpoints,
        dry_run=args.dry_run,
    )
    _emit(report.to_dict(), args.json)
    return 0


def _add_shared_args(target: argparse.ArgumentParser, *, use_suppress: bool = False) -> None:
    d = argparse.SUPPRESS if use_suppress else None
    target.add_argument("--state-dir", default=d, help="Path to SQLite WAL state directory")
    target.add_argument("--project-dir", default=d, help="Path to project workspace directory")
    target.add_argument(
        "--project-id",
        default=argparse.SUPPRESS if use_suppress else "default",
        help="Project identifier",
    )
    target.add_argument("--config", default=d, help="Optional path to mlrescurix.json")
    target.add_argument("--harness-bin", default=d, help="Optional path to mlrescurix-harness binary")
    target.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS if use_suppress else False,
        help="Emit JSON output",
    )


def build_parser() -> argparse.ArgumentParser:
    sub_shared = argparse.ArgumentParser(add_help=False)
    _add_shared_args(sub_shared, use_suppress=True)

    parser = argparse.ArgumentParser(
        prog="mlrescurix",
        description="MLRescurix v4 autonomous Kaggle-Grandmaster ML harness CLI",
    )
    _add_shared_args(parser, use_suppress=False)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", parents=[sub_shared], help="Initialize state store, project workspace, and probe host")

    p_run = sub.add_parser("run", parents=[sub_shared], help="Run interactive or scripted MainOrchestrator session")
    p_run.add_argument("--goal", default=None, help="Problem description / modeling goal")
    p_run.add_argument("--data", default=None, help="Optional raw dataset path")
    p_run.add_argument("--target", default=None, help="Optional target column")
    p_run.add_argument("--metric", default=None, help="Optional optimization metric")
    p_run.add_argument("--max-turns", type=int, default=20)
    p_run.add_argument("--once", action="store_true", help="Non-interactive single run (alias for scripted mode)")
    p_run.add_argument("--auto", action="store_true", help="Run autonomously without stdin steering")
    p_run.add_argument("--mock", default=None, help="Optional scripted LLM mock JSON file/dir")
    p_run.add_argument("--search-mock", default=None, help="Optional web search mock JSON file")

    p_resume = sub.add_parser("resume", parents=[sub_shared], help="Recover checkpoints, reap stale leases, and check Kaggle jobs")
    p_resume.add_argument("--reattach-kaggle", action="store_true", help="Poll and collect active Kaggle jobs")
    p_resume.add_argument("--dev-dir", default=None, help="Sealed dev/ directory for reattached Kaggle evaluation")
    p_resume.add_argument("--labels", default=None, help="Sealed dev_labels.csv for reattached Kaggle evaluation")
    p_resume.add_argument("--metric", default="roc_auc", help="Evaluation metric for reattached jobs")
    p_resume.add_argument("--kaggle-mock", default=None, help="Optional Kaggle mock fixture")

    sub.add_parser("status", parents=[sub_shared], help="Inspect directors, OOF leaderboard, Apex, Lineage, Artifacts, and Kaggle jobs")

    p_steer = sub.add_parser("steer", parents=[sub_shared], help="Enqueue epoch-fenced steering directive for a director")
    p_steer.add_argument("--director-id", required=True)
    p_steer.add_argument("--directive", required=True)
    p_steer.add_argument("--min-epoch", type=int, default=None)

    p_pause = sub.add_parser("pause", parents=[sub_shared], help="Pause a running director cleanly at next turn boundary")
    p_pause.add_argument("--director-id", required=True)

    p_cancel = sub.add_parser("cancel", parents=[sub_shared], help="Cancel a running director cleanly at next turn boundary")
    p_cancel.add_argument("--director-id", required=True)

    p_vb = sub.add_parser("verify-bundle", parents=[sub_shared], help="Verify mlrescurix.bundle.v3 SHA-256 manifest via Rust spine")
    p_vb.add_argument("--bundle-dir", required=True)

    p_gc = sub.add_parser("gc", parents=[sub_shared], help="Run Apex-protected garbage collection")
    p_gc.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            return _cmd_init(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "resume":
            return _cmd_resume(args)
        if args.command == "status":
            return _cmd_status(args)
        if args.command == "steer":
            return _cmd_steer(args)
        if args.command == "pause":
            return _cmd_set_director_status(args, "paused")
        if args.command == "cancel":
            return _cmd_set_director_status(args, "cancelled")
        if args.command == "verify-bundle":
            return _cmd_verify_bundle(args)
        if args.command == "gc":
            return _cmd_gc(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
