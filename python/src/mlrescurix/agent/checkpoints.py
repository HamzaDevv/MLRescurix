"""Persistent resumable checkpoints and crash recovery over SQLite WAL."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..rust_bridge import RustHarnessBridge
from .artifacts import file_sha256


class CheckpointManager:
    """Saves/restores director & orchestrator checkpoints and coordinates crash recovery."""

    def __init__(self, bridge: RustHarnessBridge, project_dir: Path | str):
        self.bridge = bridge
        self.project_dir = Path(project_dir).resolve()
        self.checkpoints_dir = self.project_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        *,
        state_json: Dict[str, Any],
        director_id: Optional[str] = None,
        turn_epoch: int = 0,
        candidate_id: Optional[str] = None,
        eval_id: Optional[str] = None,
        source_path: Optional[Path | str] = None,
        workspace_dir: Optional[Path | str] = None,
        snapshot_workspace: bool = False,
        checkpoint_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        ckpt_id = checkpoint_id or f"ckpt-{director_id or 'orch'}-e{turn_epoch}-{uuid.uuid4().hex[:8]}"
        src_sha: Optional[str] = None
        if source_path is not None and Path(source_path).is_file():
            src_sha = file_sha256(Path(source_path))

        snapshot_dir: Optional[Path] = None
        if snapshot_workspace and workspace_dir is not None and Path(workspace_dir).is_dir():
            ws = Path(workspace_dir).resolve()
            snapshot_dir = self.checkpoints_dir / ckpt_id / "workspace"
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            for item in ws.iterdir():
                if item.name in ("lockbox", ".git", "__pycache__"):
                    continue
                if item.is_file() and item.suffix in (".py", ".json", ".md", ".yaml", ".yml", ".toml"):
                    shutil.copy2(item, snapshot_dir / item.name)
                elif item.is_dir() and item.name == "candidates":
                    shutil.copytree(
                        item,
                        snapshot_dir / "candidates",
                        dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pt", "*.pth", "*.bin", "*.safetensors"),
                    )

        return self.bridge.save_checkpoint(
            state_json=state_json,
            director_id=director_id,
            turn_epoch=turn_epoch,
            candidate_id=candidate_id,
            eval_id=eval_id,
            source_sha256=src_sha,
            workspace_snapshot_dir=snapshot_dir,
            checkpoint_id=ckpt_id,
        )

    def get_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        return self.bridge.get_checkpoint(checkpoint_id)

    def list_checkpoints(self, director_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.bridge.list_checkpoints(director_id=director_id)

    def restore_checkpoint(
        self,
        checkpoint_id: str,
        *,
        target_workspace_dir: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        ckpt = self.bridge.get_checkpoint(checkpoint_id)
        if ckpt is None:
            raise FileNotFoundError(f"Checkpoint '{checkpoint_id}' not found")

        restored_files: List[str] = []
        snap_raw = ckpt.get("workspace_snapshot_dir")
        if snap_raw and target_workspace_dir is not None:
            snap_dir = Path(snap_raw)
            target_ws = Path(target_workspace_dir).resolve()
            if snap_dir.is_dir():
                target_ws.mkdir(parents=True, exist_ok=True)
                for src in snap_dir.rglob("*"):
                    if not src.is_file():
                        continue
                    rel = src.relative_to(snap_dir)
                    dst = target_ws / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    restored_files.append(str(rel))

        return {
            "checkpoint": ckpt,
            "restored_files": restored_files,
        }

    def recover_on_resume(self) -> Dict[str, Any]:
        """Reap dead worker leases and gather active directors, Kaggle jobs, and checkpoints."""
        snap = self.bridge.recover_state()
        latest_by_director: Dict[str, Dict[str, Any]] = {}
        for ck in snap.get("checkpoints", []):
            did = ck.get("director_id") or "__orchestrator__"
            if did not in latest_by_director:
                latest_by_director[did] = ck
        snap["latest_checkpoints"] = latest_by_director
        return snap
