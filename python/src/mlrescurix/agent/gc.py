"""Apex-protected dead-code, scratch, and heavy checkpoint garbage collection."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from ..rust_bridge import RustHarnessBridge

HEAVY_WEIGHT_SUFFIXES = frozenset({".pt", ".pth", ".safetensors", ".bin", ".ckpt", ".onnx"})
PROTECTED_REPORT_SUFFIXES = frozenset({".md", ".png", ".svg", ".html"})
PROTECTED_FILENAMES = frozenset(
    {
        "INDEX.md",
        "LINEAGE.md",
        "APEX.md",
        "MEMORY.md",
        "error_forensics.json",
        "progress.jsonl",
        "state.sqlite",
        "state.sqlite-wal",
        "state.sqlite-shm",
    }
)
PROTECTED_TOP_DIRS = frozenset({"lockbox", "dev", "artifacts", "skills"})


@dataclass
class GCReport:
    """Summary of pruned artifacts/branches and strictly protected Apex assets."""

    pruned_files: List[str] = field(default_factory=list)
    pruned_dirs: List[str] = field(default_factory=list)
    bytes_reclaimed: int = 0
    protected_paths_count: int = 0
    dry_run: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pruned_files": list(self.pruned_files),
            "pruned_dirs": list(self.pruned_dirs),
            "bytes_reclaimed": int(self.bytes_reclaimed),
            "protected_paths_count": int(self.protected_paths_count),
            "dry_run": bool(self.dry_run),
        }


def _collect_protected_paths(
    bridge: RustHarnessBridge,
    project_dir: Path,
    apex_candidate_ids: Set[str],
    ancestor_ids: Set[str],
    active_candidate_ids: Set[str],
) -> Set[Path]:
    protected: Set[Path] = set()
    keep_cids = apex_candidate_ids | ancestor_ids | active_candidate_ids

    for entry in bridge.list_apex():
        if entry.get("oof_path"):
            protected.add(Path(entry["oof_path"]).resolve())
        if entry.get("source_path"):
            protected.add(Path(entry["source_path"]).resolve())

    for art in bridge.list_artifacts():
        p = Path(art["path"])
        resolved = p.resolve() if p.is_absolute() else (project_dir / p).resolve()
        protected.add(resolved)

    # Protect candidate directories for all Apex + ancestor + active candidates
    for cid in keep_cids:
        for match in project_dir.rglob(cid):
            protected.add(match.resolve())

    return protected


def gc_prune(
    bridge: RustHarnessBridge,
    project_dir: Path | str,
    *,
    apex_candidate_ids: Optional[Iterable[str]] = None,
    ancestor_ids: Optional[Iterable[str]] = None,
    active_candidate_ids: Optional[Iterable[str]] = None,
    keep_failed_checkpoints: bool = False,
    dry_run: bool = False,
) -> GCReport:
    """Prune non-Apex heavy weights & failed scratch dirs while preserving Apex, lineage, and reports."""
    proj = Path(project_dir).resolve()
    apex_set = set(apex_candidate_ids or {e["candidate_id"] for e in bridge.list_apex()})
    anc_set = set(ancestor_ids or ())
    active_set = set(active_candidate_ids or ())

    # Also auto-include parent chains of Apex champions from SQLite lineage
    lineage_rows = {r["candidate_id"]: r for r in bridge.list_lineage()}
    for cid in list(apex_set):
        cur: Optional[str] = cid
        seen: Set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            anc_set.add(cur)
            node = lineage_rows.get(cur)
            cur = node.get("parent_candidate_id") if node else None

    keep_cids = apex_set | anc_set | active_set
    protected_paths = _collect_protected_paths(bridge, proj, apex_set, anc_set, active_set)

    report = GCReport(protected_paths_count=len(protected_paths), dry_run=dry_run)

    def _is_protected(path: Path) -> bool:
        resolved = path.resolve()
        if resolved in protected_paths:
            return True
        for pp in protected_paths:
            if pp.is_dir() and (resolved == pp or pp in resolved.parents):
                return True
            if resolved.is_dir() and (pp == resolved or resolved in pp.parents):
                return True
        if resolved.name in PROTECTED_FILENAMES:
            return True
        if resolved.suffix.lower() in PROTECTED_REPORT_SUFFIXES:
            return True
        try:
            rel_parts = resolved.relative_to(proj).parts
        except ValueError:
            return True
        if rel_parts and rel_parts[0] in PROTECTED_TOP_DIRS:
            return True
        for part in rel_parts:
            if part in keep_cids:
                return True
        return False

    if not proj.is_dir():
        return report

    # 1. Prune heavy weight files belonging to non-Apex / non-active candidates
    for path in sorted(proj.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in HEAVY_WEIGHT_SUFFIXES and not _is_protected(path):
            size = path.stat().st_size
            report.pruned_files.append(str(path))
            report.bytes_reclaimed += size
            if not dry_run:
                path.unlink(missing_ok=True)

    # 2. Prune failed/superseded scratch/work/branch directories for non-Apex candidates
    scratch_names = {"tmp", "scratch", "branches", "work"}
    for path in sorted(proj.rglob("*"), reverse=True):
        if not path.is_dir():
            continue
        if path.name not in scratch_names:
            continue
        if _is_protected(path):
            continue
        # Only prune if nothing protected sits inside this directory
        contains_protected = any(_is_protected(child) for child in path.rglob("*"))
        if contains_protected:
            continue
        dir_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        report.pruned_dirs.append(str(path))
        report.bytes_reclaimed += dir_bytes
        if not dry_run:
            shutil.rmtree(path, ignore_errors=True)

    # 3. Optionally prune failed candidate directories under tracks/*/candidates/<cid>
    if not keep_failed_checkpoints:
        for cid, row in lineage_rows.items():
            verdict = str(row.get("verdict") or "").lower()
            if cid in keep_cids:
                continue
            if verdict in ("reject", "failed", "superseded"):
                for cand_dir in proj.glob(f"tracks/*/candidates/{cid}"):
                    if cand_dir.is_dir() and not _is_protected(cand_dir):
                        for f in list(cand_dir.rglob("*")):
                            if f.is_file() and not _is_protected(f):
                                sz = f.stat().st_size
                                report.pruned_files.append(str(f))
                                report.bytes_reclaimed += sz
                                if not dry_run:
                                    f.unlink(missing_ok=True)

    return report
