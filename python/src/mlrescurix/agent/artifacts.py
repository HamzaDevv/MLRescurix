"""Open-ended Artifact Registry with SHA-256 verification and auto-maintained `artifacts/INDEX.md`."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..rust_bridge import RustHarnessBridge


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ArtifactRegistry:
    """Stores arbitrary artifact types (`.md`, `.png`, `.svg`, `.json`, `.html`, `.parquet`, etc.) in SQLite + `INDEX.md`."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        project_dir: Path | str,
        index_relpath: str = "artifacts/INDEX.md",
    ):
        self.bridge = bridge
        self.project_dir = Path(project_dir).resolve()
        self.index_path = (self.project_dir / index_relpath).resolve()
        self.artifacts_dir = self.index_path.parent
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def _assert_not_lockbox(self, resolved_path: Path) -> None:
        parts = set(resolved_path.parts)
        if "lockbox" in parts or resolved_path.name == "holdout_labels.csv":
            raise PermissionError(f"Lockbox guard: cannot register '{resolved_path}' as an artifact")

    def register(
        self,
        path: Path | str,
        *,
        kind: str,
        summary: str,
        producer: str,
        director_id: Optional[str] = None,
        candidate_id: Optional[str] = None,
        artifact_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw_p = Path(path)
        resolved = raw_p.resolve() if raw_p.is_absolute() else (self.project_dir / raw_p).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Artifact file does not exist: {resolved}")
        self._assert_not_lockbox(resolved)

        cleaned_kind = kind.strip()
        if not cleaned_kind:
            raise ValueError("Artifact 'kind' must be a non-empty string")

        digest = file_sha256(resolved)
        try:
            rel_or_abs = str(resolved.relative_to(self.project_dir))
        except ValueError:
            rel_or_abs = str(resolved)

        rec = self.bridge.register_artifact(
            kind=cleaned_kind,
            path=rel_or_abs,
            sha256=digest,
            summary=summary.strip(),
            producer=producer.strip() or "agent",
            director_id=director_id,
            candidate_id=candidate_id,
            artifact_id=artifact_id,
        )
        self.render_index()
        return rec

    def list_artifacts(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.bridge.list_artifacts(kind=kind)

    def render_index(self) -> Path:
        rows = self.list_artifacts()
        lines = [
            "# Artifacts Index",
            "",
            f"- Project: `{self.bridge.project_id}`",
            f"- Total artifacts: {len(rows)}",
            "",
            "| Artifact ID | Kind | Producer | Candidate | Path | SHA-256 (12) | Summary |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            summary_esc = str(r.get("summary", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(
                "| {aid} | `{kind}` | {prod} | {cand} | `{path}` | `{sha}` | {summary} |".format(
                    aid=r.get("artifact_id", ""),
                    kind=r.get("kind", ""),
                    prod=r.get("producer", ""),
                    cand=r.get("candidate_id") or "-",
                    path=r.get("path", ""),
                    sha=str(r.get("sha256", ""))[:12],
                    summary=summary_esc,
                )
            )
        lines.append("")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text("\n".join(lines), encoding="utf-8")
        return self.index_path

    def verify_checksums(self) -> Dict[str, bool]:
        status: Dict[str, bool] = {}
        for r in self.list_artifacts():
            p = Path(r["path"])
            resolved = p if p.is_absolute() else (self.project_dir / p)
            status[r["artifact_id"]] = resolved.is_file() and file_sha256(resolved) == r["sha256"]
        return status
