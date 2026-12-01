"""Experiment Lineage Graph tracking source diffs, deltas, verdicts, and `LINEAGE.md`."""

from __future__ import annotations

import difflib
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..rust_bridge import RustHarnessBridge


def compute_source_diff(
    parent_source_path: Optional[Path | str],
    current_source_path: Path | str,
) -> Tuple[str, str]:
    """Compute unified source diff and its SHA-256 digest."""
    cur_p = Path(current_source_path)
    cur_lines = cur_p.read_text(encoding="utf-8").splitlines(keepends=True) if cur_p.is_file() else []

    if parent_source_path is not None and Path(parent_source_path).is_file():
        par_p = Path(parent_source_path)
        par_lines = par_p.read_text(encoding="utf-8").splitlines(keepends=True)
        diff_lines = list(
            difflib.unified_diff(
                par_lines,
                cur_lines,
                fromfile=str(par_p.name),
                tofile=str(cur_p.name),
            )
        )
        diff_text = "".join(diff_lines)
        if not diff_text:
            diff_text = f"# identical source ({cur_p.name})\n"
    else:
        diff_text = "".join(
            difflib.unified_diff([], cur_lines, fromfile="/dev/null", tofile=str(cur_p.name))
        )

    diff_sha = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()
    return diff_text, diff_sha


class LineageGraph:
    """Persists experiment parent-child lineage into SQLite and renders `LINEAGE.md`."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        project_dir: Path | str,
        lineage_relpath: str = "LINEAGE.md",
    ):
        self.bridge = bridge
        self.project_dir = Path(project_dir).resolve()
        self.lineage_path = (self.project_dir / lineage_relpath).resolve()

    def record(
        self,
        *,
        candidate_id: str,
        mutation_kind: str,
        hypothesis_summary: str,
        current_source_path: Path | str,
        parent_source_path: Optional[Path | str] = None,
        parent_candidate_id: Optional[str] = None,
        director_id: Optional[str] = None,
        eval_id: Optional[str] = None,
        cv_score: Optional[float] = None,
        delta_cv_score: Optional[float] = None,
        verdict: str = "pending",
        diff_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        if diff_sha256 is None:
            _, diff_sha = compute_source_diff(parent_source_path, current_source_path)
        else:
            diff_sha = diff_sha256

        if delta_cv_score is None and cv_score is not None and parent_candidate_id:
            existing = {r["candidate_id"]: r for r in self.list_lineage()}
            par = existing.get(parent_candidate_id)
            if par and par.get("cv_score") is not None:
                delta_cv_score = float(cv_score) - float(par["cv_score"])

        rec = self.bridge.record_lineage(
            candidate_id=candidate_id,
            mutation_kind=mutation_kind,
            hypothesis_summary=hypothesis_summary,
            diff_sha256=diff_sha,
            director_id=director_id,
            parent_candidate_id=parent_candidate_id,
            eval_id=eval_id,
            cv_score=cv_score,
            delta_cv_score=delta_cv_score,
            verdict=verdict,
        )
        self.render_markdown()
        return rec

    def list_lineage(self) -> List[Dict[str, Any]]:
        return self.bridge.list_lineage()

    def ancestors(self, candidate_id: str) -> Set[str]:
        rows = {r["candidate_id"]: r for r in self.list_lineage()}
        seen: Set[str] = set()
        cur: Optional[str] = candidate_id
        while cur and cur not in seen:
            seen.add(cur)
            node = rows.get(cur)
            cur = node.get("parent_candidate_id") if node else None
        return seen

    def render_markdown(self) -> Path:
        rows = self.list_lineage()
        lines = [
            "# Experiment Lineage Graph",
            "",
            f"- Project: `{self.bridge.project_id}`",
            f"- Total experiments: {len(rows)}",
            "",
            "| Candidate | Parent | Track | Mutation | CV Score | Delta CV | Verdict | Diff SHA (12) | Hypothesis |",
            "|---|---|---|---|---:|---:|---|---|---|",
        ]
        for r in rows:
            cv_str = f"{r['cv_score']:.6f}" if r.get("cv_score") is not None else "-"
            d_str = (
                f"{r['delta_cv_score']:+.6f}"
                if r.get("delta_cv_score") is not None
                else "-"
            )
            hyp = str(r.get("hypothesis_summary", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(
                "| `{cid}` | {par} | {dir} | `{mut}` | {cv} | {delta} | **{verdict}** | `{sha}` | {hyp} |".format(
                    cid=r.get("candidate_id", ""),
                    par=f"`{r['parent_candidate_id']}`" if r.get("parent_candidate_id") else "-",
                    dir=r.get("director_id") or "-",
                    mut=r.get("mutation_kind", ""),
                    cv=cv_str,
                    delta=d_str,
                    verdict=r.get("verdict", "pending"),
                    sha=str(r.get("diff_sha256", ""))[:12],
                    hyp=hyp,
                )
            )
        lines.append("")
        self.lineage_path.parent.mkdir(parents=True, exist_ok=True)
        self.lineage_path.write_text("\n".join(lines), encoding="utf-8")
        return self.lineage_path
