"""Progressive-disclosure `SKILL.md` loader and leak-guarded per-project `MEMORY.md` manager."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List

_FORBIDDEN_MEMORY_PATTERNS = (
    re.compile(r"holdout_score", re.IGNORECASE),
    re.compile(r"holdout_eval", re.IGNORECASE),
    re.compile(r"holdout_labels", re.IGNORECASE),
    re.compile(r"lockbox/holdout", re.IGNORECASE),
)


def _parse_frontmatter(text: str) -> tuple[Dict[str, str], str]:
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        return {}, text
    lines = stripped.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text
    meta: Dict[str, str] = {}
    for line in lines[1:end_idx]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip().strip('"').strip("'")
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


class SkillLoader:
    """Discovers and loads modular `skills/<name>/SKILL.md` playbooks on demand."""

    def __init__(self, skills_dir: Path | str):
        self.skills_dir = Path(skills_dir).resolve()

    def list_skills(self) -> List[Dict[str, str]]:
        """Return lightweight skill metadata (name, description, path) without loading bodies."""
        if not self.skills_dir.is_dir():
            return []
        out: List[Dict[str, str]] = []
        for entry in sorted(self.skills_dir.iterdir()):
            if not entry.is_dir():
                continue
            skill_file = entry / "SKILL.md"
            if not skill_file.is_file():
                continue
            meta, _ = _parse_frontmatter(skill_file.read_text(encoding="utf-8"))
            out.append(
                {
                    "name": meta.get("name") or entry.name,
                    "description": meta.get("description") or "",
                    "path": str(skill_file),
                }
            )
        return out

    def load_skill(self, name: str) -> str:
        """Load the full `SKILL.md` playbook for `name` safely (no path traversal)."""
        cleaned = name.strip()
        if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            raise ValueError(f"Invalid skill name '{name}'")

        direct = self.skills_dir / cleaned / "SKILL.md"
        if direct.is_file():
            return direct.read_text(encoding="utf-8")

        if self.skills_dir.is_dir():
            for entry in sorted(self.skills_dir.iterdir()):
                skill_file = entry / "SKILL.md"
                if skill_file.is_file():
                    meta, _ = _parse_frontmatter(skill_file.read_text(encoding="utf-8"))
                    if meta.get("name") == cleaned:
                        return skill_file.read_text(encoding="utf-8")

        available = [s["name"] for s in self.list_skills()]
        raise FileNotFoundError(f"Skill '{name}' not found. Available skills: {available}")


class ProjectMemoryManager:
    """Manages per-project `MEMORY.md` lessons with strict Lockbox/holdout guards."""

    def __init__(self, memory_path: Path | str):
        self.memory_path = Path(memory_path)

    def ensure_initialized(self, project_id: str = "") -> None:
        if self.memory_path.is_file():
            return
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Project Memory{f' ({project_id})' if project_id else ''}\n\n"
            "> Verified dataset, hardware, and validation lessons (zero holdout/lockbox info).\n\n"
        )
        self.memory_path.write_text(header, encoding="utf-8")

    def read(self) -> str:
        if not self.memory_path.is_file():
            return ""
        return self.memory_path.read_text(encoding="utf-8")

    def append(self, entry: str, *, category: str = "lesson", author: str = "agent") -> str:
        text = entry.strip()
        if not text:
            raise ValueError("Memory entry must not be empty")
        for pat in _FORBIDDEN_MEMORY_PATTERNS:
            if pat.search(text):
                raise PermissionError(
                    f"Lockbox guard blocked MEMORY.md write matching forbidden pattern '{pat.pattern}'"
                )
        self.ensure_initialized()
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        line = f"- [{ts} UTC] ({category} | {author}): {text}\n"
        with self.memory_path.open("a", encoding="utf-8") as f:
            f.write(line)
        return line.strip()
