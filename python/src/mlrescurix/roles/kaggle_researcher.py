"""Fresh-context KaggleResearcher role using DeepSeek Web Search + `SKILL.md` playbooks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..agent.artifacts import ArtifactRegistry
from ..agent.react_loop import MockPathProvider, ReActResult, ToolRegistry, run_react_loop
from ..agent.skills import SkillLoader
from ..rust_bridge import RustHarnessBridge

RESEARCHER_SYSTEM_PROMPT = """You are MLRescurix's KaggleResearcher.
Given a problem framing and DataDossier, use `web_search` and `load_skill` to synthesize SOTA architectures,
feature engineering strategies, validation safeguards, and loss functions tailored to the problem.
Never include raw dataset rows or secrets in search queries.
Save your grounded findings via `save_research_brief`."""


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return slug[:48] or "brief"


class KaggleResearcher:
    """Queries DeepSeek Web Search and loads `SKILL.md` playbooks to write research briefs."""

    def __init__(
        self,
        bridge: RustHarnessBridge,
        skill_loader: SkillLoader,
        artifact_registry: ArtifactRegistry,
    ):
        self.bridge = bridge
        self.skills = skill_loader
        self.artifacts = artifact_registry

    async def run(
        self,
        topic: str,
        *,
        data_dossier: Optional[Dict[str, Any]] = None,
        forbidden_tokens: Sequence[str] = (),
        max_turns: int = 8,
        search_mock_path: Optional[Path | str] = None,
        mock_path_provider: Optional[MockPathProvider] = None,
    ) -> Dict[str, Any]:
        saved_briefs: List[Dict[str, Any]] = []
        registry = ToolRegistry()

        def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
            return self.bridge.web_search(
                query=query,
                max_results=max_results,
                forbidden_tokens=list(forbidden_tokens),
                mock_path=search_mock_path,
            )

        def list_skills() -> List[Dict[str, str]]:
            return self.skills.list_skills()

        def load_skill(name: str) -> str:
            return self.skills.load_skill(name)

        def save_research_brief(title: str, markdown_content: str, summary: str = "") -> Dict[str, Any]:
            fname = f"research_{_slugify(title)}.md"
            out_path = self.artifacts.artifacts_dir / fname
            out_path.write_text(markdown_content, encoding="utf-8")
            art = self.artifacts.register(
                out_path,
                kind="research_brief",
                summary=summary or title,
                producer="kaggle_researcher",
            )
            saved_briefs.append(
                {
                    "title": title,
                    "path": str(out_path),
                    "content": markdown_content,
                    "artifact": art,
                }
            )
            return art

        registry.add(
            "web_search",
            "Run privacy-scrubbed DeepSeek web search for SOTA ML methods and architectures.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            web_search,
        )
        registry.add(
            "list_skills",
            "List available modular SKILL.md playbooks.",
            {"type": "object", "properties": {}},
            list_skills,
        )
        registry.add(
            "load_skill",
            "Load a specific SKILL.md playbook by name.",
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            load_skill,
        )
        registry.add(
            "save_research_brief",
            "Persist a markdown research brief into the artifact registry.",
            {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "markdown_content": {"type": "string"},
                    "summary": {"type": "string", "default": ""},
                },
                "required": ["title", "markdown_content"],
            },
            save_research_brief,
        )

        dossier_str = ""
        if data_dossier:
            dossier_str = f"\n\nDataDossier summary:\n{data_dossier}"

        react_res: ReActResult = await run_react_loop(
            self.bridge,
            role="researcher",
            system_prompt=RESEARCHER_SYSTEM_PROMPT,
            user_prompt=f"Research SOTA ML strategies for: {topic}{dossier_str}",
            registry=registry,
            max_turns=max_turns,
            mock_path_provider=mock_path_provider,
        )

        return {
            "topic": topic,
            "briefs": saved_briefs,
            "final_text": react_res.final_text,
            "turns_used": react_res.turns_used,
            "tool_calls_executed": react_res.tool_calls_executed,
        }
