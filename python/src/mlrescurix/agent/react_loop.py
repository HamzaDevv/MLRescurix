"""Native OpenAI-style `tool_calls` ReAct engine powered by `RustHarnessBridge.chat`."""

from __future__ import annotations

import asyncio
import inspect
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from ..rust_bridge import RustHarnessBridge

DEFAULT_MAX_TOOL_OUTPUT_CHARS = 8000
DEFAULT_MAX_CONTEXT_TOKENS = 64000


def truncate_tool_output(text: str, max_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS) -> str:
    """Bound tool output size while preserving both head and tail context."""
    if max_chars < 64:
        max_chars = 64
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.6)
    tail = max_chars - head - 48
    omitted = len(text) - head - max(0, tail)
    if tail <= 0:
        return text[:max_chars] + f"\n...[truncated {omitted} chars]"
    return f"{text[:head]}\n\n...[truncated {omitted} chars]...\n\n{text[-tail:]}"


def estimate_message_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    """Lightweight deterministic token estimator (~4 chars per token + overhead)."""
    total = 0
    for msg in messages:
        total += 6
        content = msg.get("content")
        if isinstance(content, str):
            total += max(1, len(content) // 4)
        elif content is not None:
            total += max(1, len(json.dumps(content, default=str)) // 4)
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list):
            total += max(1, len(json.dumps(tcs, default=str)) // 4)
    return total


def compact_history(
    messages: List[Dict[str, Any]],
    *,
    keep_recent: int = 6,
) -> List[Dict[str, Any]]:
    """Compact older conversation turns while keeping system, initial prompt, and recent tool pairs intact."""
    if len(messages) <= keep_recent + 2:
        return list(messages)

    head: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        head.append(messages[idx])
        idx += 1
    if idx < len(messages) and messages[idx].get("role") == "user":
        head.append(messages[idx])
        idx += 1

    split_idx = max(idx, len(messages) - max(2, keep_recent))
    # Never split in the middle of tool responses or right after an assistant tool_calls turn
    while split_idx < len(messages) and messages[split_idx].get("role") == "tool":
        split_idx += 1
    if split_idx > idx and split_idx < len(messages):
        prev = messages[split_idx - 1]
        if prev.get("role") == "assistant" and prev.get("tool_calls"):
            split_idx -= 1

    middle = messages[idx:split_idx]
    if len(middle) < 2:
        return list(messages)

    summary_lines: List[str] = ["[COMPACTED_HISTORY] Earlier ReAct steps summarized:"]
    for m in middle:
        role = m.get("role", "unknown")
        if role == "assistant" and m.get("tool_calls"):
            names = [
                str(tc.get("function", {}).get("name", "?"))
                for tc in (m.get("tool_calls") or [])
            ]
            summary_lines.append(f"- assistant called tools: {', '.join(names)}")
        elif role == "tool":
            tname = m.get("name", "tool")
            snippet = str(m.get("content") or "").replace("\n", " ")[:180]
            summary_lines.append(f"- tool[{tname}] -> {snippet}")
        else:
            snippet = str(m.get("content") or "").replace("\n", " ")[:220]
            if snippet:
                summary_lines.append(f"- {role}: {snippet}")

    compacted_msg = {"role": "user", "content": "\n".join(summary_lines[:40])}
    return [*head, compacted_msg, *messages[split_idx:]]


@dataclass
class ToolSpec:
    """Declarative definition for an OpenAI-style function tool."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]

    def to_openai_dict(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Deterministic dispatcher for ReAct agent tools (supports sync and async handlers)."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def add(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Callable[..., Any],
    ) -> None:
        self.register(
            ToolSpec(
                name=name,
                description=description,
                parameters=parameters,
                handler=handler,
            )
        )

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def openai_tools(self) -> List[Dict[str, Any]]:
        return [spec.to_openai_dict() for spec in self._tools.values()]

    async def execute(
        self,
        name: str,
        arguments_raw: str | Dict[str, Any],
        *,
        max_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    ) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({"error": f"Unknown tool '{name}'", "available_tools": self.names()})

        try:
            if isinstance(arguments_raw, dict):
                kwargs = dict(arguments_raw)
            elif isinstance(arguments_raw, str):
                stripped = arguments_raw.strip()
                kwargs = json.loads(stripped) if stripped else {}
            else:
                kwargs = {}
            if not isinstance(kwargs, dict):
                raise ValueError("Tool arguments must decode to a JSON object")
        except Exception as exc:
            return json.dumps({"error": f"Invalid arguments JSON for '{name}': {exc}"})

        try:
            res = spec.handler(**kwargs)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, str):
                text = res
            else:
                text = json.dumps(res, default=str, ensure_ascii=False)
        except Exception as exc:
            text = json.dumps({"error": f"Tool '{name}' failed: {exc}", "error_type": type(exc).__name__})

        return truncate_tool_output(text, max_chars=max_output_chars)


@dataclass
class ReActResult:
    """Structured execution result and telemetry for a ReAct loop run."""

    final_text: str
    messages: List[Dict[str, Any]]
    turns_used: int
    tool_calls_executed: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    total_latency_ms: int
    compactions: int
    stopped_reason: str
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)


MockPathProvider = Callable[[str, int, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]], Optional[Path]]
TurnHook = Callable[[int, List[Dict[str, Any]]], Awaitable[Optional[Dict[str, Any]]] | Optional[Dict[str, Any]]]


class ScriptedChatMockRouter:
    """Test helper mapping role -> ordered list of `ChatResponse` dicts, writing temp fixture JSONs per call."""

    def __init__(self, temp_dir: Path, scripts_by_role: Dict[str, List[Dict[str, Any]]]):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.queues: Dict[str, List[Dict[str, Any]]] = {
            role: list(items) for role, items in scripts_by_role.items()
        }
        self._counter = 0

    def next_mock_path(
        self,
        role: str,
        turn: int,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
    ) -> Optional[Path]:
        queue = self.queues.get(role)
        if not queue:
            raise RuntimeError(f"ScriptedChatMockRouter has no queued response for role '{role}' at turn {turn}")
        resp = queue.pop(0)
        self._counter += 1
        p = self.temp_dir / f"mock_{role}_{self._counter}.json"
        p.write_text(json.dumps([resp]), encoding="utf-8")
        return p


async def run_react_loop(
    bridge: RustHarnessBridge,
    *,
    role: str,
    system_prompt: str,
    user_prompt: str,
    registry: ToolRegistry,
    max_turns: int = 16,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    compaction_trigger_ratio: Optional[float] = None,
    max_tool_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    on_turn_start: Optional[TurnHook] = None,
    mock_path_provider: Optional[MockPathProvider] = None,
    initial_messages: Optional[List[Dict[str, Any]]] = None,
    run_tag: Optional[str] = None,
) -> ReActResult:
    """Execute a native OpenAI `tool_calls` ReAct loop via `RustHarnessBridge.chat`."""
    cfg = bridge.config
    req_max_tokens = max_tokens or cfg.provider.max_tokens
    req_temp = cfg.provider.temperature if temperature is None else temperature
    ratio = (
        compaction_trigger_ratio
        if compaction_trigger_ratio is not None
        else cfg.orchestrator.context_compaction_trigger_ratio
    )
    tag = run_tag or uuid.uuid4().hex[:8]

    if initial_messages is not None:
        messages = [dict(m) for m in initial_messages]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    tools_payload = registry.openai_tools() or None
    turns_used = 0
    tool_calls_executed = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    latency_ms = 0
    compactions = 0
    tool_trace: List[Dict[str, Any]] = []
    final_text = ""
    stopped_reason = "max_turns"

    for turn in range(1, max(1, int(max_turns)) + 1):
        if on_turn_start is not None:
            hook_out = on_turn_start(turn, messages)
            if inspect.isawaitable(hook_out):
                hook_out = await hook_out
            if isinstance(hook_out, dict):
                for extra in hook_out.get("inject_messages", []) or []:
                    if isinstance(extra, dict):
                        messages.append(extra)
                    else:
                        messages.append({"role": "user", "content": str(extra)})
                if hook_out.get("stop"):
                    stopped_reason = str(hook_out.get("reason") or "stopped_by_hook")
                    final_text = str(hook_out.get("final_text") or final_text)
                    break

        est_tokens = estimate_message_tokens(messages)
        if est_tokens >= int(max_context_tokens * ratio):
            compacted = compact_history(messages)
            if len(compacted) < len(messages):
                messages = compacted
                compactions += 1

        mock_path = (
            mock_path_provider(role, turn, messages, tools_payload)
            if mock_path_provider is not None
            else None
        )
        req_id = f"{bridge.project_id}:{role}:{tag}:t{turn}:{uuid.uuid4().hex[:8]}"
        resp = await asyncio.to_thread(
            bridge.chat,
            messages,
            req_id,
            role=role,
            tools=tools_payload,
            max_tokens=req_max_tokens,
            temperature=req_temp,
            model=model,
            mock_path=mock_path,
        )

        turns_used += 1
        usage = resp.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        cached_tokens += int(usage.get("cached_tokens") or 0)
        latency_ms += int(resp.get("latency_ms") or 0)

        content = resp.get("content")
        tool_calls = resp.get("tool_calls") or []

        assistant_msg: Dict[str, Any] = {"role": "assistant"}
        if content is not None:
            assistant_msg["content"] = content
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        elif content is None:
            assistant_msg["content"] = ""
        messages.append(assistant_msg)

        if not tool_calls:
            final_text = str(content or "")
            stopped_reason = str(resp.get("finish_reason") or "stop")
            break

        for tc in tool_calls:
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            fn_args = fn.get("arguments", "{}")
            tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")

            result_str = await registry.execute(
                fn_name,
                fn_args,
                max_output_chars=max_tool_output_chars,
            )
            tool_calls_executed += 1
            tool_trace.append(
                {
                    "turn": turn,
                    "tool": fn_name,
                    "call_id": tc_id,
                    "output_preview": result_str[:240],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": result_str,
                }
            )

    return ReActResult(
        final_text=final_text,
        messages=messages,
        turns_used=turns_used,
        tool_calls_executed=tool_calls_executed,
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        total_cached_tokens=cached_tokens,
        total_latency_ms=latency_ms,
        compactions=compactions,
        stopped_reason=stopped_reason,
        tool_trace=tool_trace,
    )
