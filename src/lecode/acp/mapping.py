"""Pure conversions between lecode's runner/session shapes and ACP schema models."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from acp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    ContentToolCallContent,
    EmbeddedResourceContentBlock,
    FileEditToolCallContent,
    HttpMcpServer,
    McpServerStdio,
    PermissionOption,
    PlanEntry,
    ResourceContentBlock,
    SseMcpServer,
    TextContentBlock,
    TextResourceContents,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)

from lecode.agent.runner import ToolCall, ToolResult
from lecode.config.models import McpServerConfig
from lecode.multimodal import describe_content
from lecode.permission.checker import AllowAlways, AllowOnce, ApprovalDecision, Deny
from lecode.permission.patterns import target_of

ToolKind = Literal[
    "read", "edit", "delete", "move", "search", "execute", "think", "fetch", "switch_mode", "other"
]
StopReason = Literal["end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled"]

_KINDS: dict[str, ToolKind] = {
    "read": "read",
    "list_dir": "read",
    "index": "read",
    "lsp_diagnostics": "read",
    "memory_read": "read",
    "memory_list": "read",
    "tasks_list": "read",
    "tasks_output": "read",
    "grep": "search",
    "find_files": "search",
    "tool_search": "search",
    "memory_search": "search",
    "memory_recall": "search",
    "edit": "edit",
    "write": "edit",
    "bash": "execute",
    "task": "think",
}

_PATH_TOOLS = frozenset({"read", "write", "edit", "list_dir"})
_TITLE_MAX = 120
_OLD_TEXT_MAX = 256 * 1024

APPROVE_ONCE = "approve_once"
APPROVE_ALWAYS = "approve_always"
REJECT = "reject"

APPROVAL_OPTIONS = [
    PermissionOption(option_id=APPROVE_ONCE, name="Approve once", kind="allow_once"),
    PermissionOption(
        option_id=APPROVE_ALWAYS, name="Approve for this session", kind="allow_always"
    ),
    PermissionOption(option_id=REJECT, name="Reject", kind="reject_once"),
]

_PLAN_STATUS: dict[str, Literal["pending", "in_progress", "completed"]] = {
    "pending": "pending",
    "in_progress": "in_progress",
    "done": "completed",
}


def parse_arguments(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def tool_kind(name: str) -> ToolKind:
    return _KINDS.get(name, "other")


def tool_title(name: str, args: Mapping[str, Any]) -> str:
    target = target_of(name, dict(args)).splitlines()[0] if args else ""
    if not target or target == "{}":
        return name
    title = f"{name}: {target}"
    return title if len(title) <= _TITLE_MAX else title[: _TITLE_MAX - 1] + "…"


def _absolute(path: str, cwd: Path) -> str:
    return str((cwd / path).resolve()) if path else str(cwd)


def tool_locations(name: str, args: Mapping[str, Any], cwd: Path) -> list[ToolCallLocation] | None:
    path = args.get("path")
    if name not in _PATH_TOOLS or not isinstance(path, str) or not path:
        return None
    return [ToolCallLocation(path=_absolute(path, cwd))]


def _current_text(path: Path) -> str | None:
    try:
        if path.stat().st_size > _OLD_TEXT_MAX:
            return None
        return path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        return None


def tool_diff(
    name: str, args: Mapping[str, Any], cwd: Path, *, read_current: bool = True
) -> list[Any] | None:
    """A diff block for file writes, so clients can render the change inline.

    ``read_current`` puts the present text of a file under ``cwd`` in a ``write``
    diff; only valid before the write runs, so history replay turns it off.
    """
    path = args.get("path")
    if not isinstance(path, str) or not path:
        return None
    if name == "write" and isinstance(args.get("content"), str):
        target = _absolute(path, cwd)
        # Read before permission checks run: stay inside the project.
        inside = Path(target).is_relative_to(cwd.resolve())
        old = _current_text(Path(target)) if read_current and inside else None
        return [FileEditToolCallContent(path=target, old_text=old, new_text=args["content"])]
    old, new = args.get("old_string"), args.get("new_string")
    if name == "edit" and isinstance(old, str) and isinstance(new, str):
        return [FileEditToolCallContent(path=_absolute(path, cwd), old_text=old, new_text=new)]
    return None


def _text(text: str) -> TextContentBlock:
    return TextContentBlock(type="text", text=text)


def tool_call_start(
    event: ToolCall, cwd: Path, *, status: Any = "in_progress", replay: bool = False
) -> ToolCallStart:
    args = parse_arguments(event.arguments)
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=event.id,
        title=tool_title(event.name, args),
        kind=tool_kind(event.name),
        status=status,
        raw_input=args,
        locations=tool_locations(event.name, args, cwd),
        content=tool_diff(event.name, args, cwd, read_current=not replay),
    )


def tool_call_done(event: ToolResult) -> ToolCallProgress:
    content: list[Any] = []
    if event.content:
        content.append(ContentToolCallContent(type="content", content=_text(event.content)))
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=event.id,
        status="failed" if event.is_error else "completed",
        content=content or None,
    )


def agent_text(text: str) -> AgentMessageChunk:
    return AgentMessageChunk(session_update="agent_message_chunk", content=_text(text))


def agent_thought(text: str) -> AgentThoughtChunk:
    return AgentThoughtChunk(session_update="agent_thought_chunk", content=_text(text))


def user_text(text: str) -> UserMessageChunk:
    return UserMessageChunk(session_update="user_message_chunk", content=_text(text))


def plan_update(todos: Iterable[Mapping[str, Any]]) -> AgentPlanUpdate:
    entries = [
        PlanEntry(
            content=str(todo.get("title", "")),
            priority="medium",
            status=_PLAN_STATUS.get(str(todo.get("status")), "pending"),
        )
        for todo in todos
    ]
    return AgentPlanUpdate(session_update="plan", entries=entries)


def stop_reason(lecode_reason: str) -> StopReason:
    return "max_turn_requests" if lecode_reason == "max_turns" else "end_turn"


def prompt_text(blocks: Sequence[Any]) -> str:
    """Flatten ACP prompt blocks into one user message.

    Embedded resources are inlined with their URI; links become ``@uri``
    references the model can open with its own tools.
    """
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, TextContentBlock):
            parts.append(block.text)
        elif isinstance(block, EmbeddedResourceContentBlock):
            resource = block.resource
            if isinstance(resource, TextResourceContents):
                parts.append(f'<context uri="{resource.uri}">\n{resource.text}\n</context>')
            else:
                parts.append(f"@{resource.uri}")
        elif isinstance(block, ResourceContentBlock):
            parts.append(f"@{block.uri}")
    return "\n\n".join(part for part in parts if part)


def approval_decision(
    option_id: str | None, name: str, args: Mapping[str, Any]
) -> ApprovalDecision:
    if option_id == APPROVE_ONCE:
        return AllowOnce()
    if option_id == APPROVE_ALWAYS:
        return AllowAlways(pattern=target_of(name, dict(args)))
    return Deny()


def question_options(question: Mapping[str, Any]) -> list[PermissionOption]:
    options = [
        PermissionOption(option_id=f"opt_{i}", name=str(option["label"]), kind="allow_once")
        for i, option in enumerate(question.get("options") or [])
    ]
    options.append(PermissionOption(option_id="skip", name="Skip", kind="reject_once"))
    return options


def question_answer(question: Mapping[str, Any], option_id: str | None) -> dict[str, Any]:
    options = question.get("options") or []
    if option_id is not None and option_id.startswith("opt_"):
        index = int(option_id.removeprefix("opt_"))
        if 0 <= index < len(options):
            return {"question": question["question"], "answers": [options[index]["label"]]}
    return {"question": question["question"], "dismissed": True}


def replay_updates(history: Sequence[Mapping[str, Any]], cwd: Path) -> list[Any]:
    """Session updates that rebuild a stored conversation in a client (``session/load``)."""
    updates: list[Any] = []
    for message in history:
        role = message.get("role")
        content = message.get("content")
        if role == "user" and content:
            updates.append(user_text(describe_content(content)))
        elif role == "assistant":
            if isinstance(content, str) and content:
                updates.append(agent_text(content))
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                event = ToolCall(
                    id=str(call.get("id", "")),
                    name=str(function.get("name", "")),
                    arguments=str(function.get("arguments", "")),
                )
                updates.append(tool_call_start(event, cwd, status="completed", replay=True))
        elif role == "tool" and isinstance(content, str):
            updates.append(
                tool_call_done(
                    ToolResult(
                        id=str(message.get("tool_call_id", "")),
                        name="",
                        content=content,
                        is_error=False,
                    )
                )
            )
    return updates


def mcp_server_config(server: object) -> McpServerConfig | None:
    """A client-provided ACP MCP server as a ``[mcp.servers]`` entry; None if unsupported."""
    if isinstance(server, McpServerStdio):
        return McpServerConfig(
            transport="stdio",
            command=server.command,
            args=list(server.args),
            env={e.name: e.value for e in server.env},
        )
    if isinstance(server, HttpMcpServer | SseMcpServer):
        return McpServerConfig(
            transport="http" if isinstance(server, HttpMcpServer) else "sse",
            url=server.url,
            headers={h.name: h.value for h in server.headers},
        )
    return None
