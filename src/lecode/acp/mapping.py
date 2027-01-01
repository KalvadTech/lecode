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
    AvailableCommand,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    ContentToolCallContent,
    Cost,
    CurrentModeUpdate,
    EmbeddedResourceContentBlock,
    FileEditToolCallContent,
    HttpMcpServer,
    ImageContentBlock,
    McpServerStdio,
    PermissionOption,
    PlanEntry,
    ResourceContentBlock,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionInfoUpdate,
    SseMcpServer,
    TextContentBlock,
    TextResourceContents,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    UnstructuredCommandInput,
    UsageUpdate,
    UserMessageChunk,
)

from lecode.agent.runner import ToolCall, ToolResult
from lecode.config.models import McpServerConfig, ThinkingLevel
from lecode.multimodal import MessageContent, describe_content
from lecode.permission.checker import AllowAlways, AllowOnce, ApprovalDecision, Deny
from lecode.permission.patterns import target_of
from lecode.providers.types import ContentPart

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


def prompt_content(blocks: Sequence[Any]) -> MessageContent:
    """The user message for ACP prompt blocks: plain text, or text plus images."""
    text = prompt_text(blocks)
    images = [b for b in blocks if isinstance(b, ImageContentBlock)]
    if not images:
        return text
    parts: list[ContentPart] = [{"type": "text", "text": text}] if text else []
    parts += [
        {"type": "image_url", "image_url": {"url": f"data:{b.mime_type};base64,{b.data}"}}
        for b in images
    ]
    return parts


def parse_command(text: str) -> tuple[str, str] | None:
    """``("name", "args")`` for a prompt that starts with ``/name``; else None."""
    if not text.startswith("/"):
        return None
    name, _, args = text[1:].partition(" ")
    if not name or "/" in name or "\n" in name:
        return None
    return name, args.strip()


def commands_update(commands: Iterable[tuple[str, str, str | None]]) -> AvailableCommandsUpdate:
    """``(name, description, input hint)`` rows as the client's ``/`` menu."""
    return AvailableCommandsUpdate(
        session_update="available_commands_update",
        available_commands=[
            AvailableCommand(
                name=name,
                description=description,
                input=UnstructuredCommandInput(hint=hint) if hint else None,
            )
            for name, description, hint in commands
        ],
    )


MODE_OPTION = "mode"
MODEL_OPTION = "model"
THINKING_OPTION = "thinking"


def config_options(
    mode: str,
    modes: Iterable[tuple[str, str, str | None]],
    model: str,
    models: Iterable[tuple[str, str]],
    thinking: ThinkingLevel,
    levels: Iterable[ThinkingLevel],
) -> list[SessionConfigOptionSelect | Any]:
    """Mode, model and thinking pickers.

    ``modes`` are ``(id, name, description)``, ``models`` are ``(id, name)``.
    Clients that get config options show the mode from the ``mode`` option and
    ignore the separate ``modes`` state, so the mode must be one of them.
    """
    thinking_choices = list(levels)
    if thinking not in thinking_choices:
        thinking_choices.append(thinking)
    choices = [SessionConfigSelectOption(value=mid, name=name) for mid, name in models]
    if model not in {c.value for c in choices}:
        choices.insert(0, SessionConfigSelectOption(value=model, name=model))
    return [
        SessionConfigOptionSelect(
            type="select",
            id=MODE_OPTION,
            name="Mode",
            category="mode",
            current_value=mode,
            options=[
                SessionConfigSelectOption(value=mid, name=name, description=description)
                for mid, name, description in modes
            ],
        ),
        SessionConfigOptionSelect(
            type="select",
            id=MODEL_OPTION,
            name="Model",
            category="model",
            current_value=model,
            options=choices,
        ),
        SessionConfigOptionSelect(
            type="select",
            id=THINKING_OPTION,
            name="Thinking",
            category="thought_level",
            current_value=thinking,
            options=[
                SessionConfigSelectOption(value=level, name=level.title())
                for level in thinking_choices
            ],
        ),
    ]


def mode_update(mode: str) -> CurrentModeUpdate:
    return CurrentModeUpdate(session_update="current_mode_update", current_mode_id=mode)


def _compaction_meta(
    trigger: str, before: int | None, after: int | None = None, error: str | None = None
) -> dict[str, Any]:
    # The `_meta.contextCompaction` tool-call convention (codex-acp, claude-agent-acp):
    # clients render it as a compaction marker, others as a plain tool call.
    payload: dict[str, Any] = {"version": 1, "trigger": trigger}
    if before is not None:
        payload["preTokens"] = before
    if after is not None:
        payload["postTokens"] = after
    if error is not None:
        payload["error"] = error
    return {"contextCompaction": payload}


def compaction_start(call_id: str, trigger: str, before: int | None) -> ToolCallStart:
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=call_id,
        title="Compacting context",
        kind="other",
        status="in_progress",
        field_meta=_compaction_meta(trigger, before),
    )


def compaction_done(
    call_id: str, trigger: str, before: int | None, error: str | None = None
) -> ToolCallProgress:
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=call_id,
        status="failed" if error else "completed",
        content=[ContentToolCallContent(type="content", content=_text(error))] if error else None,
        field_meta=_compaction_meta(trigger, before, error=error),
    )


_WORKER_STATUS: dict[str, Literal["pending", "in_progress", "completed", "failed"]] = {
    "queued": "pending",
    "running": "in_progress",
    "waiting": "in_progress",
    "done": "completed",
    "completed": "completed",
}


def worker_status(state: str) -> Literal["pending", "in_progress", "completed", "failed"]:
    return _WORKER_STATUS.get(state, "failed")


def worker_card(
    worker: Any, *, first: bool, result_text: str | None = None
) -> ToolCallStart | ToolCallProgress:
    """A worker as a tool card: created on first sight, then status and result updates."""
    call_id = f"worker-{worker.id}"
    status = worker_status(worker.state)
    totals = worker.usage_totals
    raw_output = {
        "state": worker.state,
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "cost_usd": totals.cost_usd,
    }
    content = None
    if result_text or worker.error:
        content = [
            ContentToolCallContent(type="content", content=_text(result_text or worker.error))
        ]
    if first:
        title = f"@{worker.agent}" + (f": {worker.description}" if worker.description else "")
        return ToolCallStart(
            session_update="tool_call",
            tool_call_id=call_id,
            title=title if len(title) <= _TITLE_MAX else title[: _TITLE_MAX - 1] + "…",
            kind="think",
            status=status,
            content=content,
            raw_output=raw_output,
        )
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=call_id,
        status=status,
        content=content,
        raw_output=raw_output,
    )


def config_update(options: list[Any]) -> ConfigOptionUpdate:
    return ConfigOptionUpdate(session_update="config_option_update", config_options=options)


def usage_update(used: int, size: int, cost_usd: float | None) -> UsageUpdate:
    return UsageUpdate(
        session_update="usage_update",
        used=used,
        size=size,
        cost=Cost(amount=cost_usd, currency="USD") if cost_usd is not None else None,
    )


def title_update(title: str, updated_at: str | None = None) -> SessionInfoUpdate:
    return SessionInfoUpdate(
        session_update="session_info_update", title=title, updated_at=updated_at
    )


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
