"""Tool framework: Tool, ToolResult, ToolContext, ToolRegistry.

Permission gating lives in :meth:`ToolRegistry.dispatch`: every call is
checked against ``ctx.permission_checker`` first. Ask decisions need an
approver — headless/auto contexts set ``ctx.auto_approve`` to convert
Ask → Allow; the interactive UI sets ``ctx.approval_callback`` (AllowOnce /
AllowAlways(pattern), persisted via session grants / Deny); with neither,
Ask becomes a denial ("requires approval"). Deny is never converted.
"""

from __future__ import annotations

import difflib
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lecode.config.models import Config, ToolsConfig
from lecode.permission import AllowAlways, Decision, Deny, PermissionChecker
from lecode.permission.checker import CheckResult
from lecode.providers.types import ChatMessage
from lecode.telemetry import capture_exception, record_tool_call

#: Cap on tool-argument JSON size (guard against runaway payloads).
MAX_ARGS_BYTES = 1_000_000


def change_summary(path: Path, cwd: Path, old: str, new: str) -> str:
    """``src/x.py +3 -1``: a file change for display (``ToolResult.metadata``)."""
    added = removed = 0
    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
    for row in diff:
        if row.startswith(("+++", "---")):
            continue
        if row.startswith("+"):
            added += 1
        elif row.startswith("-"):
            removed += 1
    try:
        shown = str(path.relative_to(cwd))
    except ValueError:
        shown = str(path)
    return f"{shown} +{added} -{removed}"


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (object)

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise NotImplementedError


@dataclass
class ToolContext:
    """Everything a tool needs at call time; later phases attach registries."""

    cwd: Path
    config: Config
    permission_checker: PermissionChecker
    session: Any | None = None  # lecode.session.storage.Session, when in a session
    session_store: Any | None = None  # SessionStore; grants persist when set
    session_perms: Any | None = None  # SessionPermissions backing the checker
    auto_approve: bool = False  # headless mode: Ask becomes Allow
    #: Interactive approver: async ``(tool_name, args, reason) -> ApprovalDecision``.
    #: Set by the TUI; ``None`` keeps Ask as a denial ("requires approval").
    approval_callback: Any | None = None
    #: Interactive questioner: async ``(questions) -> list[dict]`` of per-question
    #: ``{"question": ..., "answers": [...]}`` / ``{"question": ..., "dismissed": True}``.
    #: Set by the TUI; ``None`` makes ``ask_user`` degrade to "decide yourself".
    question_callback: Any | None = None
    read_paths: set[str] = field(default_factory=set)  # files read (edit guard)
    todos: list[dict[str, Any]] = field(default_factory=list)  # todo_write state
    extras: dict[str, Any] = field(default_factory=dict)  # memory/MCP/subagent seams
    #: Live model catalog (modality checks, pricing); ``None`` → empty, fail-open.
    catalog: Any | None = None  # lecode.providers.catalog.Catalog
    #: Durable project identity, independent of the active checkout/cwd.
    project_root: Path | None = None
    #: Transient checkout/worktree label for source context.
    scope: str | None = None
    #: Read-only source recall for children without session persistence.
    recall_context: Any | None = None
    #: Epoch of the provider request which produced this tool invocation.
    memory_generation: int | None = None


def grant_always(ctx: ToolContext, tool: str, pattern: str) -> None:
    """Record a session "allow always" grant, persisting it when possible.

    Grants persist to the session JSONL only when the context carries both a
    session and its store.
    """
    if ctx.session_perms is not None:
        ctx.session_perms.grant(tool, pattern)
    if ctx.session is not None and ctx.session_store is not None:
        ctx.session_store.grant_permission(ctx.session, tool, pattern)


async def _fire_permission_hook(
    ctx: ToolContext,
    event: str,
    tool_name: str,
    args: dict[str, Any],
    *,
    decision: str | None = None,
) -> None:
    """Fire an observational PermissionRequest/PermissionResult hook event."""
    dispatcher = ctx.extras.get("hooks")
    if dispatcher is None or not dispatcher.handlers.get(event):
        return
    await dispatcher.fire(event, tool_name=tool_name, tool_args=args, decision=decision)


async def authorize_tool(
    name: str, args: dict[str, Any], ctx: ToolContext, check: CheckResult
) -> ToolResult | None:
    """Enforce a verdict for the exact arguments about to execute.

    Shared by initial dispatch and hook-rewritten inputs; approvals apply to
    these arguments, never to a previously approved command or action.
    """
    if check.decision == Decision.DENY:
        return ToolResult(f"denied: {check.reason}", is_error=True)
    if check.decision != Decision.ASK:
        return None
    # Deferred import: hooks.decorator wraps this module's tools.
    from lecode.hooks import PERMISSION_REQUEST, PERMISSION_RESULT

    if ctx.auto_approve:
        await _fire_permission_hook(ctx, PERMISSION_RESULT, name, args, decision="auto")
    elif ctx.approval_callback is None:
        await _fire_permission_hook(ctx, PERMISSION_RESULT, name, args, decision="deny")
        return ToolResult(
            f"denied: requires approval ({check.reason})",
            is_error=True,
            metadata={"needs_approval": True},
        )
    else:
        await _fire_permission_hook(ctx, PERMISSION_REQUEST, name, args)
        approval = await ctx.approval_callback(name, args, check.reason)
        if isinstance(approval, Deny):
            await _fire_permission_hook(ctx, PERMISSION_RESULT, name, args, decision="deny")
            return ToolResult(f"denied by user ({check.reason})", is_error=True)
        if isinstance(approval, AllowAlways):
            grant_always(ctx, name, approval.pattern)
        await _fire_permission_hook(
            ctx,
            PERMISSION_RESULT,
            name,
            args,
            decision="allow_always" if isinstance(approval, AllowAlways) else "allow_once",
        )
    return None


class ToolRegistry:
    """Named tools; ``allowed`` and ``limits`` apply to every registration, including later ones."""

    def __init__(
        self,
        tools: list[Tool] | None = None,
        *,
        allowed: Iterable[str] | None = None,
        limits: ToolsConfig | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self._allowed = frozenset(allowed) if allowed is not None else None
        self._limits = limits or ToolsConfig()
        for tool in tools or []:
            self.register(tool)

    def permits(self, name: str) -> bool:
        return (self._allowed is None or name in self._allowed) and self._limits.permits(name)

    def register(self, tool: Tool) -> None:
        if self.permits(tool.name):
            self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """Drop one tool by exact name (no-op when unknown)."""
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def openai_tool_specs(self) -> list[dict[str, Any]]:
        """The OpenAI ``tools=[...]`` payload for all registered tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in (self._tools[name] for name in self.names())
        ]

    async def dispatch(
        self, call_id: str, name: str, args_json: str, ctx: ToolContext
    ) -> ChatMessage:
        """Permission-check, parse, and run one tool call; never raises.

        Returns a ``role: tool`` message dict for the conversation history.
        """
        message, _ = await self.dispatch_result(call_id, name, args_json, ctx)
        return message

    async def dispatch_result(
        self, call_id: str, name: str, args_json: str, ctx: ToolContext
    ) -> tuple[ChatMessage, ToolResult]:
        """Like :meth:`dispatch`, but also returns the :class:`ToolResult`.

        The runner uses this to report error status through its events
        without leaking it into the wire message.
        """
        result = await self._execute(name, args_json, ctx)
        # Wire content: normally the text; tools may attach content parts
        # (the read tool's image rendering) via result metadata.
        content = result.metadata.get("content_parts") or result.content
        message: ChatMessage = {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": content,
        }
        return message, result

    async def _execute(self, name: str, args_json: str, ctx: ToolContext) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(f"error: unknown tool '{name}'", is_error=True)
        if len(args_json) > MAX_ARGS_BYTES:
            return ToolResult("error: tool arguments too large", is_error=True)
        try:
            args = json.loads(args_json) if args_json.strip() else {}
        except json.JSONDecodeError as e:
            return ToolResult(f"error: invalid tool arguments JSON: {e}", is_error=True)
        if not isinstance(args, dict):
            return ToolResult("error: tool arguments must be a JSON object", is_error=True)

        denied = await authorize_tool(name, args, ctx, ctx.permission_checker.check(name, args))
        if denied is not None:
            return denied

        try:
            started = time.monotonic()
            result = await tool.run(args, ctx)
            record_tool_call(name, is_error=result.is_error, duration_s=time.monotonic() - started)
            return result
        except Exception as e:  # tools never crash the loop
            record_tool_call(name, is_error=True, duration_s=time.monotonic() - started)
            capture_exception(e, context=f"tool:{name}")
            return ToolResult(f"error: {type(e).__name__}: {e}", is_error=True)
