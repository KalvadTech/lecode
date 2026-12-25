"""``/status``: context usage, its split by source, and session cost."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lecode.agent.builder import runtime_prompt_sections
from lecode.session.stats import session_stats
from lecode.tui.statusline import format_cost, human_tokens

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp

_MCP_PREFIX = "mcp:"
_ATTACHMENT_PARTS = ("image_url", "file", "input_audio")


@dataclass
class Group:
    """One top-level context bucket; ``parts`` are ``(label, chars)``."""

    label: str
    parts: list[tuple[str, int]] = field(default_factory=list)
    tokens: int = 0
    part_tokens: list[tuple[str, int]] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(chars for _, chars in self.parts)


def _tool_group(specs: Iterable[dict[str, Any]]) -> Group:
    builtin = 0
    servers: dict[str, int] = {}
    for spec in specs:
        name = str(spec.get("function", {}).get("name", ""))
        size = len(json.dumps(spec, ensure_ascii=False))
        if name.startswith(_MCP_PREFIX):
            server = name.split(":", 2)[1]
            servers[server] = servers.get(server, 0) + size
        else:
            builtin += size
    parts = [("built-in", builtin)] if builtin else []
    parts += [(f"mcp {server}", size) for server, size in sorted(servers.items())]
    return Group("tool schemas", parts)


def _content_chars(content: Any) -> tuple[int, int]:
    """``(text chars, attachment parts)`` of a message's content."""
    if isinstance(content, list):
        chars = 0
        attachments = 0
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in _ATTACHMENT_PARTS:
                attachments += 1
            else:
                chars += len(str(part.get("text", "")))
        return chars, attachments
    return len(str(content or "")), 0


def _message_group(history: Sequence[Mapping[str, Any]]) -> tuple[Group, int]:
    """The non-system messages by role, plus the count of attachment parts."""
    sizes = {"user": 0, "assistant": 0, "tool results": 0}
    attachments = 0
    for message in history:
        role = message.get("role")
        if role == "system":
            continue
        chars, count = _content_chars(message.get("content"))
        attachments += count
        if role == "assistant":
            calls = message.get("tool_calls") or []
            chars += len(json.dumps(calls, ensure_ascii=False)) if calls else 0
            sizes["assistant"] += chars
        elif role == "tool":
            sizes["tool results"] += chars
        else:
            sizes["user"] += chars
    return Group("messages", [(k, v) for k, v in sizes.items() if v]), attachments


def context_breakdown(
    sections: Sequence[tuple[str, str]],
    tool_specs: Iterable[dict[str, Any]],
    history: Sequence[Mapping[str, Any]],
    context_used: int,
) -> tuple[list[Group], int, int]:
    """Split the context into groups; returns ``(groups, total tokens, attachments)``.

    Each part is sized in characters, then scaled so the parts add up to
    ``context_used`` (the provider's real count). With no real count yet,
    four characters per token is assumed.
    """
    system = Group("system prompt", [(label, len(text)) for label, text in sections])
    messages, attachments = _message_group(history)
    groups = [g for g in (system, _tool_group(tool_specs), messages) if g.parts]
    total_chars = sum(g.chars for g in groups)
    total = context_used if context_used > 0 else total_chars // 4
    ratio = total / total_chars if total_chars else 0.0
    for group in groups:
        group.part_tokens = [(label, round(chars * ratio)) for label, chars in group.parts]
        group.tokens = sum(tokens for _, tokens in group.part_tokens)
    return groups, total, attachments


def _pct(part: int, whole: int) -> str:
    return f"{round(100 * part / whole)}%" if whole > 0 else "-"


def render_status(
    groups: Sequence[Group],
    total: int,
    window: int,
    *,
    measured: bool,
    attachments: int,
    pending: int,
    usage: tuple[int, int, float, bool],
    cost_scope: str = "session, workers included",
    cached: tuple[int, int] = (0, 0),
) -> str:
    """``cached`` is the main conversation's (cache-read, total) input tokens."""
    rows: list[tuple[str, str, str]] = []
    for group in groups:
        rows.append((group.label, human_tokens(group.tokens), _pct(group.tokens, total)))
        rows += [(f"  {label}", human_tokens(tokens), "") for label, tokens in group.part_tokens]
    if window > 0:
        rows.append(("free", human_tokens(max(0, window - total)), _pct(window - total, window)))
    width = max(len(label) for label, _, _ in rows) if rows else 0
    used = f"context: {human_tokens(total)} / {human_tokens(window)} ({_pct(total, window)})"
    lines = [used if measured else used + " (estimated, no model call yet)"]
    lines += [f"  {label:<{width}}  {tokens:>7}  {pct:>4}".rstrip() for label, tokens, pct in rows]
    lines.append("  split is estimated from text size and scaled to the total")
    if attachments:
        lines.append(f"  {attachments} attachment(s) in context are not counted in the split")
    if pending:
        lines.append(f"  {pending} pending /add file(s) not in context yet")
    input_tokens, output_tokens, cost_usd, incomplete = usage
    cost = "unknown" if incomplete and not cost_usd else format_cost(cost_usd)
    lines.append(
        f"cost: {cost} ({cost_scope})"
        f" · {human_tokens(input_tokens)} in / {human_tokens(output_tokens)} out"
        + (" · incomplete" if incomplete else "")
    )
    if cached[0]:
        lines.append(f"cache: {_pct(*cached)} of this conversation's input was read from cache")
    return "\n".join(lines)


async def cmd_status(app: TuiApp, args: list[str]) -> None:
    """``/status``: context usage by source, plus session tokens and cost."""
    status = app.status
    stats = session_stats(app.store, app.session)
    groups, total, attachments = context_breakdown(
        runtime_prompt_sections(app.runtime),
        app.runtime.registry.openai_tool_specs(),
        app.history,
        status.context_used,
    )
    app.feed.info(
        render_status(
            groups,
            total,
            status.context_window,
            measured=status.context_used > 0,
            attachments=attachments,
            pending=len(app.attachments),
            usage=app.current_session_usage(),
            cached=(stats.conversation_cached_tokens, stats.conversation_input_tokens),
        )
    )
