"""Shared helpers for slash-command handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lecode.tui import name_prompt

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


# -- helpers ------------------------------------------------------------------


def _busy(app: TuiApp) -> bool:
    """Session-switching commands refuse while a turn is in flight."""
    if app.turn_busy():
        app.feed.error("finish or cancel the current turn first (Ctrl-C)")
        return True
    return False


def _refused_under_safe(app: TuiApp, command: str, why: str) -> bool:
    """Refuse a command that writes to the repository in a ``--safe`` session."""
    if not app.runtime.ctx.permission_checker.hard_read_only:
        return False
    app.feed.error(f"{command}: refused under --safe ({why})")
    return True


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict)]
        return " ".join(parts).strip()
    return str(content or "").strip()


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


async def _ask_name(app: TuiApp) -> str | None:
    """The shared session-name prompt; ``None`` on abort."""
    name = await name_prompt.prompt_session_name(app.store)
    if name is None:
        app.feed.info("cancelled")
    return name
