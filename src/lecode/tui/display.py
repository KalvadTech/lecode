"""Small display helpers shared by the TUI renderers."""

from __future__ import annotations

from rich.cells import cell_len, set_cell_size

from lecode.tui.themes import Theme

#: Run status -> (glyph, theme slot), for the roster and the feed alike.
STATUS_GLYPHS: dict[str, tuple[str, str]] = {
    "running": ("●", "accent"),
    "queued": ("○", "muted"),
    "waiting": ("◌", "warning"),
    "done": ("✔", "success"),
    "ok": ("✔", "success"),
    "error": ("✗", "error"),
    "failed": ("✗", "error"),
    "cancelled": ("⊘", "muted"),
    "stopped": ("■", "muted"),
    "interrupted": ("!", "warning"),
}


def status_glyph(status: str, theme: Theme, default: str = "running") -> tuple[str, str]:
    """``(glyph, color)`` for a run status; unknown ones use ``default``'s entry."""
    glyph, slot = STATUS_GLYPHS.get(status, STATUS_GLYPHS[default])
    return glyph, getattr(theme, slot)


def clip_cells(text: str, width: int) -> str:
    """Cut ``text`` to ``width`` terminal cells with ``…``, wide characters included."""
    if cell_len(text) <= width:
        return text
    return set_cell_size(text, max(0, width - 1)).rstrip() + "…"
