"""The one fixed statusline.

Two-line layout, state first::

    <state> · <model> [reasoning] · ctx ▓▓▓░░ 84.0k/200k 42% · $0.0123 · ctrl-c stops
    <folder> · <branch>@<hash> <diff-stat> · session <name> · agent <agent> · 25.0 tok/s

While a worker is focused, line 2 names it after the session and the cost
reads ``total $…``: it stays the session-wide spend, workers included.

Not user-configurable. When a line is too wide, optional segments are
dropped from the end first; only then is the line cut.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rich.text import Text

from lecode.extras.proc import run_proc
from lecode.tui.themes import Theme

#: Braille spinner frames cycled while the agent is running.
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

#: Width of the context meter in blocks.
METER_BLOCKS = 5

#: Git subprocess timeout in seconds.
_GIT_TIMEOUT_S = 2.0


class StatusLineState(StrEnum):
    """What the agent is doing right now."""

    IDLE = "idle"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    QUESTION = "question"


@dataclass
class GitInfo:
    """Snapshot of the repo state shown on the statusline's first line."""

    branch: str | None = None
    commit: str | None = None  # short hash
    diff: str | None = None  # compact shortstat, e.g. "±3 +10 -2"


@dataclass
class StatusState:
    """Everything the statusline needs to render one frame."""

    session_name: str
    agent: str
    model: str
    cwd: Path | str
    git: GitInfo | None = None
    #: Reasoning-level override label ("High", "None", …); None at baseline.
    reasoning: str | None = None
    context_used: int = 0
    context_window: int = 200_000
    input_tokens: int = 0
    output_tokens: int = 0
    #: Completed responses measured in this session since launch.
    timed_output_tokens: int = 0
    model_elapsed_s: float = 0.0
    cost_usd: float = 0.0
    usage_incomplete: bool = False
    state: StatusLineState = StatusLineState.IDLE
    spinner_frame: int = 0
    #: What is running right now ("thinking", "running bash", …); shown with
    #: the spinner instead of a printed activity line (which flickered).
    activity: str | None = None
    #: Seconds since the current turn started; shown while running.
    turn_elapsed_s: float = 0.0
    #: The focused worker (``@explore 1a2b3c4d``); None = the main session.
    focus: str | None = None


def human_tokens(n: int) -> str:
    """Format a token count compactly: ``400`` → ``0.4k``, ``1234`` → ``1.2k``."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 100:
        return f"{n / 1000:.1f}k"
    return str(n)


def format_elapsed(seconds: float) -> str:
    """``42s`` under a minute, ``3m05s`` above."""
    whole = int(seconds)
    if whole < 60:
        return f"{whole}s"
    return f"{whole // 60}m{whole % 60:02d}s"


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for live context growth."""
    return max(1, len(text) // 4)


def format_cost(cost_usd: float, *, incomplete: bool = False) -> str:
    """Four decimals under one dollar, two at or above; no known spend is "unknown"."""
    if incomplete and not cost_usd:
        return "unknown"
    return f"${cost_usd:.4f}" if cost_usd < 1 else f"${cost_usd:.2f}"


def context_meter(used: int, window: int) -> tuple[str, int]:
    """Return the ``(bar, percent)`` pair for the context meter."""
    ratio = min(max(used / window, 0.0), 1.0) if window > 0 else 0.0
    filled = 0 if ratio == 0 else math.ceil(ratio * METER_BLOCKS)
    return "▓" * filled + "░" * (METER_BLOCKS - filled), round(ratio * 100)


def _state_segment(state: StatusState) -> tuple[str, str]:
    """Plain text and theme-color name for the trailing state segment."""
    if state.state is StatusLineState.RUNNING:
        text = SPINNER_FRAMES[state.spinner_frame % len(SPINNER_FRAMES)]
        if state.activity:
            text += f" {state.activity}…"
        text += f" {format_elapsed(state.turn_elapsed_s)}"
        color = "accent"
    elif state.state is StatusLineState.AWAITING_APPROVAL:
        text = "awaiting approval"
        color = "permission"
    elif state.state is StatusLineState.QUESTION:
        text = "awaiting answer"
        color = "permission"
    else:
        text = "ready"
        color = "success"
    return text, color


#: Context fill ratios at which the ctx segment turns warning / error.
CTX_WARN_RATIO = 0.80
CTX_ERROR_RATIO = 0.95


def _ctx_style(used: int, window: int, theme: Theme) -> str:
    ratio = used / window if window > 0 else 0.0
    if ratio >= CTX_ERROR_RATIO:
        return theme.error
    if ratio >= CTX_WARN_RATIO:
        return theme.warning
    return theme.text


def _fit(segments: list[tuple[Text, bool]], sep: Text, width: int) -> Text:
    """Join segments; drop optional ones from the end until the line fits.

    ``segments`` is ``(text, required)``. If the required ones alone are
    still too wide, the joined line is cut with an ellipsis.
    """
    kept = list(segments)

    def join(parts: list[tuple[Text, bool]]) -> Text:
        line = Text()
        for i, (seg, _) in enumerate(parts):
            if i:
                line.append_text(sep.copy())
            line.append_text(seg)
        return line

    line = join(kept)
    while line.cell_len > width:
        optional = [i for i, (_, required) in enumerate(kept) if not required]
        if not optional:
            break
        del kept[optional[-1]]
        line = join(kept)
    line.truncate(width, overflow="ellipsis")
    return line


def render_statusline(state: StatusState, theme: Theme, width: int = 100) -> Text:
    """Render the fixed two-line statusline, fitted to ``width``."""
    sep = Text(" · ", style=theme.muted)

    def seg(*parts: tuple[str, str]) -> Text:
        text = Text()
        for value, style in parts:
            text.append(value, style=style)
        return text

    # Line 1: state · model · ctx · cost; the model is dropped first.
    state_seg, state_color = _state_segment(state)
    bar, pct = context_meter(state.context_used, state.context_window)
    model = seg((state.model, theme.text))
    if state.reasoning is not None:
        model.append(f" {state.reasoning}", style=theme.muted)
    line1 = _fit(
        [
            (seg((state_seg, getattr(theme, state_color))), True),
            (model, False),
            (
                seg(
                    ("ctx ", theme.muted),
                    (
                        f"{bar} {human_tokens(state.context_used)}"
                        f"/{human_tokens(state.context_window)} {pct}%",
                        _ctx_style(state.context_used, state.context_window, theme),
                    ),
                ),
                True,
            ),
            (
                seg(
                    ("total " if state.focus else "", theme.muted),
                    (
                        format_cost(state.cost_usd)
                        + (" incomplete" if state.usage_incomplete else ""),
                        theme.warning if state.usage_incomplete else theme.muted,
                    ),
                ),
                True,
            ),
        ]
        + (
            [(seg(("ctrl-c stops", theme.muted)), False)]
            if state.state is StatusLineState.RUNNING
            else []
        ),
        sep,
        width,
    )

    # Line 2: folder · git · session · agent · speed
    segments: list[tuple[Text, bool]] = [(seg((Path(state.cwd).name, theme.accent)), True)]
    if state.git is not None and state.git.branch:
        git = seg((state.git.branch, theme.muted))
        if state.git.commit:
            git.append(f"@{state.git.commit}", style=theme.muted)
        if state.git.diff:
            git.append(f" {state.git.diff}", style=theme.muted)
        segments.append((git, False))
    session = seg(("session ", theme.muted), (state.session_name, theme.accent))
    if state.focus:
        session.append(" → ", style=theme.muted)
        session.append(state.focus, style=theme.permission)
    segments.append((session, state.focus is not None))
    segments.append((seg(("agent ", theme.muted), (state.agent, theme.accent)), False))
    if state.model_elapsed_s > 0:
        speed = state.timed_output_tokens / state.model_elapsed_s
        segments.append((seg((f"{speed:.1f} tok/s", theme.muted)), False))
    line2 = _fit(segments, sep, width)

    text = Text()
    text.append_text(line1)
    text.append("\n")
    text.append_text(line2)
    return text


async def _git(args: list[str], cwd: Path | str) -> str | None:
    """Run one git command, returning stripped stdout or ``None`` on failure."""
    try:
        result = await run_proc(["git", *args], cwd=cwd, timeout=_GIT_TIMEOUT_S)
    except OSError:
        return None
    if result.exit_code != 0 or result.timed_out:
        return None
    return result.stdout.strip() or None


def _compact_shortstat(text: str | None) -> str | None:
    """Compact ``git diff --shortstat`` output: ``±3 +10 -2``; ``None`` when clean."""
    if not text:
        return None
    files = re.search(r"(\d+) files? changed", text)
    ins = re.search(r"(\d+) insertions?", text)
    dele = re.search(r"(\d+) deletions?", text)
    parts = [f"±{files.group(1)}" if files else ""]
    if ins:
        parts.append(f"+{ins.group(1)}")
    if dele:
        parts.append(f"-{dele.group(1)}")
    return " ".join(p for p in parts if p) or None


async def git_info(cwd: Path | str) -> GitInfo | None:
    """Return branch/commit/diff-stat for ``cwd``, or ``None`` outside a repo."""
    branch = await _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    if branch is None:
        return None
    commit = await _git(["rev-parse", "--short", "HEAD"], cwd)
    stat = await _git(["diff", "--shortstat", "HEAD"], cwd)
    return GitInfo(branch=branch, commit=commit, diff=_compact_shortstat(stat))


class CachedGitInfo:
    """Small per-directory cache for :func:`git_info` with a TTL."""

    def __init__(
        self,
        ttl_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = ttl_s
        self._clock = clock
        self._cache: dict[str, tuple[GitInfo | None, float]] = {}

    async def get(self, cwd: Path | str) -> GitInfo | None:
        """Return the git info for ``cwd``, re-querying at most once per TTL."""
        key = str(cwd)
        now = self._clock()
        cached = self._cache.get(key)
        if cached is not None and now - cached[1] < self._ttl_s:
            return cached[0]
        info = await git_info(cwd)
        self._cache[key] = (info, now)
        return info
