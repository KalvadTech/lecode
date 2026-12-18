"""Append-only output feed over a Rich ``Console``.

Normal scrollback only: no alternate screen, no ``Live`` regions that
repaint history. Everything printed here is newline-terminated complete
lines — prompt_toolkit's ``patch_stdout`` erase/redraw cycle overwrites any
partial (unterminated) line, so partial text must never reach the console.

Live streaming therefore goes to an in-layout region instead: when the TUI
binds ``stream_sink``/``stream_clear``, content tokens accumulate in
``_stream_parts`` and are mirrored to the sink (a window above the input);
the full text is flushed into the scrollback as one complete print at
stream end. Reasoning tokens accumulate separately and render once at
stream end — as a muted one-liner when ``collapse_thinking`` is on, else as
a full muted panel. All output goes through the injected console so tests
can record with ``Console(record=True, file=StringIO())``.

Logbook style: every discrete line carries a dimmed ``[HH:MM:SS]`` timestamp,
except the user-input echo, which prints verbatim after a blank line. Tool
lines stay scannable: a call is one attributed line, a successful result is a
one-line summary (``✔ name · first line (+N lines)``), and only failures keep a
head of raw output. Live context and cost live in the statusline, not on each
line. A completed streamed answer is rendered as Markdown; live tokens stay raw
in the bound sink, when one is bound.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from lecode.tui.model_table import build_model_table
from lecode.tui.statusline import context_meter, estimate_tokens, format_cost, human_tokens
from lecode.tui.themes import CODE_THEME, Theme

if TYPE_CHECKING:
    from lecode.providers.catalog import ModelInfo
    from lecode.tui.agents import AgentRun

#: Max length of a rendered tool-call line.
TOOL_CALL_MAX_LEN = 120

#: Lines of a failed tool result shown before elision kicks in.
TOOL_RESULT_HEAD_LINES = 10

#: Max characters of a successful tool result's one-line summary.
TOOL_RESULT_SUMMARY_MAX_LEN = 140


class Feed:
    """Renders user/assistant/tool/status output to a Rich console."""

    def __init__(self, console: Console, theme: Theme, collapse_thinking: bool = True) -> None:
        self._console = console
        self._theme = theme
        self._collapse_thinking = collapse_thinking
        self._streaming = False
        self._stream_printed = False
        self._stream_parts: list[str] = []
        self._thinking_parts: list[str] = []
        #: When bound (the TUI), content tokens are mirrored to an in-layout
        #: live region and flushed to the scrollback only once complete.
        self.stream_sink: Callable[[str], None] | None = None
        self.stream_clear: Callable[[], None] | None = None

    # -- logbook stamp ---------------------------------------------------------

    @staticmethod
    def _stamp() -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _line(self, body: str, style: str) -> Text:
        """A logbook line: dimmed timestamp, then ``body`` in ``style``."""
        line = Text(f"[{self._stamp()}] ", style=self._theme.muted)
        line.append(body, style=style)
        return line

    # -- transient activity -----------------------------------------------------
    # No printed activity line: the statusline carries the spinner + activity
    # label. (A scrollback-level spinner used partial-line redraws, which
    # clobbered streamed output under patch_stdout.)

    def user_message(self, text: str) -> None:
        """Echo the user's input as ``> text`` after a blank line, no timestamp."""
        self._console.print()
        self._console.print(Text(f"> {text}", style=f"bold {self._theme.accent}"))

    def assistant_text(self, markdown: str) -> None:
        """Render a completed assistant message as Markdown."""
        self._console.print(Markdown(markdown, code_theme=CODE_THEME))

    def stream_start(self) -> None:
        """Begin a streaming assistant turn."""
        self._streaming = True
        self._stream_printed = False
        self._stream_parts = []
        self._thinking_parts = []

    def stream_token(self, text: str, *, thinking: bool = False) -> None:
        """Handle one content/reasoning token.

        Reasoning accumulates for stream end. Content accumulates too and is
        mirrored live to the in-layout region when a sink is bound; without a
        sink it lands in the scrollback only at stream end.
        """
        if thinking:
            self._thinking_parts.append(text)
            return
        self._stream_parts.append(text)
        if self.stream_sink is not None:
            self.stream_sink(text)
            self._stream_printed = True

    def _flush_stream(self) -> None:
        """Close the open stream: print the accumulated text as one whole print.

        With a sink, the live region is cleared first and the full text lands
        in the scrollback newline-terminated (safe under patch_stdout).
        """
        full = "".join(self._stream_parts)
        self._stream_parts = []
        if self.stream_sink is not None and self.stream_clear is not None and self._stream_printed:
            self.stream_clear()
        self._console.print(Markdown(full, code_theme=CODE_THEME))
        self._stream_printed = False

    def stream_end(self) -> None:
        """Close the streamed line and flush any accumulated thinking."""
        self._streaming = False
        self._flush_stream()
        if not self._thinking_parts:
            return
        full = "".join(self._thinking_parts)
        self._thinking_parts = []
        if self._collapse_thinking:
            self._console.print(
                self._line(f"▸ thinking (~{estimate_tokens(full)} tokens)", self._theme.thinking)
            )
        else:
            self._console.print(
                Panel(
                    Text(full, style=self._theme.thinking),
                    title="thinking",
                    border_style=self._theme.muted,
                )
            )

    def llm_response(
        self,
        model: str,
        turn: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        elapsed_s: float = 0.0,
    ) -> None:
        """Log per-call usage and output tok/s over model-call time when available."""
        if self._streaming:
            # The streamed answer text has no trailing newline yet — close it first.
            self._flush_stream()
        line = (
            f"← {model} (round {turn})"
            f" · ↑{human_tokens(input_tokens)} in · ↓{human_tokens(output_tokens)} out"
            f" · {format_cost(cost_usd)}"
        )
        if elapsed_s > 0 and output_tokens > 0:
            line += f" · {output_tokens / elapsed_s:.1f} tok/s"
        self._console.print(self._line(line, self._theme.muted))

    def tool_call(self, name: str, args_preview: str) -> None:
        """Render ``⚙ name(args_preview)``, cut to ``TOOL_CALL_MAX_LEN`` cells."""
        line = self._line(f"⚙ {name}({args_preview})", self._theme.tool)
        line.truncate(TOOL_CALL_MAX_LEN, overflow="ellipsis")
        self._console.print(line)

    def tool_result(
        self, name: str, content: str, is_error: bool = False, *, summary: str | None = None
    ) -> None:
        """One attributed line: a result summary, or a head of the failure.

        Success is a summary (the tool's own ``summary`` when given, else the
        first non-empty line, clipped, plus a count of the hidden lines), so
        routine file contents never flood the transcript. Failures keep up to
        ten raw lines: the ``✗ name`` label in the error color, the body muted.
        """
        if is_error:
            rows = content.splitlines()
            shown = rows[:TOOL_RESULT_HEAD_LINES]
            if len(rows) > TOOL_RESULT_HEAD_LINES:
                shown.append(f"… ({len(rows) - TOOL_RESULT_HEAD_LINES} more lines)")
            line = self._line(f"✗ {name}", self._theme.error)
            line.append("\n" + ("\n".join(shown) or "(no output)"), style=self._theme.muted)
            self._console.print(line)
            return
        rows = [row for row in content.splitlines() if row.strip()]
        if not rows:
            summary = "(no output)"
        else:
            summary = " ".join((summary or rows[0]).split())
            if len(summary) > TOOL_RESULT_SUMMARY_MAX_LEN:
                summary = summary[: TOOL_RESULT_SUMMARY_MAX_LEN - 1] + "…"
            if len(rows) > 1:
                summary += f" (+{len(rows) - 1} lines)"
        line = self._line("✔ ", self._theme.success)
        line.append(f"{name} · {summary}", style=self._theme.text)
        self._console.print(line)

    def turn_stats(
        self,
        *,
        context_used: int,
        context_window: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        session_cost_usd: float,
        tool_calls: int = 0,
        turns: int = 0,
        elapsed_s: float = 0.0,
    ) -> None:
        """Muted per-answer line: this answer first, then session totals."""
        _, pct = context_meter(context_used, context_window)
        parts = [
            f"answer: ↑{human_tokens(input_tokens)} in · ↓{human_tokens(output_tokens)} out"
            f" · {format_cost(cost_usd)}",
            f"total: {format_cost(session_cost_usd)}",
            f"ctx {human_tokens(context_used)}/{human_tokens(context_window)} ({pct}%)",
        ]
        activity = []
        if tool_calls:
            activity.append(f"{tool_calls} tool call{'s' if tool_calls != 1 else ''}")
        if turns:
            activity.append(f"{turns} round{'s' if turns != 1 else ''}")
        if elapsed_s:
            activity.append(f"{elapsed_s:.1f}s")
        if activity:
            parts.append(" · ".join(activity))
        self._console.print(self._line(" · ".join(parts), self._theme.muted))

    def agent_summary(self, run: AgentRun) -> None:
        """One attributed line for a finished child run (the roster keeps detail)."""
        glyph, slot = {
            "done": ("✔", "success"),
            "ok": ("✔", "success"),
            "error": ("✗", "error"),
            "failed": ("✗", "error"),
            "cancelled": ("—", "muted"),
            "stopped": ("■", "muted"),
            "interrupted": ("!", "warning"),
        }.get(run.status, ("✔", "muted"))
        identity = f"{run.agent} · {run.description}"
        if run.worker:
            identity += f" · worker {run.run_id[:8]}"
        parts = [identity]
        if run.activity:
            count = len(run.activity)
            parts.append(f"{count} tool call{'s' if count != 1 else ''}")
        if run.status == "error" and run.error:
            parts.append(run.error.splitlines()[0][:80])
        if run.worker:
            parts.append(
                format_cost(run.cost_usd) + (" incomplete" if run.usage_incomplete else "")
            )
        self._console.print(self._line(f"{glyph} " + " · ".join(parts), getattr(self._theme, slot)))

    def review(self, model: str, feedback: str) -> None:
        """Pierre-mode feedback: a labelled block after the stats line."""
        self._console.print(self._line(f"◆ pierre ({model})", self._theme.accent))
        self._console.print(Text(feedback, style=self._theme.text))

    def models(self, entries: list[ModelInfo], *, marked_id: str, marker: str) -> None:
        """Render the catalog as a table; cost/context cells are gradient-colored."""
        if not entries:
            self.info("(no models)")
            return
        self._console.print(self._line(f"models ({len(entries)})", self._theme.muted))
        self._console.print(
            build_model_table(entries, marked_id=marked_id, marker=marker, theme=self._theme)
        )

    def error(self, msg: str) -> None:
        """Render an error one-liner."""
        self._console.print(self._line(f"✗ {msg}", self._theme.error))

    def info(self, msg: str) -> None:
        """Render an informational one-liner."""
        self._console.print(self._line(msg, self._theme.muted))

    def permission(self, msg: str) -> None:
        """Render a permission-prompt one-liner."""
        self._console.print(self._line(msg, self._theme.permission))

    def retrying(self, attempt: int, delay_s: float) -> None:
        """Render a retry notice one-liner."""
        self._console.print(
            self._line(f"retrying (attempt {attempt}) in {delay_s:.1f}s…", self._theme.warning)
        )
