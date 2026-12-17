"""The interactive TUI application.

prompt_toolkit owns a bottom-pinned framed chatbox (multiline input) with
the fixed statusline below it (re-rendered on state change and on a 0.3s
spinner refresh while a turn runs). The transcript is the append-only Rich
:class:`~lecode.tui.feed.Feed` — normal scrollback, no alternate screen, no
mouse. One asyncio loop: submissions either start a turn task on the
:class:`~lecode.agent.runner.AgentRunner` or queue (Enter) / steer
(Alt-Enter) while a turn is running. The TUI never calls providers
directly; everything flows through the runner's event taxonomy.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sys
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from prompt_toolkit import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, Filter
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples
from prompt_toolkit.input import Input
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.key_binding import KeyBindings, KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import ConditionalContainer, HSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.output import Output
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import Frame, TextArea
from rich.console import Console

from lecode.agent.builder import refresh_system_prompt
from lecode.agent.runner import (
    AgentRunner,
    CompactionFinished,
    CompactionStarted,
    Done,
    Error,
    LlmCall,
    LlmResponse,
    OnEvent,
    QueuedMessage,
    Reasoning,
    Retrying,
    Review,
    RunResult,
    Token,
    ToolCall,
    ToolResult,
)
from lecode.config.models import PermissionMode, ThinkingLevel
from lecode.context.agents import parse_mentions
from lecode.context.resources import load_text
from lecode.extras import herdr
from lecode.extras.background import BACKGROUND_EXTRA
from lecode.extras.chain import run_chain
from lecode.extras.loop_mode import run_plan_loop
from lecode.extras.mcp_client import MCP_EXTRA, attach_mcp
from lecode.extras.proc import run_proc
from lecode.extras.shell import user_shell
from lecode.extras.status_signals import START, STOP, StatusEmitter
from lecode.extras.subagents import (
    SubagentError,
    SubagentOutcome,
    SubagentProgress,
    run_subagent,
)
from lecode.extras.workers import WORKER_EXTRA
from lecode.extras.worktree import WorktreeError
from lecode.hooks import (
    INTERRUPT,
    NOTIFICATION,
    SESSION_END,
    SESSION_START,
    USER_PROMPT_SUBMIT,
    MergedVerdict,
    build_envelope,
    dispatch_event,
)
from lecode.multimodal import (
    AttachmentStore,
    MessageContent,
    check_modalities,
    describe_content,
    extract_attachment_refs,
    format_size,
    to_content_parts,
)
from lecode.permission import (
    AllowAlways,
    AllowOnce,
    ApprovalDecision,
    Deny,
    PermissionChecker,
    target_of,
)
from lecode.providers.openai_compat import ProviderError
from lecode.providers.types import ContentPart
from lecode.session.model import MessageRecord
from lecode.session.stats import session_stats
from lecode.slash.catalog import BUILTIN_COMMANDS
from lecode.slash.handlers import build_registry
from lecode.slash.registry import (
    AmbiguousCommandError,
    CommandRegistry,
    CompletionRow,
    SlashCommand,
    UnknownCommandError,
)
from lecode.tui.agents import (
    DETAIL_MAX_ROWS,
    AgentRoster,
    detail_lines,
    roster_lines,
)
from lecode.tui.clipboard import copy_to_clipboard
from lecode.tui.feed import Feed
from lecode.tui.input import (
    FileLister,
    KillRing,
    SessionHistory,
    kill_to_end_of_line,
    kill_to_start_of_line,
    kill_word_back,
    open_in_editor,
)
from lecode.tui.notify import Notifier
from lecode.tui.permission import ApprovalPrompt, approval_prompt_text
from lecode.tui.pickers import (
    arg_ranked,
    build_completer,
    command_arg_context,
    command_candidates,
    persona_names,
    prefix_matches,
    trigger_token,
)
from lecode.tui.question import QuestionPrompt, question_heading, question_hint, question_rows
from lecode.tui.statusline import (
    CachedGitInfo,
    StatusLineState,
    StatusState,
    render_statusline,
)
from lecode.tui.themes import PICKER_MENU_BG, PICKER_MENU_SELECTED_BG, THEME

if TYPE_CHECKING:
    from lecode.agent.builder import Runtime
    from lecode.config.models import Config
    from lecode.session.storage import Session, SessionLock, SessionStore

#: Max pending messages in each of the input and steer queues.
QUEUE_LIMIT = 5

#: Spinner/statusline refresh period while the app runs.
SPINNER_INTERVAL_S = 0.3

#: Visible rows in a completion dropdown (slash panel and @/./path menu).
DROPDOWN_MAX_ROWS = 8

#: Timeout for ``!cmd`` shell-outs.
SHELL_TIMEOUT_S = 120.0

#: Exit code returned by :meth:`TuiApp.run` (interactive exits cleanly).
EXIT_OK = 0


class _PromptBlocked(Exception):
    """Stop a generated sequence after its submission hook denies a prompt."""


def _register_key_sequences() -> None:
    """Map modified keys emitted by the enabled terminal modes.

    prompt_toolkit 3.0.53 does not parse Kitty's CSI-u controls. Enabling
    disambiguation changes every Ctrl/Alt key and Escape, not just Shift+Enter.
    The vt100 parser reads ``ANSI_SEQUENCES`` live; registration is idempotent.
    """
    ANSI_SEQUENCES.setdefault("\x1b[13;2u", Keys.ControlJ)
    ANSI_SEQUENCES["\x1b[27;2;13~"] = Keys.ControlJ
    ANSI_SEQUENCES.setdefault("\x1b[27u", Keys.Escape)
    ANSI_SEQUENCES.setdefault("\x1b[9;2u", Keys.BackTab)
    for level in range(4):
        ANSI_SEQUENCES.setdefault(f"\x1b[>4;{level}m", Keys.Ignore)

    controls = {
        ord(char): Keys(f"c-{char.lower()}")
        for char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    }
    controls.update(
        {
            32: Keys.ControlAt,
            50: Keys.ControlAt,
            51: Keys.Escape,
            52: Keys.ControlBackslash,
            53: Keys.ControlSquareClose,
            54: Keys.ControlCircumflex,
            55: Keys.ControlUnderscore,
            56: Keys.ControlH,
            63: Keys.ControlH,
            64: Keys.ControlAt,
            91: Keys.Escape,
            92: Keys.ControlBackslash,
            93: Keys.ControlSquareClose,
            94: Keys.ControlCircumflex,
            95: Keys.ControlUnderscore,
        }
    )
    for code, key in controls.items():
        for modifier in (5, 6):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", key)
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", key)
        for modifier in (7, 8):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", (Keys.Escape, key))
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", (Keys.Escape, key))

    for code in range(32, 127):
        char = chr(code)
        # Printable chars are not Keys members, but the parser passes them through.
        ANSI_SEQUENCES.setdefault(f"\x1b[27;2;{code}~", char)  # ty: ignore[no-matching-overload]
        for modifier in (3, 4):
            key = (Keys.Escape, char.upper() if modifier == 4 else char)
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", key)  # ty: ignore[no-matching-overload]
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", key)  # ty: ignore[no-matching-overload]

    for code, key in (
        (9, Keys.ControlI),
        (13, Keys.ControlM),
        (27, Keys.Escape),
        (127, Keys.ControlH),
    ):
        for modifier in (3, 4):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", (Keys.Escape, key))
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", (Keys.Escape, key))
        for modifier in (5, 6):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", key)
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", key)
    ANSI_SEQUENCES.setdefault("\x1b[27;2;9~", Keys.BackTab)
    ANSI_SEQUENCES.setdefault("\x1b[27;2;127~", Keys.ControlH)


_LOCK_BITS = 0xC0  # Kitty reports Caps Lock (64) and Num Lock (128) as modifiers
_SHIFT_BIT, _ALT_BIT = 0x01, 0x02
_CSI_KEY_RE = re.compile(r"\x1b\[(?:27;(\d+);(\d+)~|(\d+);(\d+)([A-Za-z~u]))")


def _drop_modifiers(sequence: str, mask: int) -> str | None:
    """Rewrite a CSI key sequence without the ``mask`` modifier bits.

    None if it is not a modified CSI key or has none of those bits. Num Lock
    alone turns Left into ``ESC[1;129D``, Ctrl+Backspace into ``ESC[127;133u``.
    A fully plain key comes back as its bare character (``\x7f``, ``a``).
    """
    m = _CSI_KEY_RE.fullmatch(sequence)
    if m is None:
        return None
    xterm = m[1] is not None  # modifyOtherKeys: ESC[27;mod;code~
    num, mod, final = (m[2], m[1], "~") if xterm else (m[3], m[4], m[5])
    bits = int(mod) - 1
    if not bits & mask:
        return None
    mod = str((bits & ~mask) + 1)
    if mod != "1":
        return f"\x1b[27;{mod};{num}~" if xterm else f"\x1b[{num};{mod}{final}"
    if xterm or final == "u":
        return chr(int(num))
    return f"\x1b[{'' if num == '1' and final.isalpha() else num}{final}"


#: Mode sequences that make Shift+Enter distinguishable from plain Enter:
#: ``ESC [ > 1 u`` pushes the Kitty keyboard protocol's disambiguate flag
#: (Kitty, Ghostty, WezTerm, foot, Contour) and ``ESC [ > 4 ; 2 m`` sets
#: xterm's modifyOtherKeys level 2. Terminals without support ignore both;
#: _register_key_sequences maps their modified keys to the existing bindings.
_ENABLE_KEY_MODES = "\x1b[>1u\x1b[>4;2m"
_QUERY_XTERM_MODE = "\x1b[?4m"
# ponytail: if xterm does not answer the query, fall back to its configured default.
# A guaranteed restore would require waiting for a response before enabling the mode.
_DISABLE_KEY_MODES = "\x1b[<u\x1b[>4m"


def _set_key_modes(sequence: str, stream: TextIO | None = None) -> None:
    """Write a terminal mode sequence to the real terminal, when there is one."""
    if sys.platform == "win32" or os.environ.get("TERM") == "dumb":
        return
    stream = stream if stream is not None else sys.stdout
    if not stream.isatty():
        return
    stream.write(sequence)
    stream.flush()


class TuiApp:
    """Interactive chat: prompt_toolkit input + statusline over a Rich feed."""

    def __init__(
        self,
        config: Config,
        runtime: Runtime,
        provider: Any,
        session: Session,
        store: SessionStore,
        console: Console | None = None,
        catalog: Any | None = None,
        session_lock: SessionLock | None = None,
    ) -> None:
        self._config = config
        self._runtime = runtime
        self._store = store
        self._session = session
        #: flock on the session's .lock sidecar — held while attached.
        self._session_lock = session_lock
        self._theme = THEME
        self._console = console or Console(no_color=config.ui.no_color)
        self._feed = Feed(self._console, self._theme, collapse_thinking=config.ui.collapse_thinking)
        #: In-layout live region for streamed answer text (see feed.py: partial
        #: lines printed through patch_stdout get eaten by app redraws, so the
        #: stream renders inside the layout and is flushed whole at stream end).
        self._live_text = ""
        self._live_buffer: Buffer | None = None
        self._feed.stream_sink = self._live_write
        self._feed.stream_clear = self._live_clear

        self._cwd = Path(runtime.ctx.cwd)
        self._agent_name = session.meta.agent or "build"
        #: Checker without an agent overlay; Tab-cycling re-derives from it.
        self._base_checker = runtime.ctx.permission_checker

        # Inline permission prompt: Ask verdicts route through the app, but
        # only while the interactive loop runs (:meth:`run` installs the
        # callback); headless turns keep the default "requires approval".
        self._approval = ApprovalPrompt()
        #: Inline structured-question prompt (the ``ask_user`` tool): the
        #: callback is installed by :meth:`run` alongside the approval one.
        self._question = QuestionPrompt()
        self._notifier = Notifier(config.notifications, session_name=session.name)
        self._last_response = ""
        #: Active worktree isolation (``/worktree``, ``--worktree``).
        self._worktree: Any | None = None  # WorktreeInfo
        self._key_mode_restore = _DISABLE_KEY_MODES
        self._worktree_manager: Any | None = None  # WorktreeManager
        self._original_cwd: Path | None = None
        #: Background plan-loop task (``/loop``); while it runs, prompts refuse.
        self._loop_task: asyncio.Task[None] | None = None
        #: Background MCP attach (started by run; reported into the feed).
        self._mcp_task: asyncio.Task[None] | None = None
        #: Unix-socket status signals (``[signals]``); inert when disabled.
        self._signals = StatusEmitter(config.signals, session=session.name)

        self._input_queue: asyncio.Queue[MessageContent] = asyncio.Queue(maxsize=QUEUE_LIMIT)
        self._steer_queue: asyncio.Queue[MessageContent] = asyncio.Queue(maxsize=QUEUE_LIMIT)
        #: ``/btw`` side notes prepended to the next user submission.
        self._pending_notes: list[str] = []
        self._approved_prompt: ContextVar[tuple[str, str] | None] = ContextVar(
            "approved_prompt", default=None
        )
        self._command_input: ContextVar[list[str] | None] = ContextVar(
            "command_input", default=None
        )
        #: Pending attachments for the next user submission (``/add``, ``@path``).
        self._attachments = AttachmentStore()
        #: Model catalog for ``/model``/``/models``; the live-fetched one when
        #: startup resolved it, else an empty fail-open default.
        self._catalog: Any | None = catalog
        self._commands = build_registry(runtime.skills)
        self._runner = AgentRunner(
            provider,
            runtime.registry,
            runtime.ctx,
            session=session,
            store=store,
            steer_queue=self._steer_queue,
            input_queue=self._input_queue,
            catalog=catalog,
            refresh_prompt=lambda: refresh_system_prompt(self._runtime),
        )
        # Subagent progress (the task tool and direct @agent turns) renders
        # inline through the feed; installed here so tests driving _submit
        # directly get it too.
        self._runtime.ctx.extras["subagent_events"] = self._on_child_event
        #: Live agent-run roster (compact above the composer; /runs opens detail).
        self._roster = AgentRoster()
        #: A focused worker shares this composer; it never opens another TUI.
        self._focused_worker_id: str | None = None
        self._composer_drafts: dict[str, str] = {}
        self._root_stopped = False
        self._worker_wake_task: asyncio.Task[None] | None = None
        self._worker_usage = (0, 0, 0.0)
        self._detail_run_id: str | None = None
        self._roster_window: Any | None = None
        # Background-task completions surface as feed info lines as they land.
        background = self._runtime.ctx.extras.get(BACKGROUND_EXTRA)
        if background is not None:
            background.notify = self._feed.info

        self._status = StatusState(
            session_name=session.name,
            agent=self._agent_name,
            model=config.llm.model,
            cwd=self._cwd,
            context_window=config.agent.context_window,
        )
        #: Startup reasoning level; the statusline only labels deviations.
        self._baseline_thinking = config.llm.thinking
        self._git = CachedGitInfo()
        #: Chars-per-token ratio, calibrated per model from real usage (EMA).
        self._char_per_token = 4.0
        self._history: list[dict[str, Any]] = [{"role": "system", "content": runtime.system_prompt}]
        self._history += store.load_for_model(session)
        # Restore context/cost/token lines from the session's history (resume).
        stats = session_stats(store, session)
        self._status.input_tokens = stats.input_tokens
        self._status.output_tokens = stats.output_tokens
        self._status.cost_usd = stats.cost_usd
        self._status.usage_incomplete = stats.usage_incomplete
        self._status.context_used = stats.context_tokens
        self._worker_manager = runtime.ctx.extras.get(WORKER_EXTRA)
        if self._worker_manager is not None:
            self._worker_manager.notify = self._on_worker_notification
            self._worker_manager.progress = self._on_worker_progress
        self._hydrate_workers()
        # Logbook suffix: the feed reads live context/cost from the statusline.
        self._feed.metrics = lambda: (
            self._status.context_used,
            self._status.context_window,
            self._status.cost_usd,
        )
        # The meter uses the model's real window from the catalog when known.
        with contextlib.suppress(Exception):  # unknown model — keep configured default
            self._status.context_window = self.catalog.get(config.llm.model).context_window

        self._turn_task: asyncio.Task[None] | None = None
        #: Pierre feedback stashed from the event stream; rendered after the
        #: stats line at the end of the turn.
        self._pending_review: Review | None = None
        #: In-flight ``!cmd`` shell-out (a submit task); Ctrl-C cancels it.
        self._shell_task: asyncio.Task[None] | None = None
        self._pending: set[asyncio.Task[None]] = set()  # in-flight submit tasks
        self._quit = False
        self._app: Application[None] | None = None
        self._spinner_task: asyncio.Task[None] | None = None

        # Input editor extras (history lives in the session file itself).
        self._input_history = SessionHistory(store, session)
        self._kill_ring = KillRing()
        # One shared fd-backed file list feeds the path completer and pickers.
        self._file_lister = FileLister(self._cwd)
        # Argument pickers first, then paths, then the @/./ trigger pickers.
        self._completer = build_completer(
            self, self._cwd, self._file_lister, runtime.agents, runtime.skills
        )
        self._input_area: TextArea | None = None
        self._chatbox: Frame | None = None
        #: Slash prefix or typed text whose "no matching…" row Escape
        #: dismissed (Tab or any edit clears it — see _close_completion_menu
        #: / _tab).
        self._no_match_dismissed: str | None = None
        #: Single-slot cache for the argument picker: (typed text, rows).
        #: The panel re-renders often (spinner ticks), providers can hit
        #: the disk — recompute only when the typed text changes.
        self._arg_rows_cache: tuple[str, list[CompletionRow]] | None = None

    # -- public seams for slash-command handlers -------------------------------

    @property
    def feed(self) -> Feed:
        return self._feed

    @property
    def config(self) -> Config:
        return self._config

    @property
    def runtime(self) -> Runtime:
        return self._runtime

    @property
    def store(self) -> SessionStore:
        return self._store

    @property
    def session(self) -> Session:
        return self._session

    @property
    def attachments(self) -> AttachmentStore:
        """Pending attachments for the next submission (``/add``, ``@path``)."""
        return self._attachments

    @property
    def runner(self) -> AgentRunner:
        return self._runner

    @property
    def status(self) -> StatusState:
        """The statusline state (mutate fields, then :meth:`refresh`)."""
        return self._status

    @property
    def commands(self) -> CommandRegistry:
        return self._commands

    def refresh(self) -> None:
        """Re-render the statusline after state changes."""
        self._invalidate()

    def set_thinking(self, level: ThinkingLevel) -> None:
        """Apply the reasoning level; the statusline labels it until back at baseline."""
        self._config.llm.thinking = level
        self._status.reasoning = None if level == self._baseline_thinking else level.title()
        self.refresh()

    @property
    def catalog(self) -> Any:
        """The model catalog (lazy default; ``/models-add`` merges into it)."""
        if self._catalog is None:
            from lecode.providers.catalog import Catalog

            self._catalog = Catalog.default()
        return self._catalog

    def submit_prompt(self, text: str, *, echo: str | None = None) -> None:
        """Render and queue/start a user prompt (skill commands, ``/retry``)."""
        command = self._take_command_input()

        def dispatch(prompt: str) -> None:
            if command is not None:
                self._input_history.append_string(command)
            self._root_stopped = False
            self._feed.user_message(text if echo is None else echo)
            self._enqueue_or_start(prompt)

        async def submit() -> None:
            prompt = await self._guard_prompt(text)
            if prompt is not None:
                dispatch(prompt)

        hooks = self._runtime.hooks
        approved = self._approved_prompt.get()
        if approved is not None and approved[0] == text:
            self._approved_prompt.set(None)
            dispatch(approved[1])
        elif hooks is None or not hooks.handlers.get(USER_PROMPT_SUBMIT):
            prompt = self._with_notes(text)
            self._pending_notes.clear()
            dispatch(prompt)
        else:
            self._spawn(submit())

    def _take_command_input(self) -> str | None:
        """Defer a submitting command's history entry until its prompt is approved."""
        pending = self._command_input.get()
        return pending.pop() if pending else None

    def request_quit(self) -> None:
        """``/quit``/``/exit``: cancel any turn and leave the loop."""
        self._quit = True
        self.cancel_turn()
        if self._app is not None:
            self._app.exit()

    async def copy_last_response(self) -> None:
        """``/copy``: last assistant response to the clipboard."""
        if not self._last_response:
            self._feed.info("nothing to copy")
            return
        if await copy_to_clipboard(self._last_response):
            self._feed.info(f"copied {len(self._last_response)} chars")
        else:
            self._feed.error("clipboard unavailable")

    def switch_session(self, session: Session) -> bool:
        """Point the app (runner, checker, history, statusline) at ``session``.

        Acquires the new session's attach lock first; if another live lecode
        process holds it, reports the contention and keeps the current
        session. Returns whether the switch happened.
        """
        from lecode.session.storage import SessionInUseError

        if self.workers_active():
            self._feed.error("stop or finish all workers before switching sessions")
            return False
        try:
            new_lock = self._store.acquire_lock(session)
        except SessionInUseError as e:
            self._feed.error(str(e))
            return False
        old_lock = self._session_lock
        self._session_lock = new_lock
        if old_lock is not None:
            old_lock.release()
        old_session = self._session
        self._session = session
        self._runner.session = session
        self._runtime.ctx.session = session
        self._signals.session = session.name
        if self._runtime.hooks is not None:
            self._runtime.hooks.session = session
        self._agent_name = session.meta.agent or "build"
        self._runtime.agent_name = self._agent_name
        checker = self._base_checker
        agent = self._runtime.agents.get(self._agent_name)
        if agent is not None and agent.overlay is not None:
            checker = checker.for_agent(agent.overlay)
        self._runtime.ctx.permission_checker = checker
        self._last_response = ""
        self._reload_history()  # also refreshes the statusline usage lines
        self._status.timed_output_tokens = 0
        self._status.model_elapsed_s = 0.0
        self._input_history.rebind(session)
        self._status.session_name = session.name
        self._status.agent = self._agent_name
        if self._worker_manager is not None:
            self._worker_manager.attach(session)
            self._roster = AgentRoster()
            self._detail_run_id = None
            self._focused_worker_id = None
            self._composer_drafts.clear()
            self._worker_usage = (0, 0, 0.0)
            self._hydrate_workers()
        self._invalidate()
        hooks = self._runtime.hooks
        if hooks is not None and (
            hooks.handlers.get(SESSION_END) or hooks.handlers.get(SESSION_START)
        ):
            self._spawn(self._switch_hooks(old_session, session))
        herdr.report("idle", session_id=session.id)
        return True

    def _reload_history(self) -> None:
        """Rebuild the in-memory history from the session file.

        The system prompt is recomputed first, so memory writes and context
        edits made since the last build are visible from the next turn on.
        """
        refresh_system_prompt(self._runtime)
        self._history = [{"role": "system", "content": self._runtime.system_prompt}]
        self._history += self._store.load_for_model(self._session)
        # Restore the statusline's context/cost/token lines from history.
        stats = session_stats(self._store, self._session)
        self._status.input_tokens = stats.input_tokens
        self._status.output_tokens = stats.output_tokens
        self._status.cost_usd = stats.cost_usd
        self._status.context_used = stats.context_tokens

    def reload_history(self) -> None:
        """Public wrapper used by undo/redo/rewind/clear/compact handlers."""
        self._reload_history()
        self._sync_usage()

    def turn_busy(self) -> bool:
        """Whether a turn or plan loop is in flight (switching commands refuse)."""
        return self._turn_running() or self.loop_running() or self.workers_active()

    def workers_active(self) -> bool:
        return self._worker_manager is not None and any(
            worker.is_active for worker in self._worker_manager.list()
        )

    def resolve_worker(self, ref: str) -> Any | None:
        """Resolve a worker by stable roster number, exact id, or unique prefix."""
        if self._worker_manager is None:
            return None
        run = self._roster.resolve(ref)
        if run is not None and run.worker:
            return self._worker_manager.get(run.run_id)
        matches = [worker for worker in self._worker_manager.list() if worker.id.startswith(ref)]
        return matches[0] if len(matches) == 1 else None

    def focus_worker(self, worker_id: str | None) -> bool:
        """Switch the shared composer to a worker, retaining both drafts."""
        if worker_id is not None:
            worker = self.resolve_worker(worker_id)
            if worker is None:
                return False
            worker_id = worker.id
        current = self._focused_worker_id or "main"
        if self._input_area is not None:
            self._composer_drafts[current] = self._input_area.text
        self._focused_worker_id = worker_id
        self._detail_run_id = worker_id
        if self._roster_window is not None:
            self._roster_window.vertical_scroll = 0
        if self._input_area is not None:
            draft = self._composer_drafts.get(worker_id or "main", "")
            self._input_area.buffer.set_document(Document(draft, len(draft)), bypass_readonly=True)
        self._sync_queue_status()
        return True

    def _hydrate_workers(self) -> None:
        """Load persisted workers once per attached root session."""
        if self._worker_manager is not None:
            for worker in self._worker_manager.load():
                self._roster.sync_worker(worker, context_window=self._worker_context_window(worker))
            self._worker_usage = self._worker_totals()
        self._sync_usage()

    def _worker_context_window(self, worker: Any) -> int:
        try:
            return self.catalog.get(worker.session.meta.model).context_window
        except KeyError:
            return self._config.agent.context_window

    def _worker_totals(self) -> tuple[int, int, float]:
        if self._worker_manager is None:
            return (0, 0, 0.0)
        totals = [worker.usage_totals for worker in self._worker_manager.list()]
        return (
            sum(total.input_tokens for total in totals),
            sum(total.output_tokens for total in totals),
            sum(total.cost_usd for total in totals),
        )

    def current_session_usage(self) -> tuple[int, int, float, bool]:
        """Session totals with live worker usage substituted for persisted deltas."""
        stats = session_stats(self._store, self._session)
        worker_ids = (
            {worker.id for worker in self._worker_manager.list()}
            if self._worker_manager is not None
            else set()
        )
        persisted = [
            event.get("usage", event)
            for event in self._store.load_events(self._session, "worker_usage")
            if event.get("worker_id") in worker_ids
        ]
        live = self._worker_totals()
        recorded = (
            sum(int(item.get("input_tokens") or 0) for item in persisted),
            sum(int(item.get("output_tokens") or 0) for item in persisted),
            sum(float(item.get("cost_usd") or 0.0) for item in persisted),
        )
        incomplete = (
            stats.usage_incomplete
            or any(worker.usage_incomplete for worker in self._worker_manager.list())
            if self._worker_manager is not None
            else stats.usage_incomplete
        )
        incomplete |= any(
            isinstance(record, MessageRecord)
            and record.role == "assistant"
            and (record.usage is None or record.usage.get("incomplete", False))
            for record in self._store.read_records(self._session)
        )
        return (
            stats.input_tokens + live[0] - recorded[0],
            stats.output_tokens + live[1] - recorded[1],
            stats.cost_usd + live[2] - recorded[2],
            incomplete,
        )

    def _sync_usage(self) -> None:
        (
            self._status.input_tokens,
            self._status.output_tokens,
            self._status.cost_usd,
            self._status.usage_incomplete,
        ) = self.current_session_usage()

    def _on_worker_progress(self, worker: Any) -> None:
        """WorkerManager callback: update exactly that roster entry and live totals."""
        before = self._worker_usage
        self._roster.sync_worker(worker, context_window=self._worker_context_window(worker))
        after = self._worker_totals()
        self._status.input_tokens += after[0] - before[0]
        self._status.output_tokens += after[1] - before[1]
        self._status.cost_usd += after[2] - before[2]
        self._status.usage_incomplete |= worker.usage_incomplete
        self._worker_usage = after
        self._invalidate()

    async def _on_worker_notification(self, note: dict[str, Any]) -> None:
        """Render completed-worker attribution and wake only delegated root work."""
        worker = self.resolve_worker(note["worker_id"])
        if worker is None:
            return
        run = self._roster.sync_worker(worker, context_window=self._worker_context_window(worker))
        if note.get("kind") == "human_message":
            self._feed.info(f"[human → @{worker.agent} {worker.id[:8]}] {note['content']}")
        else:
            self._feed.agent_summary(run)
        if (
            (note["origin"] == "delegated" or note["deliver"])
            and note["parent_id"] is None
            and not self._root_stopped
            and not self._turn_running()
            and (self._worker_wake_task is None or self._worker_wake_task.done())
        ):
            self._worker_wake_task = asyncio.create_task(self._wake_for_workers())
        self._invalidate()

    async def _wake_for_workers(self) -> None:
        """Coalesce same-loop worker completions into one parent wake-up."""
        await asyncio.sleep(0)
        if not self._root_stopped and not self._turn_running() and not self._quit:
            self._enqueue_or_start("Worker updates are available.")

    def loop_running(self) -> bool:
        return self._loop_task is not None and not self._loop_task.done()

    def set_permission_mode(self, mode: PermissionMode) -> None:
        """``/permissions``: switch the fallback mode on both checkers."""
        self._config.permissions.mode = mode
        self._base_checker.set_mode(mode)
        self._runtime.ctx.permission_checker.set_mode(mode)

    def add_note(self, note: str) -> None:
        """``/btw``: stash a side note prepended to the next submission."""
        self._pending_notes.append(note)

    def set_cwd(self, path: Path) -> None:
        """Repoint ctx, permission checker, completers and statusline at ``path``.

        Used by worktree enter/exit; session perms and the permission mode
        carry over (a fresh checker, doom tracking resets).
        """
        path = Path(path)
        self._cwd = path
        ctx = self._runtime.ctx
        ctx.cwd = path
        ctx.scope = (
            self._worktree.branch
            if self._worktree is not None and path.resolve() == self._worktree.path.resolve()
            else str(path.resolve())
        )
        base = PermissionChecker(
            self._config,
            session_perms=ctx.session_perms,
            mode=self._base_checker.mode,
            cwd=path,
        )
        self._base_checker = base
        agent = self._runtime.agents.get(self._agent_name)
        ctx.permission_checker = (
            base.for_agent(agent.overlay)
            if agent is not None and agent.overlay is not None
            else base
        )
        if self._runtime.hooks is not None:
            self._runtime.hooks.cwd = path
        self._file_lister = FileLister(path)
        self._completer = build_completer(
            self, path, self._file_lister, self._runtime.agents, self._runtime.skills
        )
        if self._input_area is not None:
            self._input_area.completer = self._completer
        self._status.cwd = path
        self._invalidate()

    def attach_worktree(self, manager: Any, info: Any, original_cwd: Path) -> None:
        """Record an already-entered worktree (the CLI ``--worktree`` path)."""
        self._worktree_manager = manager
        self._worktree = info
        self._original_cwd = Path(original_cwd)

    def _enter_worktree(self, manager: Any, info: Any) -> None:
        """``/worktree``: switch the session cwd into a fresh worktree."""
        self.attach_worktree(manager, info, self._cwd)
        self.set_cwd(info.path)
        self._feed.info(f"worktree: {info.path} (branch {info.branch})")

    def _exit_worktree(self) -> None:
        """``/wt-exit``: return to the pre-worktree cwd and clear the state."""
        if self._original_cwd is not None:
            self.set_cwd(self._original_cwd)
        self._worktree = None
        self._worktree_manager = None
        self._original_cwd = None

    def queued_prompts(self) -> tuple[list[MessageContent], list[MessageContent]]:
        """(steered, queued) pending prompt snapshots for ``/queue``."""
        return (
            list(self._steer_queue._queue),  # ty: ignore[missing-attribute]
            list(self._input_queue._queue),  # ty: ignore[missing-attribute]
        )

    # -- application construction -------------------------------------------

    def _toolbar(self) -> ANSI:
        """The statusline as prompt_toolkit formatted text (ANSI via Rich)."""
        state = self._status
        if self._focused_worker_id is not None:
            worker = self.resolve_worker(self._focused_worker_id)
            if worker is not None:
                state = replace(
                    state,
                    agent=worker.agent,
                    model=worker.session.meta.model or state.model,
                    context_used=worker.usage_totals.context_tokens,
                    context_window=self._worker_context_window(worker),
                )
        text = render_statusline(state, self._theme, width=self._console.width)
        with self._console.capture() as capture:
            self._console.print(text, end="")
        return ANSI(capture.get())

    def _live_write(self, text: str) -> None:
        """Feed stream sink: append one token to the in-layout live region."""
        self._live_text += text
        if self._live_buffer is not None:
            self._live_buffer.set_document(
                Document(self._live_text, cursor_position=len(self._live_text)),
                bypass_readonly=True,
            )
        self._invalidate()

    def _live_clear(self) -> None:
        """Feed stream clear: hide the live region (text flushed to scrollback)."""
        self._live_text = ""
        if self._live_buffer is not None:
            self._live_buffer.set_document(Document("", 0), bypass_readonly=True)
        self._invalidate()

    def _spawn(self, coro: Any) -> None:
        """Track a fire-and-forget submit task, surfacing any exception."""
        task: asyncio.Task[None] = asyncio.ensure_future(coro)
        self._pending.add(task)

        def _done(done: asyncio.Task[None]) -> None:
            self._pending.discard(done)
            if not done.cancelled() and (exc := done.exception()) is not None:
                self._feed.error(f"internal error: {exc}")

        task.add_done_callback(_done)

    def _build_keybindings(self) -> KeyBindings:
        # Registration order matters: for the same keys, later bindings win.
        kb = KeyBindings()
        approval_pending = Condition(lambda: self._approval.is_pending)
        question_pending = Condition(lambda: self._question.is_pending)
        self._bind_approval_keys(kb, approval_pending)
        self._bind_question_keys(kb, question_pending)
        self._bind_navigation_keys(kb, ~approval_pending & ~question_pending)
        self._bind_submit_keys(kb)
        self._bind_editing_keys(kb)
        return kb

    def _bind_approval_keys(self, kb: KeyBindings, approval_pending: Condition) -> None:
        """y/a/n/Esc answer a pending tool approval."""

        @kb.add("y", filter=approval_pending)
        def _approve_once(event: Any) -> None:
            self._resolve_approval(AllowOnce())

        @kb.add("a", filter=approval_pending)
        def _approve_always(event: Any) -> None:
            pending = self._approval.pending
            if pending is not None and not pending.allow_always:
                return
            pattern = pending.target if pending is not None else "*"
            self._resolve_approval(AllowAlways(pattern=pattern))

        @kb.add("n", filter=approval_pending)
        def _deny(event: Any) -> None:
            self._resolve_approval(Deny())

        @kb.add("escape", filter=approval_pending)
        def _deny_escape(event: Any) -> None:
            self._resolve_approval(Deny())

    def _bind_question_keys(self, kb: KeyBindings, question_pending: Condition) -> None:
        """Arrows/space/Tab/Esc drive a pending ``ask_user`` question picker."""

        def question_nav() -> bool:
            # Arrows/space/tab drive the picker while the input is empty and
            # the user is browsing options; once they start typing a custom
            # answer (or pick the custom row) they should edit it normally.
            pending = self._question.pending
            return (
                self._input_area is not None
                and not self._input_area.buffer.text.strip()
                and pending is not None
                and not pending.custom
            )

        question_picker = question_pending & Condition(question_nav)

        @kb.add("up", filter=question_picker)
        def _question_up(event: Any) -> None:
            self._on_question_key(self._question.move(-1))

        @kb.add("down", filter=question_picker)
        def _question_down(event: Any) -> None:
            self._on_question_key(self._question.move(1))

        @kb.add(" ", filter=question_picker)
        def _question_space(event: Any) -> None:
            self._on_question_key(self._question.activate())

        @kb.add("tab", filter=question_picker)
        def _question_tab(event: Any) -> None:
            self._on_question_key(self._question.enter())

        @kb.add("escape", filter=question_pending)
        def _question_escape(event: Any) -> None:
            # Esc while typing a custom answer goes back to the options; from
            # the options it dismisses the remaining questions. Either way the
            # half-typed text is dropped.
            if self._question.back() == "ignored":
                self._question.dismiss()
            event.current_buffer.reset()
            self._invalidate()

    def _bind_navigation_keys(self, kb: KeyBindings, no_prompt: Filter) -> None:
        """Detail panel scrolling and Esc to close panels and completion menus."""
        detail_open = Condition(lambda: self._detail_run_id is not None)

        @kb.add("pageup", filter=detail_open)
        def _detail_scroll_up(event: Any) -> None:
            if self._roster_window is not None:
                self._roster_window.vertical_scroll = max(
                    0, self._roster_window.vertical_scroll - 5
                )
                self._invalidate()

        @kb.add("pagedown", filter=detail_open)
        def _detail_scroll_down(event: Any) -> None:
            if self._roster_window is not None:
                self._roster_window.vertical_scroll += 5
                self._invalidate()

        @kb.add("escape", filter=no_prompt)
        def _close_completion_menu(event: Any) -> None:
            # Approval and question prompts own Escape while pending; an open
            # detail panel closes before anything else. Then dismiss the
            # dropdown, restoring typed text a navigation overwrote. The
            # no-match rows (slash and argument pickers) have no completion
            # state, so their dismissal is remembered per typed text (any edit
            # or Tab brings it back). Longer M-* sequences still win over this
            # bare-key handler.
            if self._focused_worker_id is not None:
                worker = self.resolve_worker(self._focused_worker_id)
                self.focus_worker(worker.parent_id if worker is not None else None)
                return
            if self._detail_run_id is not None:
                self.close_agent_run()
                return
            buffer = event.current_buffer
            if buffer.complete_state is not None:
                buffer.cancel_completion()
                return
            prefix = self._slash_prefix()
            if prefix:
                self._no_match_dismissed = prefix
                return
            text = buffer.document.text_before_cursor
            if text.startswith("/") and command_arg_context(buffer.document, self._commands):
                self._no_match_dismissed = text  # dismiss the argument inert row

    def _bind_submit_keys(self, kb: KeyBindings) -> None:
        """Enter, Alt-Enter, newline, Ctrl-C/D, and Tab."""

        @kb.add("enter")
        def _enter(event: Any) -> None:
            if self._approval.is_pending:
                return  # y/a/n/ESC only while an approval is pending
            if self._question.is_pending:
                # A filtered binding would lose to this unfiltered one
                # (later registration wins), so enter is handled here. A typed
                # custom answer wins over the highlighted option.
                buffer = event.current_buffer
                text = buffer.text
                if text.strip():
                    buffer.reset()
                    self._on_question_key(self._question.custom(text))
                else:
                    self._on_question_key(self._question.enter())
                return
            buffer = event.current_buffer
            if buffer.complete_state is not None:
                self._accept_completion(buffer)
                return
            text = buffer.text
            buffer.reset()
            self._spawn(self._submit(text))

        @kb.add("escape", "enter")
        def _alt_enter(event: Any) -> None:
            if self._approval.is_pending or self._question.is_pending:
                return
            text = event.current_buffer.text
            event.current_buffer.reset()
            self._spawn(self._submit(text, steer=True))

        @kb.add("c-j")
        def _newline(event: Any) -> None:
            # Ctrl-J — and Shift-Enter on terminals that report it (the
            # kitty/modifyOtherKeys sequences are mapped to c-j in
            # _register_key_sequences): insert a newline, never submit.
            event.current_buffer.insert_text("\n")

        @kb.add("c-c")
        def _ctrl_c(event: Any) -> None:
            if self._approval.is_pending:
                self._resolve_approval(Deny())
                return
            if self._question.is_pending:
                self._question.dismiss()
                return
            if self._focused_worker_id is not None and self.turn_busy():
                worker = self.resolve_worker(self._focused_worker_id)
                if worker is not None and worker.is_active:
                    self._spawn(self._stop_viewed_worker(worker.id))
                return
            if self.cancel_turn():
                self._spawn(self._fire_hook(INTERRUPT))
                return
            if self.cancel_action():
                return
            if event.current_buffer.text:
                event.current_buffer.reset()
                return
            self._quit = True
            event.app.exit()

        @kb.add("c-d")
        def _ctrl_d(event: Any) -> None:
            if event.current_buffer.text:
                event.current_buffer.delete()
            else:
                self._quit = True
                event.app.exit()

        @kb.add("tab")
        def _tab(event: Any) -> None:
            buffer = event.current_buffer
            if buffer.complete_state is not None:
                self._accept_completion(buffer)
            elif buffer.text:
                self._no_match_dismissed = None  # Tab reopens a dismissed row
                buffer.start_completion()
            else:
                self.cycle_agent()

    def _bind_editing_keys(self, kb: KeyBindings) -> None:
        """Emacs-style kill/yank and Ctrl-G to edit in ``$EDITOR``."""

        @kb.add("c-k")
        def _ctrl_k(event: Any) -> None:
            buf = event.current_buffer
            killed = kill_to_end_of_line(buf.text, buf.cursor_position)
            self._kill_ring.kill(killed)
            pos = buf.cursor_position
            buf.text = buf.text[:pos] + buf.text[pos + len(killed) :]
            buf.cursor_position = pos

        @kb.add("c-u")
        def _ctrl_u(event: Any) -> None:
            buf = event.current_buffer
            killed = kill_to_start_of_line(buf.text, buf.cursor_position)
            pos = buf.cursor_position
            buf.text = buf.text[: pos - len(killed)] + buf.text[pos:]
            buf.cursor_position = pos - len(killed)

        @kb.add("c-w")
        def _ctrl_w(event: Any) -> None:
            buf = event.current_buffer
            killed = kill_word_back(buf.text, buf.cursor_position)
            pos = buf.cursor_position
            buf.text = buf.text[: pos - len(killed)] + buf.text[pos:]
            buf.cursor_position = pos - len(killed)

        @kb.add("c-y")
        def _ctrl_y(event: Any) -> None:
            yanked = self._kill_ring.yank()
            if yanked:
                event.current_buffer.insert_text(yanked)

        @kb.add("c-g")
        def _ctrl_g(event: Any) -> None:
            buf = event.current_buffer

            async def _edit() -> None:
                if not os.environ.get("EDITOR"):
                    self._feed.info("$EDITOR is not set")
                    return
                try:
                    _set_key_modes(self._key_mode_restore, self._key_mode_stdout)
                    edited = await open_in_editor(buf.text)
                finally:
                    _set_key_modes(_ENABLE_KEY_MODES, self._key_mode_stdout)
                if edited is None:
                    return
                buf.text = edited
                buf.cursor_position = len(edited)

            self._spawn(_edit())

    def _accept_completion(self, buffer: Buffer) -> None:
        """Fill in the highlighted completion (first when none) and close the menu.

        Commands insert ``/name `` — a following Enter submits it. Selecting
        never submits, so browsing the dropdown can't run a command. Inside
        a command's argument picker, accepting reopens completion for the
        next token; providers gate on the args typed so far, so a final
        value (``/model <id> ``) lands on an empty picker and the menu stays
        closed while a nested one (``/pierre model ``) gets its next stage.
        """
        state = buffer.complete_state
        if state is None:
            return
        if state.complete_index is None:
            buffer.go_to_completion(0)
        buffer.complete_state = None
        if command_arg_context(buffer.document, self._commands) is not None:
            buffer.start_completion(select_first=False)

    def _slash_prefix(self) -> str | None:
        """The typed ``/`` prefix while the slash picker owns the input, else ``None``.

        Navigation rewrites the buffer with the candidate text, so an open
        menu reads the prefix from the document the completion started from.
        """
        if self._input_area is None:
            return None
        state = self._input_area.buffer.complete_state
        document = (
            state.original_document if state is not None else self._input_area.buffer.document
        )
        trigger = trigger_token(document)
        if trigger is None or trigger[0] != "/":
            return None
        return trigger[1]

    def _slash_menu_empty(self) -> bool:
        """Show the inert no-match row: a slash prefix is set, nothing matches it."""
        prefix = self._slash_prefix()
        if not prefix or prefix == self._no_match_dismissed:
            return False
        return not prefix_matches(prefix, command_candidates(self._runtime.skills))

    def arg_completion_rows(
        self, document: Document
    ) -> tuple[SlashCommand, list[str], str, list[CompletionRow]] | None:
        """``(command, args, partial, rows)`` for the argument picker the
        document is in, else ``None``.

        Rows come from the command's provider on demand — live state, no
        snapshots (the catalog loads in the background). The panel renders
        often (spinner ticks, feed appends), so the last result is cached
        keyed by the typed text; every edit is a fresh key.
        """
        context = command_arg_context(document, self._commands)
        if context is None:
            return None
        command, args, partial = context
        key = document.text_before_cursor
        if self._arg_rows_cache is not None and self._arg_rows_cache[0] == key:
            return command, args, partial, self._arg_rows_cache[1]
        assert command.arg_completions is not None
        rows = command.arg_completions(self, args) or []
        self._arg_rows_cache = (key, rows)
        return command, args, partial, rows

    def _arg_no_match(self) -> tuple[SlashCommand, str] | None:
        """``(command, inert-row text)`` while an argument picker is active
        with nothing to render: a fresh top-level picker whose source is
        empty (the command's ``arg_empty_hint``), or a filter that matches
        none of the rows. ``None`` = no inert row (rows render, the position
        is consumed, or Escape dismissed this exact text).
        """
        if self._input_area is None:
            return None
        buffer = self._input_area.buffer
        if buffer.complete_state is not None:
            return None  # rows render from the completion state
        if buffer.document.text_before_cursor == self._no_match_dismissed:
            return None
        result = self.arg_completion_rows(buffer.document)
        if result is None:
            return None
        command, args, partial, rows = result
        if not rows:
            if args:
                return None  # consumed position: nothing to offer by design
            return (command, command.arg_empty_hint) if command.arg_empty_hint else None
        if arg_ranked(partial, rows):
            return None  # matches exist — the completer renders them
        return command, "no matching options"

    def _build_app(self, input: Input | None = None, output: Output | None = None) -> Application:
        _register_key_sequences()
        draft = self._input_history.load_draft()
        self._input_area = TextArea(
            prompt="> ",
            text=draft,
            multiline=True,
            focusable=True,
            history=self._input_history,
            completer=self._completer,
            dont_extend_height=True,
        )
        toolbar = Window(
            content=FormattedTextControl(self._toolbar),
            height=3,
            dont_extend_height=True,
        )
        # Live region above the chatbox: the in-progress streamed answer.
        # Visible only while text is streaming; the window follows the buffer
        # cursor, so it always shows the tail. Height grows with content up
        # to a cap, keeping the app small when idle.
        self._live_buffer = Buffer(read_only=True)
        live_window = Window(
            BufferControl(self._live_buffer, focusable=False),
            wrap_lines=True,
            dont_extend_height=True,
            height=Dimension(min=1, max=10),
        )
        live_area = ConditionalContainer(live_window, Condition(lambda: bool(self._live_text)))
        # Agent roster / detail panel: compact rows above the composer while
        # runs are live (or one run is open for inspection).
        self._roster_window = Window(
            FormattedTextControl(self._roster_text),
            wrap_lines=False,
            dont_extend_height=True,
            height=Dimension(min=1, max=DETAIL_MAX_ROWS),
        )
        roster_area = ConditionalContainer(self._roster_window, Condition(self._roster_visible))
        # The chatbox: a framed input area directly above the statusline.
        # Enter submits the text into the transcript above (see _enter).
        self._chatbox = Frame(self._input_area, title="message")
        picker_panel = self._build_picker_panel(self._input_area.buffer)
        app = Application(
            layout=Layout(HSplit([live_area, roster_area, self._chatbox, picker_panel, toolbar])),
            style=Style.from_dict(
                {
                    "picker-menu": f"bg:{PICKER_MENU_BG} {self._theme.muted}",
                    "picker-menu frame.border": self._theme.muted,
                    "picker-menu.command": self._theme.text,
                    "picker-menu.selected": f"{self._theme.accent} bold",
                    "picker-menu cursor-line": f"bg:{PICKER_MENU_SELECTED_BG}",
                }
            ),
            key_bindings=self._build_keybindings(),
            full_screen=False,
            mouse_support=False,
            paste_mode=True,  # bracketed paste: multiline pastes never submit
            input=input,
            output=output,
        )
        if isinstance(app.input, Vt100Input):
            self._patch_vt100_parser(app.input)
        return app

    def _build_picker_panel(self, buffer: Buffer) -> ConditionalContainer:
        """The themed dropdown for completions and ``ask_user`` questions."""

        @Condition
        def picker_menu_visible() -> bool:
            # The themed panel owns every completion in this app (@/./commands,
            # a command's argument picker, the path completer) and, mid-turn,
            # the ask_user question picker. Completion rows stream in
            # asynchronously (the @/path pickers await the fd listing first),
            # so wait for the first row; the no-match rows (slash and argument
            # pickers) render without completion state.
            if self._question.is_pending:
                return True
            state = buffer.complete_state
            return (
                (state is not None and bool(state.completions))
                or self._slash_menu_empty()
                or self._arg_no_match() is not None
            )

        def menu_heading() -> str:
            if self._question.is_pending:
                question = self._question.current()
                if question is not None:
                    return question_heading(question)
            state = buffer.complete_state
            count = len(state.completions) if state else 0
            label = "commands"  # default: the inert no-match row (slash picker)
            if state is not None:
                arg = self.arg_completion_rows(state.original_document)
                trigger = trigger_token(state.original_document)
                label = (
                    f"/{arg[0].name}"
                    if arg is not None
                    else {"@": "context", "/": "commands", ".": "personas"}.get(
                        trigger[0] if trigger else None, "files"
                    )
                )
            elif (no_match := self._arg_no_match()) is not None:
                label = f"/{no_match[0].name}"
            return f" {label}  {count} {'match' if count == 1 else 'matches'}"

        def menu_rows() -> StyleAndTextTuples:
            if self._question.is_pending:
                pending = self._question.pending
                question = self._question.current()
                if pending is not None and question is not None:
                    return question_rows(question, pending.highlight, pending.selection)
            state = buffer.complete_state
            if state is None:
                if (no_match := self._arg_no_match()) is not None:
                    return [("", f" {no_match[1]}")]
                return [("", " No matching commands")]
            if not state.completions:
                return []  # rows still streaming in; nothing to render yet
            width = max(get_cwidth(c.display_text) for c in state.completions)
            rows = []
            for index, completion in enumerate(state.completions):
                selected = index == state.complete_index
                style = "class:picker-menu.selected" if selected else "class:picker-menu.command"
                if index:
                    rows.append(("", "\n"))
                rows.extend(
                    [
                        (style, "> " if selected else "  "),
                        (style, completion.display_text),
                        ("", " " * (width - get_cwidth(completion.display_text) + 2)),
                        ("", completion.display_meta_text),
                    ]
                )
            return rows

        def menu_cursor() -> Point:
            pending = self._question.pending
            if pending is not None:
                return Point(0, pending.highlight)
            state = buffer.complete_state
            return Point(0, (state.complete_index or 0) if state else 0)

        def menu_cursorline() -> bool:
            if self._question.is_pending:
                return True
            state = buffer.complete_state
            return state is not None and state.complete_index is not None

        def menu_footer() -> str:
            if self._question.is_pending:
                pending = self._question.pending
                question = self._question.current()
                if pending is not None and question is not None:
                    return question_hint(question, pending.custom)
            return " ↑↓ navigate  Enter/Tab select  Esc close"

        return ConditionalContainer(
            Frame(
                HSplit(
                    [
                        Window(FormattedTextControl(menu_heading), height=1),
                        Window(
                            FormattedTextControl(
                                menu_rows,
                                get_cursor_position=menu_cursor,
                            ),
                            height=Dimension(min=1, max=DROPDOWN_MAX_ROWS),
                            dont_extend_height=True,
                            cursorline=Condition(menu_cursorline),
                        ),
                        Window(
                            FormattedTextControl(menu_footer),
                            height=1,
                        ),
                    ]
                ),
                style="class:picker-menu",
            ),
            picker_menu_visible,
        )

    def _patch_vt100_parser(self, vt100_input: Vt100Input) -> None:
        """Decode xterm modifyOtherKeys/CSI-u chords the stock parser misses."""
        parser = vt100_input.vt100_parser
        get_match = parser._get_match
        feed_key = parser.feed_key_callback
        xterm_alt = False

        def match_xterm_unicode(sequence: str):
            match = get_match(sequence)
            if match is not None:
                return match
            modified = re.fullmatch(r"\x1b\[27;([234]);([0-9]{1,7})~", sequence)
            if modified:
                code = int(modified[2])
                if 127 < code <= 0x10FFFF and chr(code).isprintable():
                    char = chr(code)
                    return char if modified[1] == "2" else (Keys.Escape, char)
            # Num/Caps Lock never matters; Shift only changes keys we do not
            # bind (Shift+Backspace acts as Backspace). Alt+F-key is Esc then F-key.
            for mask in (_LOCK_BITS, _SHIFT_BIT, _ALT_BIT):
                stripped = _drop_modifiers(sequence, mask)
                if stripped is None:
                    continue
                if len(stripped) == 1:
                    base = get_match(stripped) or stripped
                else:
                    base = match_xterm_unicode(stripped)
                if base is None:
                    return None
                if mask != _ALT_BIT:
                    return base
                ok = isinstance(base, str) or (isinstance(base, Keys) and base != Keys.Ignore)
                return (Keys.Escape, base) if ok else Keys.Ignore
            # Any other chord (Ctrl+1, Super+x...) is unbound: swallow it, not as text.
            return Keys.Ignore if _CSI_KEY_RE.fullmatch(sequence) else None

        def normalize_xterm_shift(key: KeyPress) -> None:
            nonlocal xterm_alt
            if key.key == Keys.Ignore and key.data.startswith("\x1b[>4;"):
                self._key_mode_restore = "\x1b[<u" + key.data
                return
            if xterm_alt:
                xterm_alt = False
                if len(key.key) == 1 and not key.data:
                    key = KeyPress(key.key, key.key)
            elif key.key == Keys.Escape and key.data.startswith(("\x1b[27;3;", "\x1b[27;4;")):
                xterm_alt = True
            if key.data.startswith("\x1b[") and len(key.key) == 1:
                key = KeyPress(key.key, key.key)
            feed_key(key)

        parser._get_match = match_xterm_unicode  # ty: ignore[invalid-assignment]
        parser.feed_key_callback = normalize_xterm_shift

    # -- the driver -----------------------------------------------------------

    async def run(self, *, input: Input | None = None, output: Output | None = None) -> int:
        """Run the interactive loop until quit; returns the exit code."""
        self._key_mode_stdout = sys.stdout
        self._key_mode_restore = _DISABLE_KEY_MODES
        self._hydrate_workers()
        self._status.git = await self._git.get(self._cwd)
        self._app = self._build_app(input=input, output=output)
        self._runtime.ctx.approval_callback = self._request_approval
        self._runtime.ctx.question_callback = self._request_question
        if self._worker_manager is not None:
            self._worker_manager.confirm = self._confirm_worker_worktree
        await self._fire_hook(SESSION_START)
        herdr.report("idle", session_id=self._session.id)
        # MCP attaches in the background so the chat opens immediately;
        # per-server status lands in the feed when the connect finishes.
        if self._runtime.ctx.extras.get(MCP_EXTRA) is None:
            self._mcp_task = asyncio.ensure_future(self._attach_mcp())
        self._file_lister.prefetch()
        self._spinner_task = asyncio.ensure_future(self._spinner_loop())
        try:
            _set_key_modes(_QUERY_XTERM_MODE, self._key_mode_stdout)
            _set_key_modes(_ENABLE_KEY_MODES, self._key_mode_stdout)
            with patch_stdout(raw=True):
                try:
                    await self._app.run_async()
                except (EOFError, KeyboardInterrupt) as e:
                    # e.g. stdin EOF on a non-tty, Ctrl-C at the prompt, or a
                    # stray signal — a clean exit either way. Named on stderr
                    # because swallowed exceptions are undebuggable otherwise
                    # (a CI pty-test flake hid behind this for two runs).
                    self._quit = True
                    print(f"lecode: exiting on {type(e).__name__}", file=sys.stderr)
        finally:
            try:
                _set_key_modes(self._key_mode_restore, self._key_mode_stdout)
            finally:
                await self._fire_hook(SESSION_END)
                self._spinner_task.cancel()
                self._approval.cancel()
                self._runtime.ctx.approval_callback = None
                if self._worker_manager is not None:
                    self._worker_manager.confirm = None
                self._question.cancel()
                self._runtime.ctx.question_callback = None
                self.cancel_turn()
                if self._turn_task is not None:
                    await asyncio.gather(self._turn_task, return_exceptions=True)
                if self._mcp_task is not None:
                    await asyncio.gather(self._mcp_task, return_exceptions=True)
                    self._mcp_task = None
                lsp = self._runtime.ctx.extras.get("lsp")
                if lsp is not None:
                    await lsp.shutdown()
                background = self._runtime.ctx.extras.get(BACKGROUND_EXTRA)
                if background is not None:
                    await background.shutdown()
                if self._worker_manager is not None:
                    await self._worker_manager.shutdown()
                mcp = self._runtime.ctx.extras.get(MCP_EXTRA)
                if mcp is not None:
                    await mcp.shutdown()
                self._runtime.close()
                if self._input_area is not None and self._input_area.text.strip():
                    self._input_history.save_draft(self._input_area.text)
                self._app = None
                if self._session_lock is not None:
                    self._session_lock.release()
                    self._session_lock = None
                herdr.release()
        try:
            self.print_totals()
        finally:
            self._runtime.close()  # totals can reopen the session store's lazy fact reader
        return EXIT_OK

    async def _attach_mcp(self) -> None:
        """Background MCP connect; per-server status reported into the feed."""
        manager = await attach_mcp(
            self._runtime.registry, self._runtime.ctx, notify=self._feed.info
        )
        for status in manager.status():
            if status.state == "connected":
                self._feed.info(f"mcp {status.name}: connected · {status.tools} tools")
            elif status.state == "failed":
                self._feed.info(f"mcp {status.name}: failed — {status.error or 'connect error'}")

    def set_catalog(self, catalog: Any, *, origin: str, count: int) -> None:
        """Bind the live-fetched model catalog after the chat has opened.

        The catalog is fetched in the background at startup so the loading
        screen is not gated on the network; everything reads it late.
        """
        self._catalog = catalog
        self._runner._catalog = catalog
        self._runtime.ctx.catalog = catalog
        self._arg_rows_cache = None  # an open "/model " picker may now have rows
        with contextlib.suppress(Exception):  # unknown model — keep the default
            self._status.context_window = catalog.get(self._config.llm.model).context_window
        if self._worker_manager is not None:
            for worker in self._worker_manager.list():
                self._roster.sync_worker(worker, context_window=self._worker_context_window(worker))
        if origin == "live":
            self._feed.info(f"models: {count} fetched live from the provider")
        else:
            self._feed.info("models: catalog unavailable (fetch failed)")
        if self._app is not None:
            self._app.invalidate()

    async def _spinner_loop(self) -> None:
        """Advance the spinner and refresh branch/statusline/queue title."""
        while True:
            await asyncio.sleep(SPINNER_INTERVAL_S)
            if self._status.state is StatusLineState.RUNNING:
                self._status.spinner_frame += 1
            self._status.git = await self._git.get(self._cwd)
            # The runner drains the queues mid-turn; keep counts/title live.
            self._sync_queue_status()

    # -- submissions ----------------------------------------------------------

    async def _fire_hook(self, event: str, **payload: Any) -> MergedVerdict | None:
        """Dispatch a lifecycle hook event; ``None`` when nothing is configured.

        Observational callers ignore the verdict; only ``UserPromptSubmit``
        enforces a deny. Handler failures never raise here — the dispatcher
        converts them into verdicts (deny-safe on the enforced events).
        """
        hooks = self._runtime.hooks
        if hooks is None or not hooks.handlers.get(event):
            return None
        return await hooks.fire(event, **payload)

    async def _switch_hooks(self, old: Session, new: Session) -> None:
        """SessionEnd for the session switched away from, SessionStart for the
        new one — spawned by :meth:`switch_session` (a sync method)."""
        hooks = self._runtime.hooks
        if hooks is None:
            return
        end_handlers = hooks.handlers.get(SESSION_END, [])
        if end_handlers:
            envelope = build_envelope(SESSION_END, hooks.cwd, session=old)
            await dispatch_event(SESSION_END, envelope, end_handlers)
        await hooks.fire(SESSION_START)

    async def _allow_prompt(self, text: str) -> bool:
        verdict = await self._fire_hook(USER_PROMPT_SUBMIT, prompt=text)
        if verdict is not None and verdict.verdict == "deny":
            self._feed.info(f"prompt blocked by hook: {verdict.reason or 'UserPromptSubmit hook'}")
            return False
        return True

    def _with_notes(self, text: str) -> str:
        return "\n".join(self._pending_notes) + "\n\n" + text if self._pending_notes else text

    async def _guard_prompt(self, text: str) -> str | None:
        """Approve the final text, consuming only the notes included in it."""
        note_count = len(self._pending_notes)
        prompt = self._with_notes(text)
        if not await self._allow_prompt(prompt):
            return None
        del self._pending_notes[:note_count]
        return prompt

    async def _submit(self, text: str, *, steer: bool = False) -> None:
        """Route one submitted line: shell-outs, slash commands, or LLM input."""
        text = text.rstrip("\n")
        if not text.strip():
            return
        focused_worker_id = self._focused_worker_id
        if text.startswith("!!"):
            await self._run_shell(text[2:].strip(), share_with_llm=True, steer=steer)
        elif text.startswith("!"):
            await self._run_shell(text[1:].strip(), share_with_llm=False, steer=steer)
        elif text.startswith("/"):
            await self.handle_command(text)
        elif text.startswith(".") and await self._submit_persona(text, steer=steer):
            pass  # .persona <text>: handled (persona system-prompt overlay)
        else:
            if focused_worker_id is not None:
                worker = self.resolve_worker(focused_worker_id)
                if worker is None:
                    self._feed.error("focused worker no longer exists")
                    self.focus_worker(None)
                    return
                prompt = await self._guard_prompt(text)
                if prompt is None:
                    return
                self._input_history.append_string(text)
                self._feed.user_message(f"[@{worker.agent}] {text}")
                assert self._worker_manager is not None
                await self._worker_manager.send(worker.id, prompt, steer, from_human=True)
                self._feed.info(f"sent to @{worker.agent} ({worker.id[:8]})")
                return
            if self.loop_running():
                self._feed.info("a plan loop is running — /loop stop first")
                return
            mentions, cleaned = parse_mentions(text, self._runtime.agents)
            invocable = {a.name for a in self._runtime.agents.subagents()}
            targets = [name for name in mentions if name in invocable]
            if targets and not self._turn_running():
                prompt = await self._guard_prompt(cleaned or text)
                if prompt is None:
                    return
                self._input_history.append_string(text)
                self._feed.user_message(text)
                worker = await self._start_human_worker(targets[0], prompt)
                if worker is not None:
                    # Compatibility: direct @agent work remains awaitable through
                    # the established turn-task seam, but execution stays in the
                    # persistent human-origin worker manager.
                    self._turn_task = asyncio.create_task(self._wait_for_worker(worker.id))
                return
            self._root_stopped = False
            prepared = self._prepare_message(text)
            echo = self._attachment_echo()
            error = check_modalities(self._attachments.list(), self._runner.model, self.catalog)
            if error is not None:
                self._feed.error(error)
                return
            prepared = await self._guard_prompt(prepared)
            if prepared is None:
                return
            content = self._with_attachments(prepared)
            if content is None:
                return  # modality error already rendered; attachments kept
            self._input_history.append_string(text)
            if not self._turn_running():
                # Queued messages are listed in the chatbox instead of the
                # transcript; they echo when the model actually sees them.
                self._feed.user_message(text + echo)
            self._enqueue_or_start(content, steer=steer)

    async def _start_human_worker(self, agent: str, prompt: str) -> Any | None:
        """Start direct ``@agent`` work as a persistent human-origin worker."""
        if self._worker_manager is None:
            self._feed.error("workers are unavailable")
            return None
        try:
            worker = await self._worker_manager.start(
                self._runtime.ctx,
                agent=agent,
                prompt=prompt,
                description=prompt.splitlines()[0][:80],
                origin="human",
                background=True,
            )
        except (RuntimeError, SubagentError, WorktreeError) as e:
            self._feed.error(str(e))
            return None
        self._roster.sync_worker(worker, context_window=self._worker_context_window(worker))
        self._feed.info(
            f"worker {worker.id[:8]} started for @{agent} · /agent {worker.id[:8]} focus"
        )
        self._invalidate()
        return worker

    async def _wait_for_worker(self, worker_id: str) -> None:
        """Keep direct worker execution compatible with the legacy turn seam."""
        assert self._worker_manager is not None
        try:
            await self._worker_manager.wait(worker_id)
        except SubagentError as e:
            self._feed.error(str(e))

    def _with_attachments(self, text: str) -> MessageContent | None:
        """Attach pending attachments to ``text``; ``None`` = blocked (modality)."""
        attachments = self._attachments.list()
        if not attachments:
            return text
        error = check_modalities(attachments, self._runner.model, self.catalog)
        if error is not None:
            self._feed.error(error)
            return None
        parts: list[ContentPart] = [{"type": "text", "text": text}]
        parts += to_content_parts(attachments)
        self._attachments.clear()
        return parts

    def _attachment_echo(self) -> str:
        """``  📎 a.png, b.pdf`` suffix for the user-message echo."""
        attachments = self._attachments.list()
        if not attachments:
            return ""
        return "  📎 " + ", ".join(a.path.name for a in attachments)

    def _prepare_message(self, text: str) -> str:
        """Pull ``@path`` media refs into attachments, then apply ``@agent``
        routing context."""
        before = len(self._attachments)
        text = extract_attachment_refs(text, self._cwd, self._attachments)
        for attachment in self._attachments.list()[before:]:
            self._feed.info(
                f"📎 {attachment.path.name} ({attachment.media_kind}, "
                f"{format_size(attachment.size_bytes)})"
            )
        mentions, cleaned = parse_mentions(text, self._runtime.agents)
        if mentions:
            names = ", ".join(f"@{name}" for name in mentions)
            text = (
                f"(The user mentioned agent(s) {names}; no subagent was "
                f"dispatched — treat the mention as context.)\n{cleaned}"
            )
        return text

    async def _submit_persona(self, text: str, *, steer: bool) -> bool:
        """``.persona <text>``: submit with a persona system-prompt overlay.

        Returns ``True`` when the input was consumed (known persona).
        """
        name, _, rest = text[1:].partition(" ")
        if name not in persona_names():
            return False
        try:
            body = load_text("prompts", f"personas/{name}.md", cwd=self._cwd)
        except FileNotFoundError:
            self._feed.error(f"persona not found: {name}")
            return True
        if not rest.strip():
            self._feed.error(f"usage: .{name} <text>")
            return True
        prompt = rest.strip()
        overlay = body.strip()
        if self._turn_running():
            prompt = f"{overlay}\n\n{prompt}"
            overlay = None
        prompt = await self._guard_prompt(prompt)
        if prompt is None:
            return True
        self._input_history.append_string(text)
        if not self._turn_running():
            self._feed.user_message(text)
        self._enqueue_or_start(prompt, steer=steer, overlay=overlay)
        return True

    def _enqueue_or_start(
        self, text: MessageContent, *, steer: bool = False, overlay: str | None = None
    ) -> None:
        """Queue while a turn runs (5+5 limits), else start the turn now.

        ``overlay`` is an extra system message for this turn only (persona
        prefix). Queued while a turn runs, it degrades to an inline note (and
        is dropped when the message carries attachment parts).
        """
        if self._turn_running():
            if overlay is not None and isinstance(text, str):
                text = f"{overlay}\n\n{text}"
            queue = self._steer_queue if steer else self._input_queue
            try:
                queue.put_nowait(text)
            except asyncio.QueueFull:
                which = "steer" if steer else "input"
                self._feed.info(f"{which} queue is full ({QUEUE_LIMIT})")
            self._sync_queue_status()
            return
        self._turn_task = asyncio.ensure_future(self._run_turn(text, overlay=overlay))

    async def _run_shell(self, cmd: str, *, share_with_llm: bool, steer: bool) -> None:
        """``!cmd`` shows output locally; ``!!cmd`` also feeds it to the LLM."""
        if not cmd:
            return
        if not share_with_llm:
            self._input_history.append_string("!" + cmd)
        self._feed.user_message(("!!" if share_with_llm else "!") + cmd)
        self._activity("running shell")
        self._shell_task = asyncio.current_task()
        try:
            result = await run_proc(
                [user_shell(), "-c", cmd], cwd=self._cwd, timeout=SHELL_TIMEOUT_S
            )
        except asyncio.CancelledError:
            self._feed.info("shell command cancelled")
            return
        finally:
            self._shell_task = None
        output = result.stdout
        if result.stderr:
            output = f"{output}\n{result.stderr}" if output else result.stderr
        if result.timed_out:
            output += "\n(timed out)"
        is_error = result.exit_code != 0 or result.timed_out
        self._feed.tool_result("shell", output or "(no output)", is_error=is_error)
        if share_with_llm:
            prompt = await self._guard_prompt(f"!{cmd}\n\n{output}")
            if prompt is not None:
                self._input_history.append_string("!!" + cmd)
                self._enqueue_or_start(prompt, steer=steer)

    async def handle_command(self, text: str) -> None:
        """Dispatch a ``/command`` line through the slash registry."""
        self._feed.user_message(text)
        parts = text[1:].split()
        query = parts[0] if parts else ""
        args = parts[1:]
        try:
            command = self._commands.match(query)
        except UnknownCommandError:
            self._input_history.append_string(text)
            self._feed.info(f"unknown command: /{query}")
            return
        except AmbiguousCommandError as e:
            self._input_history.append_string(text)
            matches = ", ".join(f"/{name}" for name in e.matches)
            self._feed.info(f"ambiguous command: /{query} ({matches})")
            return
        if (
            command.name == "agent"
            and len(args) > 2
            and args[1] in {"send", "resume"}
            and not await self._allow_prompt(" ".join(args[2:]))
        ):
            return
        approved_prompt = None
        if command.name == "retry" and not self.turn_busy():
            last_user = next(
                (m for m in reversed(self._store.load_messages(self._session)) if m.role == "user"),
                None,
            )
            content = last_user.message.get("content") if last_user is not None else None
            if isinstance(content, str):
                prompt = await self._guard_prompt(content)
                if prompt is None:
                    return
                approved_prompt = (content, prompt)
        # /retry mutates history before submitting; approve before that mutation,
        # then let its exact prompt consume this task-local approval once.
        token = self._approved_prompt.set(approved_prompt)
        defer_history = command.name in {"retry", "chain", "loop", "review", "redo"} or (
            command.name not in {name for name, _ in BUILTIN_COMMANDS}
        )
        # Non-submitting commands retain their original ordering: undo/rewind
        # must leave a tombstone last, and session switches log in the old session.
        if not defer_history:
            self._input_history.append_string(text)
        command_token = self._command_input.set([text] if defer_history else [])
        try:
            await command.handler(self, args)
            remaining = self._take_command_input()
            if remaining is not None:
                self._input_history.append_string(remaining)
        finally:
            self._approved_prompt.reset(token)
            self._command_input.reset(command_token)

    # -- inline permission prompt ----------------------------------------------

    def _invalidate(self) -> None:
        if self._app is not None:
            self._app.invalidate()

    def _activity(self, label: str | None) -> None:
        """Set the statusline activity label and repaint.

        The indicator lives in the statusline's state segment, not as a
        printed transient line — console writes through ``patch_stdout``
        forced a full app repaint per write and visibly flickered.
        """
        self._status.activity = label
        self._invalidate()

    def _show_approval_head(self) -> None:
        """Print the FIFO head once, keeping worker attribution with the ask."""
        pending = self._approval.pending
        if pending is None:
            return
        shown = getattr(self, "_shown_approval", None)
        if shown is pending.future:
            return
        self._shown_approval = pending.future
        attribution = (
            f"[worker {pending.worker[:8]} · {pending.conversation}] " if pending.worker else ""
        )
        self._feed.permission(
            attribution
            + approval_prompt_text(
                pending.tool_name, pending.target, allow_always=pending.allow_always
            )
        )

    def _resolve_approval(self, decision: ApprovalDecision) -> None:
        self._approval.resolve(decision)
        self._shown_approval = None
        self._show_approval_head()
        self._invalidate()

    async def _request_approval(
        self,
        tool_name: str,
        args: dict[str, Any],
        reason: str,
        *,
        worker: str | None = None,
        conversation: str = "main",
    ) -> ApprovalDecision:
        """``ctx.approval_callback``: inline y/a/n/ESC ask during a turn."""
        target = target_of(tool_name, args)
        if reason:
            self._feed.info(reason)  # doom-loop coach reasons land here too
        herdr.report("blocked", message=f"approval needed: {tool_name}")
        future = self._approval.request(
            tool_name, target, reason, worker=worker, conversation=conversation
        )
        self._show_approval_head()
        self._status.state = StatusLineState.AWAITING_APPROVAL
        self._invalidate()
        self._spawn(self._notifier.approval_needed(tool_name))
        self._spawn(self._fire_hook(NOTIFICATION, kind="approval", tool_name=tool_name))
        try:
            return await future
        finally:
            self._approval.cancel(future)
            self._shown_approval = None
            self._show_approval_head()
            self._status.state = (
                StatusLineState.AWAITING_APPROVAL
                if self._approval.is_pending
                else StatusLineState.RUNNING
            )
            if not self._approval.is_pending:
                herdr.report("working")
            self._invalidate()

    async def _confirm_worker_worktree(self, question: str) -> bool:
        """Ask the TUI user before a dirty write worker gets a separate worktree."""
        herdr.report("blocked", message="approval needed: dirty worktree")
        future = self._approval.request(
            "dirty worktree",
            question,
            "",
            allow_always=False,
        )
        self._show_approval_head()
        self._status.state = StatusLineState.AWAITING_APPROVAL
        self._invalidate()
        try:
            return isinstance(await future, AllowOnce)
        finally:
            self._approval.cancel(future)
            self._shown_approval = None
            self._show_approval_head()
            self._status.state = (
                StatusLineState.AWAITING_APPROVAL
                if self._approval.is_pending
                else StatusLineState.RUNNING
                if self.turn_busy()
                else StatusLineState.IDLE
            )
            if not self._approval.is_pending:
                herdr.report("working" if self.turn_busy() else "idle")
            self._invalidate()

    def _render_question(self) -> None:
        """Record the current question in the feed; its options live in the picker panel."""
        question = self._question.current()
        if question is None:
            return
        header = question.get("header")
        first = f"[{header}] {question['question']}" if header else str(question["question"])
        self._feed.permission(first)

    def _on_question_key(self, outcome: str) -> None:
        """After a question keypress: record an advance and repaint the panel."""
        if outcome == "advanced":
            self._render_question()
        self._invalidate()

    async def _request_question(self, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``ctx.question_callback``: inline arrow-key picker during a turn."""
        future = self._question.request(questions)
        self._render_question()
        herdr.report("blocked", message="answer needed: ask_user")
        self._status.state = StatusLineState.QUESTION
        self._invalidate()
        self._spawn(self._notifier.approval_needed("ask_user"))
        self._spawn(self._fire_hook(NOTIFICATION, kind="approval", tool_name="ask_user"))
        try:
            return await future
        finally:
            self._question.cancel()
            self._status.state = StatusLineState.RUNNING
            herdr.report("working")
            self._invalidate()

    # -- turns ------------------------------------------------------------------

    def _turn_running(self) -> bool:
        return self._turn_task is not None and not self._turn_task.done()

    def cancel_turn(self) -> bool:
        """Cancel the in-flight turn (Ctrl-C); ``True`` if one was cancelled."""
        if self._turn_running():
            assert self._turn_task is not None
            self._root_stopped = True
            self._turn_task.cancel()
            return True
        return False

    async def _stop_viewed_worker(self, worker_id: str) -> None:
        assert self._worker_manager is not None
        await self._worker_manager.stop(worker_id)
        await self._fire_hook(INTERRUPT)
        self._invalidate()

    def cancel_action(self) -> bool:
        """Cancel a non-turn action (plan loop, ``!cmd`` shell-out); ``True``
        if one was cancelled. Checked by Ctrl-C after :meth:`cancel_turn`."""
        if self.loop_running():
            assert self._loop_task is not None
            self._loop_task.cancel()
            return True
        if self._shell_task is not None and not self._shell_task.done():
            self._shell_task.cancel()
            return True
        return False

    def _next_queued(self) -> MessageContent | None:
        """Pop the next pending message, steer queue (priority) first."""
        for queue in (self._steer_queue, self._input_queue):
            try:
                return queue.get_nowait()
            except asyncio.QueueEmpty:
                continue
        return None

    def _sync_queue_status(self) -> None:
        self._status.queued = self._input_queue.qsize()
        self._status.steered = self._steer_queue.qsize()
        if self._chatbox is not None:
            self._chatbox.title = self._chatbox_title()
        self._invalidate()

    @staticmethod
    def _queue_label(message: MessageContent) -> str:
        """First line of a queued message, shortened for the chatbox title."""
        text = describe_content(message).splitlines()[0]
        return text[:29] + "…" if len(text) > 30 else text

    def _chatbox_title(self) -> str:
        """``message`` at rest; pending prompts listed while a turn runs."""
        steered, queued = self.queued_prompts()
        parts = []
        if queued:
            parts.append("queue: " + ", ".join(self._queue_label(m) for m in queued))
        if steered:
            parts.append("steer: " + ", ".join(self._queue_label(m) for m in steered))
        recipient = "message"
        if self._focused_worker_id is not None:
            worker = self.resolve_worker(self._focused_worker_id)
            if worker is not None:
                recipient = f"to @{worker.agent} ({worker.id[:8]})"
        return recipient if not parts else recipient + " · " + " · ".join(parts)

    async def _run_turn(self, text: MessageContent, *, overlay: str | None = None) -> None:
        message: dict[str, Any] = {"role": "user", "content": text}
        self._history.append(message)
        self._store.append_message(self._session, message)
        # Live context growth: the submitted message joins the next prompt.
        self._status.context_used += self._estimate(describe_content(text))
        run_history = self._history
        if overlay is not None:
            # Persona overlay: an extra system message for this turn only —
            # appended after the base system prompt, never persisted.
            run_history = [self._history[0], {"role": "system", "content": overlay}]
            run_history += self._history[1:]
        self._status.state = StatusLineState.RUNNING
        self._feed.stream_start()
        self._activity("thinking")
        self._signals.emit(START)
        herdr.report("working", session_id=self._session.id)
        result = None
        cancelled = False
        try:
            result = await self._runner.run(run_history, on_event=self._on_event)
        except asyncio.CancelledError:
            cancelled = True
            self._feed.info("turn cancelled")
            for run in self._roster.cancel_running():
                self._feed.agent_summary(run)
        except ProviderError:
            pass  # already rendered via the Error event
        finally:
            self._feed.stream_end()
            self._signals.emit(STOP)
            herdr.report("idle")
            self._status.state = StatusLineState.IDLE
            self._status.activity = None
        self._sync_usage()
        self._status.usage_incomplete |= cancelled
        if result is not None:
            if result.final_text:
                self._last_response = result.final_text
            totals = result.usage_totals
            # Last API call's prompt size — the real context fill.
            self._status.context_used = totals.context_tokens or totals.input_tokens
            self._feed.turn_stats(
                context_used=self._status.context_used,
                context_window=self._status.context_window,
                input_tokens=totals.input_tokens,
                output_tokens=totals.output_tokens,
                cost_usd=totals.cost_usd,
                session_cost_usd=self._status.cost_usd,
                tool_calls=result.tool_calls,
                turns=result.turns,
                elapsed_s=result.elapsed_s,
            )
            if result.stop_reason == "context_overflow":
                self._feed.error("context full even after compaction — /compact or /new")
        if self._pending_review is not None:
            self._feed.review(self._pending_review.model, self._pending_review.feedback)
            self._pending_review = None
        # Queued messages were persisted by the runner; rebuild from disk so
        # the next turn sees the same history the model saw.
        self._history = [{"role": "system", "content": self._runtime.system_prompt}]
        self._history += self._store.load_for_model(self._session)
        follow_up = None if cancelled or self._quit else self._next_queued()
        self._sync_queue_status()
        if follow_up is not None:
            self._feed.user_message(describe_content(follow_up))
            self._turn_task = asyncio.ensure_future(self._run_turn(follow_up))

    async def _run_subagent_turn(self, name: str, prompt: str) -> None:
        """A direct ``@agent`` submission: the subagent answers as a side query.

        The exchange never enters the message history the model replays, but
        the run's activity record is persisted for resume/inspection.
        """
        self._status.state = StatusLineState.RUNNING
        self._activity(f"@{name} working")
        herdr.report("working", session_id=self._session.id)
        outcome: SubagentOutcome | None = None
        try:
            outcome = await run_subagent(
                self._runtime.ctx,
                self._runtime.registry,
                self._runtime.agents,
                name=name,
                prompt=prompt,
                on_event=self._on_child_event,
            )
        except SubagentError as e:
            self._feed.error(str(e))
        except asyncio.CancelledError:
            self._feed.info("turn cancelled")
        finally:
            self._status.state = StatusLineState.IDLE
            herdr.report("idle")
            self._status.activity = None
        if outcome is not None:
            self._roster.finish(outcome.run_id, answer=outcome.text)
            self._feed.assistant_text(outcome.text)
            self._last_response = outcome.text
            self._status.input_tokens += outcome.input_tokens
            self._status.output_tokens += outcome.output_tokens
            self._status.cost_usd += outcome.cost_usd

    # -- plan loop / prompt chain ---------------------------------------------

    def start_loop(self, plan_path: Path, max_iterations: int) -> None:
        """``/loop``: run a plan loop over this session in the background."""
        command = self._take_command_input()

        async def run_iteration(text: str) -> str:
            nonlocal command
            prompt = await self._guard_prompt(text)
            if prompt is None:
                raise _PromptBlocked
            if command is not None:
                self._input_history.append_string(command)
                command = None
            message: dict[str, Any] = {"role": "user", "content": prompt}
            self._history.append(message)
            self._store.append_message(self._session, message)
            self._feed.stream_start()
            self._activity("thinking")
            result = await self._runner.run(list(self._history), on_event=self._on_event)
            # The runner persisted everything; rebuild from disk like _run_turn.
            self._history = [{"role": "system", "content": self._runtime.system_prompt}]
            self._history += self._store.load_for_model(self._session)
            return result.final_text

        async def _loop() -> None:
            self._status.state = StatusLineState.RUNNING
            herdr.report("working", session_id=self._session.id)
            try:
                result = await run_plan_loop(
                    run_iteration,
                    plan_path,
                    cwd=self._cwd,
                    max_iterations=max_iterations,
                    on_progress=self._feed.info,
                )
            except _PromptBlocked:
                return
            except asyncio.CancelledError:
                self._feed.info("loop stopped")
                return
            except ProviderError as e:
                self._feed.error(f"loop failed: {e}")
                return
            finally:
                self._feed.stream_end()
                self._status.state = StatusLineState.IDLE
                herdr.report("idle")
                self._status.activity = None
            if result.stop_reason == "done":
                self._feed.info(f"loop done: plan complete after {result.iterations} iteration(s)")
            elif result.stop_reason == "max_iterations":
                self._feed.info(
                    f"loop stopped: max iterations ({result.iterations}) — "
                    f"remaining: {', '.join(result.remaining)}"
                )
            else:
                self._feed.error(f"loop failed: {result.error}")

        self._loop_task = asyncio.ensure_future(_loop())

    def start_chain(self, topic: str) -> None:
        """``/chain``: brainstorm → plan → code → review as the turn task."""
        self._turn_task = asyncio.ensure_future(self._run_chain(topic, self._take_command_input()))

    async def _run_chain(self, topic: str, command: str | None = None) -> None:
        """Run the chain; each phase renders as it completes (not persisted)."""
        app = self

        class GuardedRunner(AgentRunner):
            async def run(
                self,
                messages: Sequence[Mapping[str, Any]],
                on_event: OnEvent | None = None,
                **kwargs: Any,
            ) -> RunResult:
                nonlocal command
                prompt = await app._guard_prompt(messages[-1]["content"])
                if prompt is None:
                    raise _PromptBlocked
                if command is not None:
                    app._input_history.append_string(command)
                    command = None
                messages = [*messages[:-1], {"role": "user", "content": prompt}]
                return await super().run(messages, on_event, **kwargs)

        def factory() -> AgentRunner:
            # Fresh runner per phase; no session binding → chain is a side
            # computation rendered to the feed, not written to the session.
            return GuardedRunner(
                self._runner.provider,
                self._runtime.registry,
                self._runtime.ctx,
                catalog=self.catalog,
                refresh_prompt=lambda: refresh_system_prompt(self._runtime),
            )

        def on_phase(phase: str, output: str) -> None:
            self._feed.assistant_text(f"## {phase}\n\n{output}")

        self._status.state = StatusLineState.RUNNING
        self._activity("chain running")
        herdr.report("working", session_id=self._session.id)
        try:
            result = await run_chain(
                factory,
                topic,
                system_prompt=self._runtime.system_prompt,
                cwd=self._cwd,
                on_phase=on_phase,
            )
        except _PromptBlocked:
            return
        except asyncio.CancelledError:
            self._feed.info("turn cancelled")
            return
        except ProviderError as e:
            self._feed.error(f"chain failed: {e}")
            return
        finally:
            self._status.state = StatusLineState.IDLE
            herdr.report("idle")
            self._status.activity = None
        if result.final:
            self._last_response = result.final

    def _estimate(self, text: str) -> int:
        """Live token estimate, calibrated per model by real prompt usage."""
        return max(1, int(len(text) / self._char_per_token))

    def _on_event(self, event: Any) -> None:
        """Runner event → feed rendering (+ statusline state)."""
        if isinstance(event, Token):
            # Live context growth: streamed output becomes next round's input.
            self._status.context_used += self._estimate(event.text)
            self._feed.stream_token(event.text)
        elif isinstance(event, Reasoning):
            self._status.context_used += self._estimate(event.text)
            self._feed.stream_token(event.text, thinking=True)
        elif isinstance(event, ToolCall):
            self._status.context_used += self._estimate(event.arguments)
            self._feed.tool_call(event.name, " ".join(event.arguments.split()))
            self._activity(f"running {event.name}")
        elif isinstance(event, ToolResult):
            self._status.context_used += self._estimate(event.content)
            self._feed.tool_result(event.name, event.content, event.is_error)
            run_id = str(event.metadata.get("run_id") or "") if event.metadata else ""
            if run_id:
                # A finished task tool run: pair its answer with the roster entry.
                self._roster.finish(run_id, answer=event.content, is_error=event.is_error)
            self._activity("thinking")
        elif isinstance(event, Error):
            self._feed.error(event.message)
            self._spawn(self._notifier.error(event.message))
            self._spawn(self._fire_hook(NOTIFICATION, kind="error", reason=event.message))
        elif isinstance(event, Retrying):
            self._feed.retrying(event.attempt, event.delay)
        elif isinstance(event, QueuedMessage):
            # Echo a queued message when it actually joins the conversation.
            self._feed.user_message(describe_content(event.content))
            self._sync_queue_status()
        elif isinstance(event, LlmCall):
            self._feed.llm_call(event.model, event.turn)
            self._activity("thinking")
        elif isinstance(event, LlmResponse):
            self._status.input_tokens += event.input_tokens
            self._status.output_tokens += event.output_tokens
            self._status.cost_usd += event.cost_usd
            self._status.usage_incomplete |= getattr(event, "usage_incomplete", False)
            if event.elapsed_s > 0 and event.output_tokens > 0:
                self._status.timed_output_tokens += event.output_tokens
                self._status.model_elapsed_s += event.elapsed_s
            if event.input_tokens > 0 and event.prompt_chars > 0:
                # Calibrate the live estimate: EMA of chars/token, clamped.
                ratio = min(max(event.prompt_chars / event.input_tokens, 2.0), 8.0)
                self._char_per_token = 0.5 * self._char_per_token + 0.5 * ratio
            self._feed.llm_response(
                event.model,
                event.turn,
                event.input_tokens,
                event.output_tokens,
                event.cost_usd,
                elapsed_s=event.elapsed_s,
            )
            self._invalidate()
        elif isinstance(event, Done):
            self._feed.stream_end()
            self._spawn(self._notifier.task_finish())
            self._spawn(self._fire_hook(NOTIFICATION, kind="finish"))
        elif isinstance(event, CompactionStarted):
            self._feed.info(
                f"context near the window ({event.context_tokens}/{event.threshold} tokens) "
                "— compacting…"
            )
        elif isinstance(event, CompactionFinished):
            self._feed.info(f"compacted into a {event.summary_chars}-char summary")
        elif isinstance(event, Review):
            # Rendered after the stats line in _run_turn, not mid-stream.
            self._pending_review = event

    def _on_child_event(self, progress: SubagentProgress) -> None:
        """Subagent progress → the live roster; one summary line when it ends.

        Per-call child detail stays in the roster/detail panel instead of
        flooding the scrollback; a finished run leaves one attributed summary
        line. Token/Reasoning are ignored: they would interleave with the
        parent's own stream.
        """
        run = self._roster.observe(progress)
        if not run.worker and isinstance(progress.event, (Error, Done)):
            self._feed.agent_summary(run)
        self._invalidate()

    # -- agent roster / detail panel -------------------------------------------

    @property
    def roster(self) -> AgentRoster:
        return self._roster

    @property
    def worker_manager(self) -> Any | None:
        return self._worker_manager

    async def submit_worker(self, worker_id: str) -> dict[str, Any]:
        """Submit a human worker and apply its root wake-up policy."""
        if self._worker_manager is None:
            raise RuntimeError("workers are unavailable")
        note = await self._worker_manager.submit(worker_id)
        if note["new"] and note["deliver"]:
            await self._on_worker_notification(note)
        return note

    @property
    def detail_run_id(self) -> str | None:
        return self._detail_run_id

    def open_agent_run(self, run_id: str) -> bool:
        """Show one run's live detail panel; ``False`` for an unknown run."""
        run = self._roster.get(run_id)
        if run is None:
            return False
        if run.worker:
            return self.focus_worker(run_id)
        self.focus_worker(None)
        self._detail_run_id = run_id
        if self._roster_window is not None:
            self._roster_window.vertical_scroll = 0
        self._invalidate()
        return True

    def close_agent_run(self) -> None:
        self.focus_worker(None)

    def _roster_visible(self) -> bool:
        return self._detail_run_id is not None or self._roster.has_running()

    def _term_width(self) -> int:
        if self._app is not None:
            with contextlib.suppress(Exception):
                return self._app.output.get_size().columns
        return 80

    def _roster_text(self) -> ANSI:
        """Roster/detail rows as prompt_toolkit text (ANSI via Rich, like the
        toolbar). Rich ``Text`` objects are unhashable and cannot be the
        fragments a ``FormattedTextControl`` caches."""
        width = self._term_width()
        if self._detail_run_id is not None:
            run = self._roster.get(self._detail_run_id)
            transcript = None
            if run is not None and run.session_id is not None:
                with contextlib.suppress(Exception):
                    child = self._store.open(run.session_id)
                    transcript = [
                        record.message for record in self._store.load_messages(child)
                    ] or None
            lines = detail_lines(run, self._theme, width, transcript)
        else:
            lines = roster_lines(self._roster, self._theme, width)
        with self._console.capture() as capture:
            self._console.print(*lines, sep="\n")
        return ANSI(capture.get())

    # -- agents / totals ----------------------------------------------------------

    def cycle_agent(self) -> str:
        """Tab on empty input: switch to the next primary agent."""
        self._agent_name = self._runtime.agents.cycle(self._agent_name)
        self._runtime.agent_name = self._agent_name
        agent = self._runtime.agents.get(self._agent_name)
        checker = self._base_checker
        if agent is not None and agent.overlay is not None:
            checker = checker.for_agent(agent.overlay)
        self._runtime.ctx.permission_checker = checker
        self._status.agent = self._agent_name
        self._feed.info(f"agent: {self._agent_name}")
        return self._agent_name

    def print_totals(self) -> None:
        """Cost-reporting requirement: full-session totals on exit."""
        input_tokens, output_tokens, cost, incomplete = self.current_session_usage()
        self._feed.info(
            f"Session {self._session.name}: tokens {input_tokens} in / "
            f"{output_tokens} out · cost ${cost:.4f}" + (" incomplete" if incomplete else "")
        )
