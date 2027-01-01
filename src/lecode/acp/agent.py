"""lecode as an ACP agent: sessions, streamed turns, approvals and questions over stdio.

Each ACP session owns a full lecode runtime (permissions, hooks, MCP, a
provider client) and holds the session's attach lock, so several sessions
run in parallel and a TUI cannot attach to one that a client is driving.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import uuid
from asyncio.streams import FlowControlMixin
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from acp import PROTOCOL_VERSION, RequestError, run_agent
from acp.interfaces import Agent, Client
from acp.schema import (
    AgentCapabilities,
    AllowedOutcome,
    CloseSessionResponse,
    DeleteSessionResponse,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    McpCapabilities,
    NewSessionResponse,
    PromptCapabilities,
    PromptResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionDeleteCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SessionMode,
    SessionModeState,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    ToolCallUpdate,
)

from lecode import __version__
from lecode.acp import mapping
from lecode.agent.builder import (
    Runtime,
    build_runtime,
    refresh_system_prompt,
    runtime_prompt_sections,
)
from lecode.agent.runner import (
    AgentEvent,
    AgentRunner,
    CompactionFinished,
    CompactionStarted,
    Error,
    LlmResponse,
    Reasoning,
    Retrying,
    Token,
    ToolCall,
    ToolResult,
)
from lecode.config.models import Config, PermissionMode
from lecode.context.skills import COMMAND_SLUG, load_skills
from lecode.extras.background import BACKGROUND_EXTRA
from lecode.extras.workers import WORKER_EXTRA
from lecode.hooks import SESSION_END, SESSION_START, USER_PROMPT_SUBMIT
from lecode.multimodal import describe_content
from lecode.permission.checker import ApprovalDecision, PermissionChecker
from lecode.providers import ProviderError
from lecode.providers.catalog import AmbiguousModelError, Catalog, ModelNotFoundError
from lecode.providers.thinking import ALL_LEVELS, thinking_levels
from lecode.providers.types import ChatMessage
from lecode.session.compaction import COMPACT_KEEP_TAIL, compact_session
from lecode.session.naming import auto_name, unique_name
from lecode.session.stats import session_stats
from lecode.session.storage import (
    Session,
    SessionInUseError,
    SessionLock,
    SessionNotFoundError,
    SessionStore,
)
from lecode.session.title import generate_title
from lecode.slash.commands.status import context_breakdown, render_status

log = logging.getLogger(__name__)

#: Large enough for embedded file context in prompts (the SDK default).
STREAM_LIMIT = 50 * 1024 * 1024

MODES = [
    SessionMode(id="yolo", name="Full access", description="Every tool call is allowed."),
    SessionMode(id="readonly", name="Read only", description="Writes and commands are denied."),
]

_MODE_IDS: dict[str, PermissionMode] = {"yolo": "yolo", "readonly": "readonly"}

#: Commands lecode runs itself over ACP; skills with ``register_cmd`` join them.
BUILTIN_COMMANDS: list[tuple[str, str, str | None]] = [
    ("compact", "Compact the context now", None),
    ("mode", "Show or switch the permission mode", "yolo | readonly"),
    ("status", "Show context usage and session cost", None),
]
_BUILTIN_NAMES = frozenset(name for name, _, _ in BUILTIN_COMMANDS)


@dataclass
class _Usage:
    """Running session totals, so updates never re-read the session file."""

    context: int = 0
    input: int = 0
    output: int = 0
    cost: float = 0.0
    incomplete: bool = False

    @classmethod
    def of(cls, store: SessionStore, session: Session) -> _Usage:
        stats = session_stats(store, session)
        return cls(
            stats.context_tokens,
            stats.input_tokens,
            stats.output_tokens,
            stats.cost_usd,
            stats.usage_incomplete,
        )


ProviderFactory = Callable[[Config], Any]
CatalogLoader = Callable[[Config], Awaitable[Catalog]]


@dataclass
class _LiveSession:
    session: Session
    store: SessionStore
    lock: SessionLock | None
    runtime: Runtime
    runner: AgentRunner
    client: Any
    cwd: Path
    mode: PermissionMode
    turn: asyncio.Task[Any] | None = None
    #: Tool calls of the running turn, to tie approval requests to their card.
    calls: dict[str, ToolCall] = field(default_factory=dict)
    title_task: asyncio.Task[None] | None = None
    usage: _Usage = field(default_factory=_Usage)
    #: The command list last sent, to resend only when skills change.
    commands: list[tuple[str, str, str | None]] = field(default_factory=list)
    #: Open compaction card: ``(id, trigger, tokens before)``.
    compaction: tuple[str, str, int] | None = None
    #: Worker cards sent and the usage already counted for each worker.
    worker_usage: dict[str, tuple[int, int, float]] = field(default_factory=dict)

    @property
    def config(self) -> Config:
        return self.runtime.ctx.config

    @property
    def id(self) -> str:
        return self.session.id

    def find_call(self, name: str, args: dict[str, Any] | None = None) -> str | None:
        for call in reversed(self.calls.values()):
            if call.name != name:
                continue
            if args is None or mapping.parse_arguments(call.arguments) == args:
                return call.id
        return None


class LecodeAcpAgent:
    """The ACP ``Agent`` implementation; one instance per stdio connection."""

    def __init__(
        self,
        config: Config,
        *,
        provider_factory: ProviderFactory,
        catalog_loader: CatalogLoader | None = None,
        mode: PermissionMode | None = None,
        allowed_tools: list[str] | None = None,
        attach_mcp: bool = True,
        model_pinned: bool = False,
    ) -> None:
        self._config = config
        self._provider_factory = provider_factory
        self._catalog_loader = catalog_loader
        self._mode: PermissionMode = mode or config.permissions.mode
        self._read_only = mode == "readonly"
        self._allowed_tools = allowed_tools
        self._attach_mcp = attach_mcp
        #: ``--model`` was given: it wins over a model saved in a loaded session.
        self._model_pinned = model_pinned
        self._catalog: Catalog | None = None
        self._sessions: dict[str, _LiveSession] = {}
        self._conn: Client | None = None

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    # -- lifecycle -------------------------------------------------------------

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Any = None,
        **_: Any,
    ) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=min(protocol_version, PROTOCOL_VERSION),
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(embedded_context=True, image=True),
                mcp_capabilities=McpCapabilities(http=True, sse=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    close=SessionCloseCapabilities(),
                    delete=SessionDeleteCapabilities(),
                ),
            ),
            agent_info=Implementation(name="lecode", title="lecode", version=__version__),
        )

    async def new_session(
        self, cwd: str, mcp_servers: list[Any] | None = None, **_: Any
    ) -> NewSessionResponse:
        store = SessionStore()
        session = store.create(auto_name(store), cwd, model=self._config.llm.model, auto_title=True)
        live = await self._open(store, session, Path(cwd), mcp_servers)
        self._after_open(live)
        return NewSessionResponse(
            session_id=live.id, modes=self._modes(live), config_options=self._options(live)
        )

    async def load_session(
        self, cwd: str, session_id: str, mcp_servers: list[Any] | None = None, **_: Any
    ) -> LoadSessionResponse:
        if session_id in self._sessions:
            raise RequestError.invalid_params({"message": f"session already open: {session_id}"})
        store = SessionStore()
        try:
            session = store.open(session_id)
        except SessionNotFoundError, ValueError:
            raise RequestError.invalid_params(
                {"message": f"unknown session: {session_id}"}
            ) from None
        live = await self._open(store, session, Path(cwd), mcp_servers)
        for update in mapping.replay_updates(store.load_for_model(session), live.cwd):
            await self._send(live.id, update)
        self._after_open(live)
        return LoadSessionResponse(modes=self._modes(live), config_options=self._options(live))

    async def list_sessions(self, cwd: str | None = None, **_: Any) -> ListSessionsResponse:
        store = SessionStore()
        return ListSessionsResponse(
            sessions=[
                SessionInfo(
                    session_id=m.id, cwd=m.cwd, title=m.name, updated_at=_updated_at(store, m)
                )
                for m in store.list_sessions(cwd)
            ]
        )

    async def close_session(self, session_id: str, **_: Any) -> CloseSessionResponse:
        live = self._sessions.pop(session_id, None)
        if live is not None:
            await self._close(live)
        return CloseSessionResponse()

    async def delete_session(self, session_id: str, **_: Any) -> DeleteSessionResponse:
        live = self._sessions.pop(session_id, None)
        if live is not None:
            await self._close(live)
        try:
            SessionStore().delete(session_id)
        except SessionNotFoundError, ValueError:
            raise RequestError.invalid_params(
                {"message": f"unknown session: {session_id}"}
            ) from None
        except SessionInUseError as exc:
            raise RequestError.invalid_request({"message": str(exc)}) from None
        return DeleteSessionResponse()

    async def aclose(self) -> None:
        while self._sessions:
            _, live = self._sessions.popitem()
            await self._close(live)

    # -- turns -----------------------------------------------------------------

    async def set_session_mode(
        self, session_id: str, mode_id: str, **_: Any
    ) -> SetSessionModeResponse:
        live = self._live(session_id)
        if not self._set_mode(live, mode_id):
            raise RequestError.invalid_params({"message": f"mode not available: {mode_id}"})
        # The client tracks the mode in the `mode` config option too.
        await self._send(live.id, mapping.config_update(self._options(live)))
        return SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **_: Any
    ) -> SetSessionConfigOptionResponse:
        live = self._live(session_id)
        if config_id == mapping.MODE_OPTION:
            # Like session/set_mode, a mode switch is allowed mid-turn.
            if not isinstance(value, str) or not self._set_mode(live, value):
                raise RequestError.invalid_params({"message": f"mode not available: {value}"})
            return SetSessionConfigOptionResponse(config_options=self._options(live))
        if live.turn is not None and not live.turn.done():
            raise RequestError.invalid_request({"message": "a turn is running"})
        if config_id == mapping.MODEL_OPTION and isinstance(value, str):
            catalog = await self._load_catalog()
            try:
                model = catalog.get(value).id
            except ModelNotFoundError, AmbiguousModelError:
                raise RequestError.invalid_params({"message": f"unknown model: {value}"}) from None
            live.config.llm.model = model
            live.runner.model = model
            live.store.set_model(live.session, model)
            if live.config.llm.thinking not in thinking_levels(model, catalog):
                live.config.llm.thinking = "auto"
        elif config_id == mapping.THINKING_OPTION and value in ALL_LEVELS:
            live.config.llm.thinking = value
        else:
            raise RequestError.invalid_params(
                {"message": f"invalid config option: {config_id}={value!r}"}
            )
        await self._send_usage(live)
        return SetSessionConfigOptionResponse(config_options=self._options(live))

    async def prompt(self, prompt: list[Any], session_id: str, **_: Any) -> PromptResponse:
        live = self._live(session_id)
        if live.turn is not None and not live.turn.done():
            raise RequestError.invalid_request({"message": "a turn is already running"})
        await self._refresh_commands(live)
        content = mapping.prompt_content(prompt)
        if isinstance(content, str) and (command := mapping.parse_command(content)):
            name, args = command
            if name in _BUILTIN_NAMES:
                await self._run_command(live, name, args)
                return PromptResponse(stop_reason="end_turn")
            skill = live.runtime.skills.get(name)
            if skill is not None:
                content = skill.body if not args else f"{skill.body}\n\n{args}"
        if not isinstance(content, str):
            error = self._image_error(live)
            if error is not None:
                await self._send(live.id, mapping.agent_text(error))
                return PromptResponse(stop_reason="refusal")
        text = describe_content(content)
        hooks = live.runtime.hooks
        if hooks is not None:
            verdict = await hooks.fire(USER_PROMPT_SUBMIT, prompt=text)
            if verdict.verdict == "deny":
                reason = verdict.reason or "UserPromptSubmit hook"
                await self._send(live.id, mapping.agent_text(f"prompt blocked by hook: {reason}"))
                return PromptResponse(stop_reason="refusal")

        live.store.append_message(live.session, {"role": "user", "content": content})
        if live.session.auto_title and live.title_task is None:
            live.title_task = asyncio.create_task(self._auto_title(live, text))
        refresh_system_prompt(live.runtime)
        history: list[ChatMessage] = [{"role": "system", "content": live.runtime.system_prompt}]
        history += live.store.load_for_model(live.session)
        live.calls.clear()

        async def on_event(event: AgentEvent) -> None:
            await self._on_event(live, event)

        live.turn = asyncio.create_task(live.runner.run(history, on_event=on_event))
        try:
            result = await live.turn
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return PromptResponse(stop_reason="cancelled")
        except ProviderError:
            return PromptResponse(stop_reason="end_turn")  # reported through the Error event
        finally:
            live.turn = None
            with suppress(Exception):
                await self._end_compaction(live, error="compaction did not finish")
                await self._send_usage(live)
        return PromptResponse(stop_reason=mapping.stop_reason(result.stop_reason))

    async def cancel(self, session_id: str, **_: Any) -> None:
        live = self._sessions.get(session_id)
        if live is not None and live.turn is not None:
            live.turn.cancel()

    # -- internals -------------------------------------------------------------

    def _live(self, session_id: str) -> _LiveSession:
        live = self._sessions.get(session_id)
        if live is None:
            raise RequestError.invalid_params({"message": f"session not open: {session_id}"})
        return live

    def _allowed_modes(self) -> set[str]:
        # A read-only start (--safe or config) is the operator's ceiling: clients cannot widen it.
        return {"readonly"} if self._mode == "readonly" else set(_MODE_IDS)

    def _modes(self, live: _LiveSession) -> SessionModeState:
        allowed = self._allowed_modes()
        return SessionModeState(
            current_mode_id=live.mode, available_modes=[m for m in MODES if m.id in allowed]
        )

    def _options(self, live: _LiveSession) -> list[Any]:
        catalog = self._catalog or Catalog.default()
        hidden = live.config.ui.hidden_models
        models = [
            (m.id, m.name)
            for m in catalog.all()
            if not any(m.id == h or m.id.startswith(h) for h in hidden)
        ]
        allowed = self._allowed_modes()
        modes = [(m.id, m.name, m.description) for m in MODES if m.id in allowed]
        return mapping.config_options(
            live.mode,
            modes,
            live.runner.model,
            models,
            live.config.llm.thinking,
            thinking_levels(live.runner.model, catalog),
        )

    def _commands(self, live: _LiveSession) -> list[tuple[str, str, str | None]]:
        # Every skill is a command, as in Claude Code: clients install plain skills.
        skills = [
            (skill.name, skill.cmd_info or skill.description, "arguments")
            for skill in live.runtime.skills.list()
            if skill.name not in _BUILTIN_NAMES and COMMAND_SLUG.fullmatch(skill.name)
        ]
        return BUILTIN_COMMANDS + sorted(skills)

    async def _refresh_commands(self, live: _LiveSession) -> None:
        """Reload skills from disk; tell the client when the command list changed."""
        live.runtime.skills = load_skills(live.cwd)
        commands = self._commands(live)
        if commands != live.commands:
            live.commands = commands
            await self._send(live.id, mapping.commands_update(commands))

    def _after_open(self, live: _LiveSession) -> None:
        # Sent once the open reply is out, so the client knows the session id.
        async def announce() -> None:
            await self._refresh_commands(live)
            await self._send_usage(live)

        task = asyncio.get_running_loop().create_task(announce())
        task.add_done_callback(_log_task_error)

    def _window(self, live: _LiveSession) -> int:
        try:
            return (self._catalog or Catalog.default()).get(live.runner.model).context_window
        except ModelNotFoundError, AmbiguousModelError:
            return live.config.agent.context_window

    async def _send_usage(self, live: _LiveSession) -> None:
        usage = live.usage
        cost = None if usage.incomplete else usage.cost
        await self._send(live.id, mapping.usage_update(usage.context, self._window(live), cost))

    async def _start_compaction(self, live: _LiveSession, trigger: str, before: int) -> None:
        call_id = f"compaction-{uuid.uuid4().hex[:12]}"
        live.compaction = (call_id, trigger, before)
        await self._send(live.id, mapping.compaction_start(call_id, trigger, before))

    async def _end_compaction(self, live: _LiveSession, error: str | None = None) -> None:
        if live.compaction is None:
            return
        call_id, trigger, before = live.compaction
        live.compaction = None
        await self._send(live.id, mapping.compaction_done(call_id, trigger, before, error))
        live.usage = _Usage.of(live.store, live.session)

    def _watch_workers(self, live: _LiveSession) -> None:
        manager = live.runtime.ctx.extras.get(WORKER_EXTRA)
        if manager is None:
            return

        async def progress(worker: Any) -> None:
            first = worker.id not in live.worker_usage
            seen = live.worker_usage.get(worker.id, (0, 0, 0.0))
            totals = worker.usage_totals
            live.worker_usage[worker.id] = (
                totals.input_tokens,
                totals.output_tokens,
                totals.cost_usd,
            )
            live.usage.input += totals.input_tokens - seen[0]
            live.usage.output += totals.output_tokens - seen[1]
            live.usage.cost += totals.cost_usd - seen[2]
            live.usage.incomplete |= worker.usage_incomplete
            result = worker.result.final_text if worker.result is not None else None
            await self._send(live.id, mapping.worker_card(worker, first=first, result_text=result))

        manager.progress = progress

    def _image_error(self, live: _LiveSession) -> str | None:
        try:
            info = (self._catalog or Catalog.default()).get(live.runner.model)
        except ModelNotFoundError, AmbiguousModelError:
            return None  # unknown model: let the provider decide
        if "image" in info.modalities.input:
            return None
        return f"model {info.id} does not support image input; switch model or drop the image"

    async def _auto_title(self, live: _LiveSession, text: str) -> None:
        try:
            title = await generate_title(live.client, live.runner.model, text)
            if title is None or not live.session.auto_title:
                return
            live.session.auto_title = False
            live.store.rename(live.session, unique_name(title, live.store))
            await self._send(
                live.id,
                mapping.title_update(live.session.name, _updated_at(live.store, live.session.meta)),
            )
        finally:
            live.title_task = None

    async def _run_command(self, live: _LiveSession, name: str, args: str = "") -> None:
        if name == "status":
            await self._send(live.id, mapping.agent_text(self._status_text(live)))
            return
        if name == "mode":
            await self._send(live.id, mapping.agent_text(await self._mode_command(live, args)))
            return
        messages = live.store.visible_messages(live.session)
        if len(messages) <= COMPACT_KEEP_TAIL:
            await self._send(live.id, mapping.agent_text("not enough history to compact"))
            return
        await self._start_compaction(live, "manual", live.usage.context)
        summary = await compact_session(
            live.client,
            live.store,
            live.session,
            live.runner.model,
            hooks=live.runtime.hooks,
            config=live.config,
            catalog=self._catalog,
            ctx=live.runtime.ctx,
        )
        if summary is None:
            error = "compaction failed: no safe coverage, invalid summary, or sources changed"
            await self._end_compaction(live, error=error)
            await self._send(live.id, mapping.agent_text(error))
        else:
            await self._end_compaction(live)
            text = f"compacted {len(messages) - COMPACT_KEEP_TAIL} messages"
            await self._send(live.id, mapping.agent_text(text))
        await self._send_usage(live)

    async def _mode_command(self, live: _LiveSession, args: str) -> str:
        if not args:
            return f"mode: {live.mode} (available: {', '.join(sorted(self._allowed_modes()))})"
        if not self._set_mode(live, args):
            return f"mode not available: {args}"
        await self._send(live.id, mapping.mode_update(live.mode))
        await self._send(live.id, mapping.config_update(self._options(live)))
        return f"mode: {live.mode}"

    def _set_mode(self, live: _LiveSession, mode_id: str) -> bool:
        mode = _MODE_IDS.get(mode_id)
        if mode is None or mode not in self._allowed_modes():
            return False
        live.mode = mode
        self._apply_mode(live)
        return True

    def _status_text(self, live: _LiveSession) -> str:
        stats = session_stats(live.store, live.session)
        groups, total, attachments = context_breakdown(
            runtime_prompt_sections(live.runtime),
            live.runtime.registry.openai_tool_specs(),
            live.store.load_for_model(live.session),
            stats.context_tokens,
        )
        return render_status(
            groups,
            total,
            self._window(live),
            measured=stats.context_tokens > 0,
            attachments=attachments,
            pending=0,
            usage=(stats.input_tokens, stats.output_tokens, stats.cost_usd, stats.usage_incomplete),
            cost_scope="session",
            cached=(stats.conversation_cached_tokens, stats.conversation_input_tokens),
        )

    async def _load_catalog(self) -> Catalog:
        if self._catalog is None:
            catalog = None
            if self._catalog_loader is not None:
                try:
                    catalog = await self._catalog_loader(self._config)
                except Exception as exc:
                    log.warning("acp: model catalog unavailable: %s", exc)
            self._catalog = catalog or Catalog.default()
        return self._catalog

    def _session_config(self, mcp_servers: list[Any] | None) -> Config:
        # A copy per session: model and thinking picks must not leak across sessions.
        config = self._config.model_copy(deep=True)
        for server in mcp_servers or []:
            entry = mapping.mcp_server_config(server)
            if entry is None:
                log.warning("acp: unsupported MCP server type for %r, skipped", server.name)
            elif server.name in config.mcp.servers:
                log.warning("acp: MCP server %r already configured, keeping config", server.name)
            else:
                config.mcp.servers[server.name] = entry
        return config

    async def _open(
        self,
        store: SessionStore,
        session: Session,
        cwd: Path,
        mcp_servers: list[Any] | None = None,
    ) -> _LiveSession:
        try:
            lock = store.acquire_lock(session)
        except SessionInUseError as exc:
            raise RequestError.invalid_request({"message": str(exc)}) from None
        try:
            catalog = await self._load_catalog()
            config = self._session_config(mcp_servers)
            saved = session.switched_model
            if saved and not self._model_pinned and _known_model(catalog, saved):
                config.llm.model = saved
            runtime = build_runtime(
                config,
                cwd,
                session=session,
                store=store,
                read_only=self._read_only,
                allowed_tools=self._allowed_tools,
                agent_name=session.meta.agent or "build",
                catalog=catalog,
            )
            client = self._provider_factory(self._config)
        except BaseException:
            if lock is not None:
                lock.release()
            raise
        runner = AgentRunner(
            client,
            runtime.registry,
            runtime.ctx,
            session=session,
            store=store,
            catalog=catalog,
            refresh_prompt=lambda: refresh_system_prompt(runtime),
        )
        live = _LiveSession(session, store, lock, runtime, runner, client, cwd, self._mode)

        async def approve(
            name: str, args: dict[str, Any], reason: str, **_: Any
        ) -> ApprovalDecision:
            return await self._request_approval(live, name, args, reason)

        async def ask(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return await self._ask_questions(live, questions)

        runtime.ctx.approval_callback = approve
        runtime.ctx.question_callback = ask
        live.usage = _Usage.of(store, session)
        self._watch_workers(live)
        self._sessions[live.id] = live
        try:
            if self._attach_mcp:
                from lecode.extras.mcp_client import attach_mcp

                await attach_mcp(
                    runtime.registry, runtime.ctx, notify=lambda text: log.info("%s", text)
                )
            if runtime.hooks is not None:
                await runtime.hooks.fire(SESSION_START)
        except BaseException:
            self._sessions.pop(live.id, None)
            with suppress(Exception):
                await self._close(live, fire_end=False)
            raise
        return live

    def _apply_mode(self, live: _LiveSession) -> None:
        ctx = live.runtime.ctx
        checker = PermissionChecker(
            self._config,
            session_perms=ctx.session_perms,
            mode=live.mode,
            cwd=live.cwd,
            read_only=self._read_only,
        )
        agent = live.runtime.agents.get(live.runtime.agent_name or "build")
        if agent is not None and agent.overlay is not None:
            checker = checker.for_agent(agent.overlay)
        ctx.permission_checker = checker

    async def _close(self, live: _LiveSession, *, fire_end: bool = True) -> None:
        if live.title_task is not None:
            live.title_task.cancel()
            with suppress(BaseException):
                await live.title_task
        if live.turn is not None:
            live.turn.cancel()
            with suppress(BaseException):
                await live.turn
        ctx = live.runtime.ctx
        try:
            if fire_end and live.runtime.hooks is not None:
                await live.runtime.hooks.fire(SESSION_END)
            from lecode.extras.mcp_client import MCP_EXTRA

            for key in (MCP_EXTRA, BACKGROUND_EXTRA, WORKER_EXTRA):
                manager = ctx.extras.get(key)
                if manager is not None:
                    await manager.shutdown()
            aclose = getattr(live.client, "aclose", None)
            if aclose is not None:
                await aclose()
        finally:
            live.runtime.close()
            if live.lock is not None:
                live.lock.release()

    async def _send(self, session_id: str, update: Any) -> None:
        if self._conn is not None:
            await self._conn.session_update(session_id=session_id, update=update)

    async def _on_event(self, live: _LiveSession, event: AgentEvent) -> None:
        match event:
            case Token(text=text):
                await self._send(live.id, mapping.agent_text(text))
            case Reasoning(text=text):
                await self._send(live.id, mapping.agent_thought(text))
            case ToolCall():
                live.calls[event.id] = event
                await self._send(live.id, mapping.tool_call_start(event, live.cwd))
            case ToolResult():
                await self._send(live.id, mapping.tool_call_done(event))
                if event.name == "todo_write" and not event.is_error:
                    await self._send(live.id, mapping.plan_update(live.runtime.ctx.todos))
            case Error(message=message):
                await self._send(live.id, mapping.agent_text(f"\n\nerror: {message}\n"))
            case Retrying(attempt=attempt, error=error):
                await self._send(live.id, mapping.agent_thought(f"retry {attempt}: {error}\n"))
            case LlmResponse():
                live.usage.input += event.input_tokens
                live.usage.output += event.output_tokens
                live.usage.cost += event.cost_usd
                live.usage.incomplete |= event.usage_incomplete or not event.cost_usd_known
                if event.completed and event.input_tokens_known:
                    live.usage.context = event.input_tokens
            case CompactionStarted(context_tokens=tokens):
                await self._start_compaction(live, "auto", tokens)
            case CompactionFinished():
                await self._end_compaction(live)

    async def _request_approval(
        self, live: _LiveSession, name: str, args: dict[str, Any], reason: str
    ) -> ApprovalDecision:
        if self._conn is None:
            return mapping.approval_decision(None, name, args)
        title = mapping.tool_title(name, args)
        tool_call = ToolCallUpdate(
            tool_call_id=live.find_call(name, args) or f"approval-{uuid.uuid4().hex[:12]}",
            title=f"{title} ({reason})" if reason else title,
            kind=mapping.tool_kind(name),
            status="pending",
            raw_input=args,
        )
        response = await self._conn.request_permission(
            session_id=live.id, tool_call=tool_call, options=mapping.APPROVAL_OPTIONS
        )
        outcome = response.outcome
        option = outcome.option_id if isinstance(outcome, AllowedOutcome) else None
        return mapping.approval_decision(option, name, args)

    async def _ask_questions(
        self, live: _LiveSession, questions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        call_id = live.find_call("ask_user") or f"question-{uuid.uuid4().hex[:12]}"
        results: list[dict[str, Any]] = []
        for question in questions:
            option = None
            if self._conn is not None:
                header = question.get("header")
                response = await self._conn.request_permission(
                    session_id=live.id,
                    tool_call=ToolCallUpdate(
                        tool_call_id=call_id,
                        title=f"{header}: {question['question']}"
                        if header
                        else question["question"],
                        kind="other",
                        status="pending",
                    ),
                    options=mapping.question_options(question),
                )
                if isinstance(response.outcome, AllowedOutcome):
                    option = response.outcome.option_id
            results.append(mapping.question_answer(question, option))
        return results


# -- stdio ---------------------------------------------------------------------


class _WritePipeProtocol(FlowControlMixin):
    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        super().__init__(loop=loop)
        self._closed: asyncio.Future[None] = loop.create_future()

    def connection_lost(self, exc: Exception | None) -> None:
        super().connection_lost(exc)
        if not self._closed.done():
            self._closed.set_result(None)

    def _get_close_waiter(self, stream: asyncio.StreamWriter) -> asyncio.Future[None]:
        return self._closed


async def _protocol_streams() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Move the protocol onto private fds; fd 0 becomes /dev/null and fd 1 stderr.

    Stray prints, logging and child processes can then never corrupt the
    JSON-RPC stream or swallow client messages.
    """
    proto_in, proto_out = os.dup(0), os.dup(1)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=STREAM_LIMIT)
    await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(proto_in, "rb", buffering=0)
    )
    protocol = _WritePipeProtocol()
    transport, _ = await loop.connect_write_pipe(
        lambda: protocol, os.fdopen(proto_out, "wb", buffering=0)
    )
    return reader, asyncio.StreamWriter(transport, protocol, None, loop)


def _known_model(catalog: Catalog, model: str) -> bool:
    # An empty fallback catalog knows nothing: trust the saved id then.
    if not catalog.all():
        return True
    try:
        catalog.get(model)
    except ModelNotFoundError, AmbiguousModelError:
        return False
    return True


def _log_task_error(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and task.exception() is not None:
        log.warning("acp: session update failed: %s", task.exception())


def _updated_at(store: SessionStore, meta: Any) -> str:
    # Sessions are append-only, so the file's mtime is the last activity.
    try:
        mtime = (store.sessions_dir / f"{meta.id}.jsonl").stat().st_mtime
    except OSError:
        return meta.created_at
    return datetime.fromtimestamp(mtime, UTC).isoformat()


async def serve(agent: LecodeAcpAgent) -> None:
    reader, writer = await _protocol_streams()
    try:
        # The SDK's Agent protocol lists every optional method; unimplemented
        # ones are answered with method_not_found by its router.
        await run_agent(cast(Agent, agent), writer, reader)
    finally:
        await agent.aclose()
