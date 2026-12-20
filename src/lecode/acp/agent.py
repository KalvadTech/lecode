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
    SessionInfo,
    SessionListCapabilities,
    SessionMode,
    SessionModeState,
    SetSessionModeResponse,
    ToolCallUpdate,
)

from lecode import __version__
from lecode.acp import mapping
from lecode.agent.builder import Runtime, build_runtime, refresh_system_prompt
from lecode.agent.runner import (
    AgentEvent,
    AgentRunner,
    CompactionStarted,
    Error,
    Reasoning,
    Retrying,
    Token,
    ToolCall,
    ToolResult,
)
from lecode.config.models import Config, PermissionMode
from lecode.extras.background import BACKGROUND_EXTRA
from lecode.extras.workers import WORKER_EXTRA
from lecode.hooks import SESSION_END, SESSION_START, USER_PROMPT_SUBMIT
from lecode.permission.checker import ApprovalDecision, PermissionChecker
from lecode.providers import ProviderError
from lecode.providers.catalog import Catalog
from lecode.providers.types import ChatMessage
from lecode.session.naming import auto_name
from lecode.session.storage import (
    Session,
    SessionInUseError,
    SessionLock,
    SessionNotFoundError,
    SessionStore,
)

log = logging.getLogger(__name__)

#: Large enough for embedded file context in prompts (the SDK default).
STREAM_LIMIT = 50 * 1024 * 1024

MODES = [
    SessionMode(id="yolo", name="Full access", description="Every tool call is allowed."),
    SessionMode(id="readonly", name="Read only", description="Writes and commands are denied."),
]

_MODE_IDS: dict[str, PermissionMode] = {"yolo": "yolo", "readonly": "readonly"}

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
    ) -> None:
        self._config = config
        self._provider_factory = provider_factory
        self._catalog_loader = catalog_loader
        self._mode: PermissionMode = mode or config.permissions.mode
        self._read_only = mode == "readonly"
        self._allowed_tools = allowed_tools
        self._attach_mcp = attach_mcp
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
                prompt_capabilities=PromptCapabilities(embedded_context=True),
                mcp_capabilities=McpCapabilities(http=True, sse=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(), close=SessionCloseCapabilities()
                ),
            ),
            agent_info=Implementation(name="lecode", title="lecode", version=__version__),
        )

    async def new_session(
        self, cwd: str, mcp_servers: list[Any] | None = None, **_: Any
    ) -> NewSessionResponse:
        store = SessionStore()
        session = store.create(auto_name(store), cwd, model=self._config.llm.model)
        live = await self._open(store, session, Path(cwd), mcp_servers)
        return NewSessionResponse(session_id=live.id, modes=self._modes(live))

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
        return LoadSessionResponse(modes=self._modes(live))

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

    async def aclose(self) -> None:
        while self._sessions:
            _, live = self._sessions.popitem()
            await self._close(live)

    # -- turns -----------------------------------------------------------------

    async def set_session_mode(
        self, session_id: str, mode_id: str, **_: Any
    ) -> SetSessionModeResponse:
        live = self._live(session_id)
        mode = _MODE_IDS.get(mode_id)
        if mode is None or mode not in self._allowed_modes():
            raise RequestError.invalid_params({"message": f"mode not available: {mode_id}"})
        live.mode = mode
        self._apply_mode(live)
        return SetSessionModeResponse()

    async def prompt(self, prompt: list[Any], session_id: str, **_: Any) -> PromptResponse:
        live = self._live(session_id)
        if live.turn is not None and not live.turn.done():
            raise RequestError.invalid_request({"message": "a turn is already running"})
        text = mapping.prompt_text(prompt)
        hooks = live.runtime.hooks
        if hooks is not None:
            verdict = await hooks.fire(USER_PROMPT_SUBMIT, prompt=text)
            if verdict.verdict == "deny":
                reason = verdict.reason or "UserPromptSubmit hook"
                await self._send(live.id, mapping.agent_text(f"prompt blocked by hook: {reason}"))
                return PromptResponse(stop_reason="refusal")

        live.store.append_message(live.session, {"role": "user", "content": text})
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
        if not mcp_servers:
            return self._config
        config = self._config.model_copy(deep=True)
        for server in mcp_servers:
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
            runtime = build_runtime(
                self._session_config(mcp_servers),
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
            case CompactionStarted():
                await self._send(live.id, mapping.agent_thought("compacting context\n"))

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
