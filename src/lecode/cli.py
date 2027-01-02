"""lecode command-line interface.

Scope: the startup dependency check (fd / rg / rtk), headless
mode (``-p/--prompt``: auto-approved tools, auto-named session, final
response on stdout, token/cost summary on stderr, exit codes 0 done /
1 error / 2 startup / 3 max turns / 4-9 provider failures / 10 context overflow /
11 cost / 12 timeout), and the interactive TUI (default when
no ``-p`` is given): session on disk immediately (timestamp-named, AI-titled
from the first message, or ``--name``), then chat, with ``-r/--resume`` and
``-c/--continue`` reopening existing sessions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import sys
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack, nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn

import typer
from typer.core import TyperGroup, TyperOption

from lecode import __version__
from lecode.agent.builder import build_runtime, refresh_system_prompt
from lecode.agent.runner import AgentRunner, RunResult, UsageTotals
from lecode.agent.tools.base import ToolContext
from lecode.auth import AuthError, resolve_api_key
from lecode.config.loader import (
    NO_PROJECT_CONFIG_ENV_VAR,
    config_dir,
    find_config_file,
    load_config,
)
from lecode.config.models import AuthPolicy, Config, ThinkingLevel
from lecode.context.skills import SkillRegistry, load_skills
from lecode.deps import find_missing_binaries, format_missing_error
from lecode.extras import herdr
from lecode.extras.background import BACKGROUND_EXTRA
from lecode.extras.chain import ChainResult, run_chain
from lecode.extras.loop_mode import (
    DEFAULT_MAX_ITERATIONS,
    LoopResult,
    loop_session_name,
    run_plan_loop,
)
from lecode.extras.status_signals import START, STOP, StatusEmitter
from lecode.extras.workers import WORKER_EXTRA
from lecode.extras.worktree import WorktreeError, WorktreeInfo, WorktreeManager
from lecode.hooks import (
    EVENTS,
    INTERRUPT,
    SESSION_END,
    SESSION_START,
    USER_PROMPT_SUBMIT,
    HookDispatcher,
    MergedVerdict,
    build_envelope,
    dispatch_event,
    dispatcher_from_config,
)
from lecode.hooks import STOP as HOOK_STOP
from lecode.logfile import init_log_file
from lecode.memory.store import resolve_project_root
from lecode.providers import ProviderError, build_client, resolve_provider
from lecode.providers.budget import BudgetedProvider
from lecode.providers.catalog import Catalog
from lecode.providers.live import LoadedCatalog, load_catalog
from lecode.providers.openai_compat import ChatClient
from lecode.providers.types import ChatMessage
from lecode.session.naming import auto_name, unique_name, validate_name
from lecode.session.stats import session_stats
from lecode.session.storage import (
    AmbiguousSessionError,
    Session,
    SessionInUseError,
    SessionNotFoundError,
    SessionStore,
)
from lecode.telemetry import init_telemetry, shutdown_telemetry

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp

#: Exit codes (headless mode uses the same taxonomy).
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_STARTUP = 2
EXIT_MAX_TURNS = 3
EXIT_AUTHENTICATION = 4
EXIT_BUDGET = 5
EXIT_MODEL_NOT_FOUND = 6
EXIT_RATE_LIMIT = 7
EXIT_UPSTREAM = 8
EXIT_STREAM = 9
EXIT_CONTEXT_OVERFLOW = 10
EXIT_COST_LIMIT = 11
EXIT_TIMEOUT = 12


def _provider_exit_code(error: ProviderError) -> int:
    return {
        "authentication": EXIT_AUTHENTICATION,
        "budget": EXIT_BUDGET,
        "model_not_found": EXIT_MODEL_NOT_FOUND,
        "rate_limit": EXIT_RATE_LIMIT,
        "upstream": EXIT_UPSTREAM,
        "stream": EXIT_STREAM,
    }.get(error.category or "", EXIT_ERROR)


class HeadlessTimeoutError(TimeoutError):
    """The active headless execution deadline expired."""


def _positive_limit(value: float | None) -> float | None:
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise typer.BadParameter("must be a finite number greater than zero")
    return value


#: Value produced when ``-p/--prompt`` is given without an argument: read stdin.
_STDIN_MARKER = ""

#: Value produced when ``-r/--resume`` is given without an argument: pick from
#: the current folder's sessions.
_PICK_MARKER = ""


@dataclass
class _RunOutput:
    """Collect the noninteractive outcome; emit only the public JSON fields."""

    model: str | None = None
    final_text: str = ""
    stop_reason: str = "startup_error"
    turns: int | None = None
    usage_incomplete: bool = False
    invalid_cost: bool = False
    store: SessionStore | None = None
    session: Session | None = None
    catalog: Catalog | None = None
    ctx: ToolContext | None = None

    def record(self, result: RunResult) -> None:
        self.final_text = result.final_text
        self.turns = (self.turns or 0) + result.turns
        self.usage_incomplete |= result.usage_totals.usage_incomplete
        self.invalid_cost |= not math.isfinite(result.usage_totals.cost_usd)

    def emit(self) -> None:
        payload = {
            "final_text": self.final_text,
            "stop_reason": self.stop_reason,
            "turns": self.turns,
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
            "model": self.model,
            "usage_incomplete": True,
        }
        if self.store is not None and self.session is not None:
            try:
                stats = session_stats(self.store, self.session, self.catalog)
            except OSError:
                typer.echo("error: cannot read recorded run usage", err=True)
            else:
                failed = self.stop_reason in {"error", "interrupted", "startup_error", "timeout"}
                payload["turns"] = max(self.turns or 0, stats.completed_turns)
                no_calls = not failed and not payload["turns"] and not stats.usage_incomplete
                for key in ("input_tokens", "output_tokens", "cost_usd"):
                    if no_calls or getattr(stats, f"{key}_known"):
                        payload[key] = getattr(stats, key)
                if self.invalid_cost or not math.isfinite(stats.cost_usd):
                    payload["cost_usd"] = None
                payload["usage_incomplete"] = (
                    failed
                    or bool(self.ctx and self.ctx.extras.get("usage_incomplete"))
                    or self.usage_incomplete
                    or self.invalid_cost
                    or stats.usage_incomplete
                    or not math.isfinite(stats.cost_usd)
                    or any(
                        payload[key] is None
                        for key in ("input_tokens", "output_tokens", "cost_usd")
                    )
                )
        typer.echo(json.dumps(payload, ensure_ascii=False, allow_nan=False))


class _OptionalValueOption(TyperOption):
    """Option whose value is optional: a bare flag yields ``self.marker``.

    The vendored click parser has no optional-value options, so the value
    lookup is made tolerant: when no argument (or another flag) follows, the
    option yields the marker instead of raising.
    """

    marker: str = ""

    def add_to_parser(self, parser: Any, ctx: Any) -> None:
        super().add_to_parser(parser, ctx)
        original = parser._get_value_from_state

        def tolerant_get_value(option_name: str, option: Any, state: Any) -> Any:
            if option.obj is self and (not state.rargs or state.rargs[0].startswith(("-",))):
                return self.marker
            return original(option_name, option, state)

        parser._get_value_from_state = tolerant_get_value


class _PromptOption(_OptionalValueOption):
    """``-p/--prompt``: a bare flag reads stdin."""

    marker = _STDIN_MARKER


class _ResumeOption(_OptionalValueOption):
    """``-r/--resume``: a bare flag opens the folder's session picker."""

    marker = _PICK_MARKER


class _LeCodeGroup(TyperGroup):
    """Swaps ``--prompt``/``--resume`` for the optional-value variants."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for param in self.params:
            if param.name == "prompt":
                param.__class__ = _PromptOption
            elif param.name == "resume":
                param.__class__ = _ResumeOption


app = typer.Typer(
    name="lecode",
    help="A minimalist terminal AI coding agent.",
    add_completion=False,
    no_args_is_help=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"lecode {__version__}")
        raise typer.Exit(EXIT_OK)


def check_dependencies() -> None:
    """Abort startup (exit code 2) if fd/rg/rtk are missing from PATH."""
    missing = find_missing_binaries()
    if missing:
        typer.echo(format_missing_error(missing), err=True)
        raise typer.Exit(EXIT_STARTUP)


def build_provider(config: Config, api_key: str | None = None) -> ChatClient:
    """Resolve provider + API key from config, then build the streaming client.

    Kept as a separate function so tests can substitute a fake provider.
    """
    spec = resolve_provider(config)
    key = resolve_api_key(spec.name, config, cli_key=api_key)
    return build_client(spec, key)


def fetch_catalog(config: Config, api_key: str | None = None) -> LoadedCatalog:
    """Fetch the live model catalog (empty on failure); never raises.

    Uses a short-lived client on its own event loop: the session client's
    connection pool must stay on the loop that runs the session, or closing
    pooled connections later explodes with "Event loop is closed".
    """

    async def _fetch() -> LoadedCatalog:
        client = build_provider(config, api_key=api_key)
        try:
            return await load_catalog(client)
        finally:
            await _aclose(client)

    try:
        return asyncio.run(_fetch())
    except AuthError, ValueError:  # same build errors the caller already handles
        return LoadedCatalog(Catalog.default(), "empty")


async def _run_with_mcp(
    runtime: Any,
    provider: Any,
    runner: AgentRunner,
    messages: list[ChatMessage],
    *,
    timeout: float | None = None,
) -> RunResult:
    """Headless run with MCP servers attached (tools registered, shut down after)."""
    from lecode.extras.mcp_client import MCP_EXTRA, attach_mcp

    async def _notify(text: str) -> None:
        print(text, file=sys.stderr)

    async def shutdown_extra(key: str) -> None:
        manager = runtime.ctx.extras.get(key)
        if manager is not None:
            await manager.shutdown()

    # Teardown remains outside the deadline, even if MCP attachment is cancelled.
    async with AsyncExitStack() as cleanup:
        cleanup.callback(runtime.close)
        for key in (MCP_EXTRA, BACKGROUND_EXTRA):
            cleanup.push_async_callback(shutdown_extra, key)
        cleanup.push_async_callback(_aclose, provider)
        cleanup.push_async_callback(shutdown_extra, WORKER_EXTRA)
        try:
            async with asyncio.timeout(timeout) as deadline:
                if isinstance(provider, BudgetedProvider):
                    provider.check(runner.model)
                await attach_mcp(runtime.registry, runtime.ctx, notify=_notify)
                return await runner.run(messages)
        except TimeoutError as exc:
            if deadline.expired():
                raise HeadlessTimeoutError("execution timeout reached") from exc
            raise


async def _aclose(provider: Any) -> None:
    aclose = getattr(provider, "aclose", None)
    if aclose is not None:
        await aclose()


def _fire_cli_hook(
    dispatcher: HookDispatcher | None, event: str, **payload: Any
) -> MergedVerdict | None:
    """Fire a lifecycle hook from sync CLI code; ``None`` when nothing ran.

    Needs its own event loop (the CLI entry points are sync between
    ``asyncio.run`` calls). Only ``UserPromptSubmit``'s verdict is enforced;
    everything else is observational.
    """
    if dispatcher is None or not dispatcher.handlers.get(event):
        return None
    return asyncio.run(dispatcher.fire(event, **payload))


def _apply_cli_overrides(
    config: Config,
    *,
    model: str | None,
    thinking: ThinkingLevel | None,
    headers: dict[str, str] | None,
    provider: str | None,
    base_url: str | None,
    auth_policy: AuthPolicy | None,
    tls_verify: bool,
    max_turns: int | None,
) -> None:
    """CLI flag overrides apply on top of the merged config."""
    if model:
        config.llm.model = model
    if thinking is not None:
        config.llm.thinking = thinking
    if headers:
        config.llm._cli_headers = dict(headers)
    if provider:
        config.llm.provider = provider
    if base_url:
        config.llm.base_url = base_url
    if auth_policy:
        config.llm.auth_policy = auth_policy
    if not tls_verify:
        config.llm.tls_verify = False
    if max_turns is not None:
        config.agent.max_turns = max_turns


def _parse_headers(values: list[str] | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    for header in values or []:
        name, separator, value = header.partition(":")
        name = name.strip(" \t")
        if (
            not separator
            or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name)
            or not re.fullmatch(r"[\t\x20-\x7e]*", value)
        ):
            raise typer.BadParameter(
                "Expected 'Name: value' with a valid HTTP name and ASCII value without controls.",
                param_hint="--header",
            )
        headers[name.lower()] = value.strip(" \t")
    return headers


def _tool_filter(allowed_tools: str | None) -> list[str] | None:
    if not allowed_tools:
        return None
    return [name.strip() for name in allowed_tools.split(",") if name.strip()]


def _prompt_with_skills(prompt: str, names: list[str], registry: SkillRegistry) -> str:
    bodies = []
    for name in dict.fromkeys(names):
        skill = registry.get(name)
        if skill is None:
            available = ", ".join(item.name for item in registry.list()) or "none"
            raise ValueError(f"unknown skill '{name}' (available: {available})")
        bodies.append(skill.body)
    return "\n\n".join([*bodies, prompt])


def _init_telemetry(config: Config) -> None:
    """Start Sentry/OTel if configured; problems degrade to warnings."""
    for warning in init_telemetry(config.telemetry, version=__version__):
        typer.echo(f"warning: {warning}", err=True)


async def _create_worktree(cwd: Path, name: str) -> tuple[WorktreeManager, WorktreeInfo]:
    """Create the ``--worktree`` isolation; the session then runs inside it."""
    manager = await WorktreeManager.discover(cwd)
    return manager, await manager.create(name)


def _worktree_exit_note(info: WorktreeInfo) -> str:
    return (
        f"worktree kept at {info.path} (branch {info.branch}) — "
        f"merge with /wt-merge or: git merge {info.branch}"
    )


def _session_runner(
    client: Any, runtime: Any, session: Session, store: SessionStore, catalog: Catalog
) -> AgentRunner:
    """A runner bound to ``session`` that refreshes the system prompt per request."""
    return AgentRunner(
        client,
        runtime.registry,
        runtime.ctx,
        session=session,
        store=store,
        catalog=catalog,
        refresh_prompt=lambda: refresh_system_prompt(runtime),
    )


async def _shutdown_runtime(runtime: Any, client: Any) -> None:
    """Stop background tasks and workers, close the provider, then the runtime."""
    background = runtime.ctx.extras.get(BACKGROUND_EXTRA)
    if background is not None:
        await background.shutdown()
    workers = runtime.ctx.extras.get(WORKER_EXTRA)
    if workers is not None:
        await workers.shutdown()
    await _aclose(client)

    runtime.close()


def _signal_start(signals: StatusEmitter, session: Session) -> None:
    herdr.report("idle", session_id=session.id)
    signals.emit(START)
    herdr.report("working", session_id=session.id)


def _signal_end(runtime: Any, signals: StatusEmitter) -> None:
    """Fire SessionEnd, signal stop, release herdr, and flush telemetry."""
    _fire_cli_hook(runtime.hooks, SESSION_END)
    signals.emit(STOP)
    herdr.report("idle")
    herdr.release()
    shutdown_telemetry()


def _interrupted(runtime: Any, output: _RunOutput | None) -> int:
    if output is not None:
        output.stop_reason = "interrupted"
    _fire_cli_hook(runtime.hooks, INTERRUPT)
    typer.echo("error: interrupted", err=True)
    return EXIT_ERROR


def _echo_usage(usage: UsageTotals | BudgetedProvider) -> None:
    cached = (
        f" ({usage.cached_tokens / usage.input_tokens:.0%} from cache)"
        if usage.cached_tokens and usage.input_tokens
        else ""
    )
    if not usage.usage_incomplete:
        cost = f"${usage.cost_usd:.4f}"
    elif usage.cost_usd > 0:
        cost = f"at least ${usage.cost_usd:.4f} (some usage or prices are unknown)"
    else:
        cost = "unknown (the provider reported no cost and the usage or model price is missing)"
    typer.echo(
        f"tokens: {usage.input_tokens} in{cached} / {usage.output_tokens} out · cost: {cost}",
        err=True,
    )


def run_headless(
    prompt: str,
    *,
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    headers: dict[str, str] | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    auth_policy: AuthPolicy | None = None,
    tls_verify: bool = True,
    read_only: bool = False,
    allowed_tools: str | None = None,
    skills: list[str] | None = None,
    max_turns: int | None = None,
    worktree: str | None = None,
    max_cost: float | None = None,
    timeout: float | None = None,
    _output: _RunOutput | None = None,
) -> int:
    """Run one prompt headlessly; returns the process exit code."""
    try:
        _positive_limit(max_cost)
        _positive_limit(timeout)
    except typer.BadParameter as exc:
        typer.echo(f"error: {exc}", err=True)
        return EXIT_STARTUP
    config = load_config().config
    _apply_cli_overrides(
        config,
        model=model,
        thinking=thinking,
        headers=headers,
        provider=provider,
        base_url=base_url,
        auth_policy=auth_policy,
        tls_verify=tls_verify,
        max_turns=max_turns,
    )
    cwd = Path.cwd()
    skill_registry = load_skills(cwd) if skills else None
    if skill_registry is not None:
        try:
            prompt = _prompt_with_skills(prompt, skills or [], skill_registry)
        except ValueError as e:
            typer.echo(f"error: {e}", err=True)
            return EXIT_STARTUP
    _init_telemetry(config)

    if _output is not None:
        _output.model = config.llm.model

    try:
        client = build_provider(config, api_key=api_key)
    except (AuthError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        return EXIT_STARTUP

    wt_info: WorktreeInfo | None = None
    project_root = resolve_project_root(cwd)
    if worktree is not None:
        try:
            _, wt_info = asyncio.run(_create_worktree(cwd, worktree))
        except WorktreeError as e:
            typer.echo(f"error: {e}", err=True)
            return EXIT_STARTUP
        cwd = wt_info.path
    store = SessionStore()
    session = store.create(auto_name(store), cwd, model=config.llm.model)
    if _output is not None:
        _output.store, _output.session = store, session
    models = fetch_catalog(config, api_key)
    budget = BudgetedProvider(client, models.catalog, max_cost) if max_cost is not None else None
    if budget is not None:
        client = budget
    if _output is not None:
        _output.catalog = models.catalog
    runtime = build_runtime(
        config,
        cwd,
        session=session,
        store=store,
        auto_approve=True,
        read_only=read_only,
        allowed_tools=_tool_filter(allowed_tools),
        skill_registry=skill_registry,
        catalog=models.catalog,
        project_root=project_root,
        scope=wt_info.branch if wt_info is not None else None,
    )
    if _output is not None:
        _output.ctx = runtime.ctx
    runner = _session_runner(client, runtime, session, store, models.catalog)
    signals = StatusEmitter(config.signals, session=session.name)

    _fire_cli_hook(runtime.hooks, SESSION_START)
    prompt_verdict = _fire_cli_hook(runtime.hooks, USER_PROMPT_SUBMIT, prompt=prompt)
    if prompt_verdict is not None and prompt_verdict.verdict == "deny":
        if _output is not None:
            _output.stop_reason = "blocked"
        typer.echo(
            f"error: prompt blocked by hook: {prompt_verdict.reason or 'UserPromptSubmit hook'}",
            err=True,
        )
        _fire_cli_hook(runtime.hooks, SESSION_END)
        herdr.release()
        return EXIT_ERROR

    user_message: ChatMessage = {"role": "user", "content": prompt}
    store.append_message(session, user_message)
    messages: list[ChatMessage] = [
        {"role": "system", "content": runtime.system_prompt},
        user_message,
    ]
    _signal_start(signals, session)
    limit_reason = None
    result = None
    if _output is not None:
        _output.stop_reason = "error"
    try:
        result = asyncio.run(_run_with_mcp(runtime, client, runner, messages, timeout=timeout))
        if _output is not None:
            _output.record(result)
        if budget is not None and budget.error is not None:
            raise budget.error
    except HeadlessTimeoutError as e:
        limit_reason = "timeout"
        typer.echo(f"error: {e}", err=True)
        return EXIT_TIMEOUT
    except ProviderError as e:
        if budget is not None and budget.error is not None:
            limit_reason = "cost_limit"
        error = budget.error if budget is not None and limit_reason else e
        typer.echo(f"error: {error}", err=True)
        return EXIT_COST_LIMIT if limit_reason else _provider_exit_code(e)
    except KeyboardInterrupt:
        return _interrupted(runtime, _output)
    finally:
        if _output is not None:
            if limit_reason is not None:
                _output.stop_reason = limit_reason
            if budget is not None:
                _output.usage_incomplete |= budget.usage_incomplete
        if limit_reason is not None and (result is None or result.stop_reason != limit_reason):
            store.append_event(session, "run_stopped", {"reason": limit_reason})
            _fire_cli_hook(runtime.hooks, HOOK_STOP, reason=limit_reason)
        if budget is not None:
            _echo_usage(budget)
        _signal_end(runtime, signals)
    return _headless_exit(result, budget, wt_info, _output)


def _headless_exit(
    result: RunResult,
    budget: BudgetedProvider | None,
    wt_info: WorktreeInfo | None,
    _output: _RunOutput | None,
) -> int:
    """Print the headless result and usage; map the stop reason to an exit code."""
    if _output is not None:
        _output.stop_reason = result.stop_reason
    else:
        typer.echo(result.final_text)
    if result.review:
        typer.echo(f"\npierre: {result.review}", err=True)
    if budget is None:
        _echo_usage(result.usage_totals)
    if wt_info is not None:
        typer.echo(_worktree_exit_note(wt_info), err=True)
    if result.stop_reason == "context_overflow":
        typer.echo("error: context full even after compaction — start a new session", err=True)
        return EXIT_CONTEXT_OVERFLOW
    if result.stop_reason == "max_turns":
        return EXIT_MAX_TURNS
    return EXIT_OK


def _batch_setup(
    *,
    model: str | None,
    thinking: ThinkingLevel | None,
    headers: dict[str, str] | None,
    provider: str | None,
    base_url: str | None,
    api_key: str | None,
    auth_policy: AuthPolicy | None,
    tls_verify: bool,
    max_turns: int | None,
    output: _RunOutput | None,
) -> tuple[Config, ChatClient] | int:
    """Config with CLI overrides, telemetry, and the provider for loop/chain runs."""
    config = load_config().config
    _apply_cli_overrides(
        config,
        model=model,
        thinking=thinking,
        headers=headers,
        provider=provider,
        base_url=base_url,
        auth_policy=auth_policy,
        tls_verify=tls_verify,
        max_turns=max_turns,
    )
    _init_telemetry(config)
    if output is not None:
        output.model = config.llm.model
    try:
        return config, build_provider(config, api_key=api_key)
    except (AuthError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        return EXIT_STARTUP


def run_loop_mode(
    plan_file: str,
    *,
    loop_cmd: str | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    headers: dict[str, str] | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    auth_policy: AuthPolicy | None = None,
    tls_verify: bool = True,
    read_only: bool = False,
    allowed_tools: str | None = None,
    _output: _RunOutput | None = None,
) -> int:
    """``--loop``: iterate the agent over a plan file until it is done.

    One auto-named ``loop-*`` session per run; every iteration is turns in
    that session. Progress lines go to stderr, each iteration's final text to
    stdout. Exit codes: 0 done / 1 error / 3 max iterations.
    """
    setup = _batch_setup(
        model=model,
        thinking=thinking,
        headers=headers,
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        auth_policy=auth_policy,
        tls_verify=tls_verify,
        max_turns=None,
        output=_output,
    )
    if isinstance(setup, int):
        return setup
    config, client = setup

    cwd = Path.cwd()
    plan_path = Path(plan_file)
    if not plan_path.is_absolute():
        plan_path = cwd / plan_path
    store = SessionStore()
    session = store.create(loop_session_name(), cwd, model=config.llm.model)
    if _output is not None:
        _output.store, _output.session = store, session
    models = fetch_catalog(config, api_key)
    if _output is not None:
        _output.catalog = models.catalog
    runtime = build_runtime(
        config,
        cwd,
        session=session,
        store=store,
        auto_approve=True,
        read_only=read_only,
        allowed_tools=_tool_filter(allowed_tools),
        catalog=models.catalog,
    )
    if _output is not None:
        _output.ctx = runtime.ctx
    runner = _session_runner(client, runtime, session, store, models.catalog)
    signals = StatusEmitter(config.signals, session=session.name)

    async def run_iteration(prompt: str) -> str:
        store.append_message(session, {"role": "user", "content": prompt})
        messages: list[ChatMessage] = [
            {"role": "system", "content": runtime.system_prompt},
            *store.load_for_model(session),
        ]
        result = await runner.run(messages)
        if _output is not None:
            _output.record(result)
        return result.final_text

    async def _loop() -> LoopResult:
        try:
            return await run_plan_loop(
                run_iteration,
                plan_path,
                loop_cmd=loop_cmd,
                cwd=cwd,
                max_iterations=max_iterations,
                on_progress=lambda line: typer.echo(line, err=True),
                on_text=typer.echo,
            )
        finally:
            await _shutdown_runtime(runtime, client)

    _signal_start(signals, session)
    _fire_cli_hook(runtime.hooks, SESSION_START)
    if _output is not None:
        _output.stop_reason = "error"
    try:
        result = asyncio.run(_loop())
    except ProviderError as e:
        typer.echo(f"error: {e}", err=True)
        return _provider_exit_code(e)
    except KeyboardInterrupt:
        return _interrupted(runtime, _output)
    finally:
        _signal_end(runtime, signals)
    if _output is not None:
        _output.stop_reason = result.stop_reason
    if result.stop_reason == "error":
        typer.echo(f"error: {result.error}", err=True)
        return EXIT_ERROR
    if result.stop_reason == "max_iterations":
        typer.echo(
            f"max iterations ({result.iterations}) reached — {len(result.remaining)} item(s) left",
            err=True,
        )
        return EXIT_MAX_TURNS
    return EXIT_OK


def run_chain_mode(
    topic: str,
    *,
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    headers: dict[str, str] | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    auth_policy: AuthPolicy | None = None,
    tls_verify: bool = True,
    read_only: bool = False,
    allowed_tools: str | None = None,
    _output: _RunOutput | None = None,
) -> int:
    """``--chain``: brainstorm → plan → code → review over one topic.

    Each phase's output prints to stdout with a header as it completes.
    """
    setup = _batch_setup(
        model=model,
        thinking=thinking,
        headers=headers,
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        auth_policy=auth_policy,
        tls_verify=tls_verify,
        max_turns=None,
        output=_output,
    )
    if isinstance(setup, int):
        return setup
    config, client = setup

    cwd = Path.cwd()
    store = SessionStore()
    session = store.create(auto_name(store), cwd, model=config.llm.model)
    if _output is not None:
        _output.store, _output.session = store, session
    chain_catalog = fetch_catalog(config, api_key).catalog
    if _output is not None:
        _output.catalog = chain_catalog
    runtime = build_runtime(
        config,
        cwd,
        session=session,
        store=store,
        auto_approve=True,
        read_only=read_only,
        allowed_tools=_tool_filter(allowed_tools),
        catalog=chain_catalog,
    )
    if _output is not None:
        _output.ctx = runtime.ctx
    signals = StatusEmitter(config.signals, session=session.name)

    def factory() -> AgentRunner:
        return _session_runner(client, runtime, session, store, chain_catalog)

    def on_phase(phase: str, output: str) -> None:
        typer.echo(f"## {phase}\n\n{output}\n")

    async def _chain() -> ChainResult:
        try:
            return await run_chain(
                factory,
                topic,
                system_prompt=runtime.system_prompt,
                on_phase=on_phase,
                on_result=_output.record if _output is not None else None,
            )
        finally:
            await _shutdown_runtime(runtime, client)

    _signal_start(signals, session)
    _fire_cli_hook(runtime.hooks, SESSION_START)
    if _output is not None:
        _output.stop_reason = "error"
    try:
        asyncio.run(_chain())
    except ProviderError as e:
        typer.echo(f"error: {e}", err=True)
        return _provider_exit_code(e)
    except KeyboardInterrupt:
        return _interrupted(runtime, _output)
    finally:
        _signal_end(runtime, signals)
    if _output is not None:
        _output.stop_reason = "done"
    return EXIT_OK


async def _run_tui(
    tui: TuiApp,
    provider: Any,
    background: Callable[[], Coroutine[Any, Any, None]] | None = None,
) -> int:
    """Run the TUI; ``background`` (e.g. the model-catalog fetch) starts with
    it and is cancelled if the user quits first."""
    bg = asyncio.ensure_future(background()) if background is not None else None
    try:
        return await tui.run()
    finally:
        if bg is not None:
            if not bg.done():
                bg.cancel()
            await asyncio.gather(bg, return_exceptions=True)
        aclose = getattr(provider, "aclose", None)
        if aclose is not None:
            await aclose()


def _open_interactive_session(
    store: SessionStore,
    cwd: Path,
    config: Config,
    resume: str | None,
    continue_last: bool,
    name: str | None,
) -> Session | int:
    """Pick, resume, or create the session; an exit code to stop early."""
    if resume == _PICK_MARKER:
        # Bare -r: list this folder's sessions and let the user pick one.
        from lecode.tui.name_prompt import pick_session

        meta = asyncio.run(pick_session(store, cwd))
        if meta is None:
            return EXIT_OK
        return store.open(meta.id)
    if resume is not None or continue_last:
        try:
            meta = store.resolve(resume, cwd=cwd)
        except (SessionNotFoundError, AmbiguousSessionError) as e:
            typer.echo(f"error: {e}", err=True)
            return EXIT_STARTUP
        return store.open(meta.id)
    if name is not None:
        return store.create(unique_name(name, store), cwd, model=config.llm.model)
    return store.create(auto_name(store), cwd, model=config.llm.model, auto_title=True)


def _report_remaining_steps(progress: Any, **report: Any) -> None:
    """Print load-report lines not already shown during startup."""
    from lecode.tui.loading import build_load_report

    try:
        already_shown = {"session", "config", "provider", "models", "mcp"}
        for step in build_load_report(**report):
            if step.label not in already_shown:
                progress.step(step)
    except Exception:
        # The loading screen is informational; it must never break startup.
        logging.getLogger(__name__).debug("loading steps failed", exc_info=True)


def run_acp(
    *,
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    headers: dict[str, str] | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    auth_policy: AuthPolicy | None = None,
    tls_verify: bool = True,
    read_only: bool = False,
    allowed_tools: str | None = None,
    max_turns: int | None = None,
) -> int:
    """Serve the Agent Client Protocol on stdio until the client disconnects."""
    from lecode.acp.agent import LecodeAcpAgent, serve

    with redirect_stdout(sys.stderr):
        config = load_config().config
        _apply_cli_overrides(
            config,
            model=model,
            thinking=thinking,
            headers=headers,
            provider=provider,
            base_url=base_url,
            auth_policy=auth_policy,
            tls_verify=tls_verify,
            max_turns=max_turns,
        )
        try:
            resolve_api_key(resolve_provider(config).name, config, cli_key=api_key)
        except (AuthError, ValueError) as e:
            typer.echo(f"error: {e}", err=True)
            return EXIT_STARTUP
        _init_telemetry(config)

    async def catalog(cfg: Config) -> Catalog:
        client = build_provider(cfg, api_key=api_key)
        try:
            return (await load_catalog(client)).catalog
        finally:
            await _aclose(client)

    agent = LecodeAcpAgent(
        config,
        provider_factory=lambda cfg: build_provider(cfg, api_key=api_key),
        catalog_loader=catalog,
        mode="readonly" if read_only else None,
        allowed_tools=_tool_filter(allowed_tools),
        model_pinned=model is not None,
    )
    try:
        asyncio.run(serve(agent))
    finally:
        shutdown_telemetry()
    return EXIT_OK


def run_interactive(
    *,
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    headers: dict[str, str] | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    auth_policy: AuthPolicy | None = None,
    tls_verify: bool = True,
    read_only: bool = False,
    allowed_tools: str | None = None,
    max_turns: int | None = None,
    resume: str | None = None,
    continue_last: bool = False,
    no_color: bool = False,
    worktree: str | None = None,
    name: str | None = None,
) -> int:
    """Interactive TUI path: banner → progressive load report → chat.

    Startup order (locked): dependency check (done by the caller) → ASCII
    banner (printed immediately) → first-run setup offer (no config + tty)
    → config load → session on disk. ``--name`` names the session up front;
    without it the session starts under a timestamp name and the TUI titles
    it from the first message. ``-r/--resume <ref>`` / ``-c/--continue``
    reopen an existing session and keep its name.
    """
    from rich.console import Console

    from lecode.setup_wizard import offer_first_run_setup
    from lecode.tui.app import TuiApp
    from lecode.tui.loading import (
        LoadingProgress,
        config_step,
        provider_step,
        session_step,
    )
    from lecode.tui.themes import RICH_THEME

    # Banner first — before any slow work (setup wizard, network fetches).
    console = Console(no_color=no_color, theme=RICH_THEME)
    progress = LoadingProgress(console)
    progress.banner()

    if (
        resume is None
        and not continue_last
        and find_config_file(config_dir()) is None
        and sys.stdin.isatty()
    ):
        asyncio.run(offer_first_run_setup())
    loaded = load_config()
    config = loaded.config
    _apply_cli_overrides(
        config,
        model=model,
        thinking=thinking,
        headers=headers,
        provider=provider,
        base_url=base_url,
        auth_policy=auth_policy,
        tls_verify=tls_verify,
        max_turns=max_turns,
    )
    if no_color:
        config.ui.no_color = True
    if config.ui.no_color:
        console.no_color = True
    _init_telemetry(config)

    cwd = Path.cwd()
    progress.step(config_step(loaded, cwd))
    wt_manager: WorktreeManager | None = None
    wt_info: WorktreeInfo | None = None
    original_cwd = cwd
    project_root = resolve_project_root(cwd)
    if worktree is not None:
        try:
            wt_manager, wt_info = asyncio.run(_create_worktree(cwd, worktree))
        except WorktreeError as e:
            typer.echo(f"error: {e}", err=True)
            return EXIT_STARTUP
        except KeyboardInterrupt:
            return EXIT_OK
        cwd = wt_info.path
        typer.echo(f"worktree: {wt_info.path} (branch {wt_info.branch})")
    store = SessionStore()
    session = _open_interactive_session(store, cwd, config, resume, continue_last, name)
    if isinstance(session, int):
        return session
    if not model and session.switched_model:
        config.llm.model = session.switched_model

    # One live lecode per session: refuse to attach when another process
    # holds the session lock (fail fast, before any network startup work).
    try:
        session_lock = store.acquire_lock(session)
    except SessionInUseError as e:
        typer.echo(f"error: {e}", err=True)
        return EXIT_STARTUP

    resumed = resume is not None or continue_last
    progress.step(session_step(session, store, resumed=resumed))

    try:
        client = build_provider(config, api_key=api_key)
    except (AuthError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        return EXIT_STARTUP
    spec = resolve_provider(config)
    key_source = resolve_api_key(spec.name, config, cli_key=api_key).source
    progress.step(provider_step(config, spec, key_source))

    # Build the runtime immediately — the two slow, network-bound steps (live
    # model catalog, MCP connect) are deferred to background tasks once the
    # chat is open. The catalog is bound late onto ctx: modality checks read
    # it at tool-call time.
    runtime = build_runtime(
        config,
        cwd,
        session=session,
        store=store,
        read_only=read_only,
        allowed_tools=_tool_filter(allowed_tools),
        agent_name=session.meta.agent,
        project_root=project_root,
        scope=wt_info.branch if wt_info is not None else None,
    )
    for warning in runtime.warnings:
        typer.echo(f"warning: {warning}", err=True)

    # The remaining local subsystems load with the runtime; print them now.
    _report_remaining_steps(
        progress,
        config=config,
        loaded=loaded,
        runtime=runtime,
        session=session,
        store=store,
        cwd=cwd,
        resumed=resumed,
        provider_spec=spec,
        key_source=key_source,
        read_only=read_only,
    )

    # The chat opens immediately: the model-catalog fetch runs as a
    # background task alongside the TUI (bound late via set_catalog), and
    # MCP servers attach in the background inside TuiApp.run — both report
    # into the feed when they land. Headless/loop paths still block on the
    # fetch, as they print no feed.
    progress.finish()
    console.print()

    tui = TuiApp(
        config,
        runtime,
        client,
        session,
        store,
        console=console,
        catalog=Catalog.default(),
        session_lock=session_lock,
    )
    if wt_info is not None and wt_manager is not None:
        tui.attach_worktree(wt_manager, wt_info, original_cwd)

    async def _background_models() -> None:
        # fetch_catalog manages its own event loop internally — run it in a
        # thread so it never blocks the TUI loop.
        models = await asyncio.to_thread(fetch_catalog, config, api_key)
        tui.set_catalog(models.catalog, origin=models.origin, count=models.remote_count)

    try:
        code = asyncio.run(_run_tui(tui, client, background=_background_models))
    except KeyboardInterrupt:
        shutdown_telemetry()
        return EXIT_OK
    if wt_info is not None:
        typer.echo(_worktree_exit_note(wt_info))
    shutdown_telemetry()
    return code


async def _hooks_test_async(dispatcher: HookDispatcher) -> bool:
    """Run every configured event's handlers against a synthetic envelope."""
    any_failed = False
    for event in EVENTS:
        handlers = dispatcher.handlers.get(event)
        if not handlers:
            continue
        envelope = build_envelope(
            event,
            dispatcher.cwd,
            session=dispatcher.session,
            tool_name="example_tool",
            tool_args={"example": True},
            result={"content": "example result", "is_error": False},
            prompt="example prompt",
            agent="example_agent",
        )
        merged = await dispatch_event(event, envelope, handlers)
        line = f"{event}: {merged.verdict}"
        if merged.reason:
            line += f" — {merged.reason}"
        if merged.failed:
            line += " (handler failed)"
        typer.echo(line)
        any_failed = any_failed or merged.failed
    return any_failed


def run_hooks_test() -> int:
    """Dry-run the configured hook pipeline without executing any tool."""
    config = load_config().config
    dispatcher, warnings = dispatcher_from_config(config, Path.cwd())
    for warning in warnings:
        typer.echo(f"warning: {warning}", err=True)
    if dispatcher is None:
        typer.echo("no hooks configured")
        return EXIT_OK
    failed = asyncio.run(_hooks_test_async(dispatcher))
    return EXIT_ERROR if failed else EXIT_OK


def run_setup() -> int:
    """``--setup``: the onboarding wizard; standalone, exits after writing."""
    if not sys.stdin.isatty():
        typer.echo("error: --setup requires an interactive terminal", err=True)
        return EXIT_STARTUP
    from lecode.setup_wizard import run_wizard

    try:
        path = asyncio.run(run_wizard())
    except KeyboardInterrupt, EOFError:
        typer.echo("error: setup cancelled", err=True)
        return EXIT_ERROR
    typer.echo(f"setup complete — edit {path} for anything else")
    return EXIT_OK


def _startup_error(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(EXIT_STARTUP)


def _read_stdin_prompt() -> str:
    """The ``-p`` prompt piped on stdin; exits when stdin is a tty or empty."""
    if sys.stdin.isatty():
        _startup_error("-p without a value requires a piped prompt on stdin")
    prompt = sys.stdin.read().strip()
    if not prompt:
        typer.echo("error: empty prompt on stdin", err=True)
        raise typer.Exit(EXIT_ERROR)
    return prompt


@app.callback(cls=_LeCodeGroup, invoke_without_command=True)
def callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Print the version and exit.",
        ),
    ] = False,
    prompt: Annotated[
        str | None,
        typer.Option(
            "--prompt",
            "-p",
            help="Headless mode: run this prompt and exit. "
            "Given without a value, the prompt is read from stdin.",
        ),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--output-format", help="Output format for prompt, loop, and chain runs."),
    ] = "text",
    model: Annotated[str | None, typer.Option("--model", help="Model id.")] = None,
    thinking: Annotated[
        ThinkingLevel | None,
        typer.Option("--thinking", help="Reasoning effort; auto is the model's default."),
    ] = None,
    header: Annotated[
        list[str] | None, typer.Option("--header", help="HTTP header 'Name: value' (repeatable).")
    ] = None,
    provider: Annotated[str | None, typer.Option("--provider", help="Provider name.")] = None,
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="OpenAI-compatible endpoint URL.")
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="Provider API key.")] = None,
    auth_policy: Annotated[
        AuthPolicy | None, typer.Option("--auth-policy", help="auto | required | none")
    ] = None,
    no_tls_verify: Annotated[
        bool, typer.Option("--no-tls-verify", help="Disable TLS verification.")
    ] = False,
    read_only: Annotated[
        bool,
        typer.Option(
            "--safe",
            "--read-only",
            help="Read-only permission mode (default is yolo: everything allowed).",
        ),
    ] = False,
    allowed_tools: Annotated[
        str | None, typer.Option("--allowed-tools", help="Comma-separated tool allowlist.")
    ] = None,
    no_project_config: Annotated[
        bool,
        typer.Option(
            "--no-project-config",
            help="Ignore everything the repository supplies: .lecode/config.toml, "
            "project agents, skills and prompts (also LECODE_NO_PROJECT_CONFIG=1).",
        ),
    ] = False,
    skill: Annotated[
        list[str] | None,
        typer.Option("--skill", help="Load a skill into the headless prompt (repeatable)."),
    ] = None,
    max_turns: Annotated[
        int | None, typer.Option("--max-turns", help="Maximum agent turns.")
    ] = None,
    max_cost: Annotated[
        float | None,
        typer.Option(
            "--max-cost", callback=_positive_limit, help="Headless cost threshold in USD."
        ),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option(
            "--timeout", callback=_positive_limit, help="Headless execution timeout in seconds."
        ),
    ] = None,
    hooks_test: Annotated[
        bool,
        typer.Option("--hooks-test", help="Dry-run the configured hook pipeline and exit."),
    ] = False,
    setup: Annotated[
        bool,
        typer.Option("--setup", help="Run the onboarding wizard and exit."),
    ] = False,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            "-r",
            help="Resume a session by id, id prefix, or name. "
            "Given without a value, pick from this folder's sessions.",
        ),
    ] = None,
    continue_last: Annotated[
        bool,
        typer.Option("--continue", "-c", help="Resume the most recent session."),
    ] = False,
    no_color: Annotated[bool, typer.Option("--no-color", help="Disable colored output.")] = False,
    worktree: Annotated[
        str | None,
        typer.Option("--worktree", help="Run inside an isolated git worktree+branch."),
    ] = None,
    loop: Annotated[
        str | None,
        typer.Option("--loop", help="Loop mode: iterate the agent over this plan file."),
    ] = None,
    loop_cmd: Annotated[
        str | None,
        typer.Option("--loop-cmd", help="Per-iteration verification command (--loop)."),
    ] = None,
    max_iterations: Annotated[
        int,
        typer.Option("--max-iterations", help="Loop iteration budget (--loop)."),
    ] = DEFAULT_MAX_ITERATIONS,
    chain: Annotated[
        str | None,
        typer.Option("--chain", help="Run a brainstorm→plan→code→review chain on TOPIC."),
    ] = None,
    acp: Annotated[
        bool,
        typer.Option("--acp", help="Serve the Agent Client Protocol (ACP) on stdio."),
    ] = False,
    name: Annotated[
        str | None,
        typer.Option(
            "--name",
            help="Name the session up front (interactive mode). "
            "Without it the session is titled from your first message.",
        ),
    ] = None,
) -> None:
    """lecode — minimalist terminal AI coding agent."""
    if no_project_config:
        os.environ[NO_PROJECT_CONFIG_ENV_VAR] = "1"
    if warning := init_log_file():
        typer.echo(f"warning: {warning}", err=True)
    headers = _parse_headers(header)
    output = _RunOutput(model=model) if output_format == "json" else None
    try:
        with redirect_stdout(sys.stderr) if output is not None else nullcontext():
            headless_only = (
                prompt is None or setup or hooks_test or loop is not None or chain is not None
            )
            if output is not None and (
                setup or hooks_test or all(value is None for value in (prompt, loop, chain))
            ):
                _startup_error("JSON output requires --prompt, --loop, or --chain")
            if (max_cost is not None or timeout is not None) and headless_only:
                _startup_error("--max-cost and --timeout require --prompt")
            if skill and headless_only:
                _startup_error("--skill requires --prompt")
            if read_only and worktree is not None:
                _startup_error(
                    "--worktree is refused under --safe (git worktree add writes a branch)"
                )
            if setup:
                raise typer.Exit(run_setup())
            if hooks_test:
                raise typer.Exit(run_hooks_test())
            check_dependencies()
            if sum(x is not None for x in (prompt, loop, chain)) + acp > 1:
                _startup_error("--prompt, --loop, --chain and --acp are mutually exclusive")
            if name is not None:
                if (error := validate_name(name)) is not None:
                    _startup_error(f"invalid session name: {error}")
                if (
                    prompt is not None
                    or loop is not None
                    or chain is not None
                    or acp
                    or resume is not None
                    or continue_last
                ):
                    _startup_error(
                        "--name cannot be combined with --prompt, --loop, --chain, --acp, "
                        "--resume or --continue"
                    )
            common: dict[str, Any] = {
                "model": model,
                "thinking": thinking,
                "headers": headers,
                "provider": provider,
                "base_url": base_url,
                "api_key": api_key,
                "auth_policy": auth_policy,
                "tls_verify": not no_tls_verify,
                "read_only": read_only,
                "allowed_tools": allowed_tools,
            }
            if acp:
                raise typer.Exit(run_acp(**common, max_turns=max_turns))
            if loop is not None:
                raise typer.Exit(
                    run_loop_mode(
                        loop,
                        loop_cmd=loop_cmd,
                        max_iterations=max_iterations,
                        **common,
                        _output=output,
                    )
                )
            if chain is not None:
                raise typer.Exit(
                    run_chain_mode(
                        chain,
                        **common,
                        _output=output,
                    )
                )
            if prompt is None:
                raise typer.Exit(
                    run_interactive(
                        **common,
                        max_turns=max_turns,
                        resume=resume,
                        continue_last=continue_last,
                        no_color=no_color,
                        worktree=worktree,
                        name=name,
                    )
                )
            if prompt == _STDIN_MARKER:
                prompt = _read_stdin_prompt()
            raise typer.Exit(
                run_headless(
                    prompt,
                    **common,
                    skills=skill,
                    max_turns=max_turns,
                    worktree=worktree,
                    max_cost=max_cost,
                    timeout=timeout,
                    _output=output,
                )
            )
    except KeyboardInterrupt:
        if output is None:
            raise
        output.stop_reason = "interrupted"
        typer.echo("error: interrupted", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    finally:
        if output is not None:
            output.emit()


def main() -> None:
    app()


if __name__ == "__main__":
    sys.exit(main())
