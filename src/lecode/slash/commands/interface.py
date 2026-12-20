"""Memory, hooks, doctor, agents, queue, runs, and task commands."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

from lecode.agent.tools.background import format_row
from lecode.agent.tools.workers import HUMAN_CONTROL_EXTRA
from lecode.extras.background import BACKGROUND_EXTRA
from lecode.extras.subagents import SubagentError
from lecode.hooks import hooks_status
from lecode.memory import MemoryStore, memory_command, memory_root
from lecode.memory.commands import memory_change_command
from lecode.memory.recall import RecallContext
from lecode.memory.store import resolve_project_root
from lecode.multimodal import describe_content, format_size
from lecode.providers import resolve_provider
from lecode.providers.catalog import (
    AmbiguousModelError,
    ModelNotFoundError,
)
from lecode.session.stats import session_stats
from lecode.slash.commands._common import _busy, _clip
from lecode.tui.statusline import human_tokens

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


# -- interface ------------------------------------------------------------------


async def cmd_memory(app: TuiApp, args: list[str]) -> None:
    """``/memory <args>``: route to the persistent-memory commands."""
    if not app.config.memory.enabled:
        app.feed.info("memory is disabled ([memory] enabled = false)")
        return
    if args and args[0] in {"correct", "forget"}:
        if _busy(app):
            return
        app.feed.info(await memory_change_command(args, app.runtime.ctx, app.runtime.registry))
        app.reload_history()
        return
    store = app.runtime.ctx.extras.get("memory")
    if store is None:
        ctx = app.runtime.ctx
        store = MemoryStore(
            memory_root(ctx.project_root or resolve_project_root(ctx.cwd)),
            max_bytes=app.config.memory.max_bytes,
        )
    ctx = app.runtime.ctx
    recall = ctx.recall_context
    if recall is None and ctx.session_store is not None:
        recall = RecallContext(
            ctx.session_store,
            ctx.extras.get("facts"),
            ctx.project_root or resolve_project_root(ctx.cwd),
            session_id=ctx.session.id if ctx.session is not None else None,
        )
    app.feed.info(memory_command(args, store, recall=recall))


async def cmd_hooks(app: TuiApp, args: list[str]) -> None:
    """``/hooks``: configured lifecycle-hook handlers."""
    rows = hooks_status(app.config)
    if not rows:
        app.feed.info("no hooks configured")
        return
    lines = [f"{row['event']}: {row['command']} (timeout {row['timeout_s']}s)" for row in rows]
    app.feed.info("\n".join(lines))


async def cmd_doctor(app: TuiApp, args: list[str]) -> None:
    """``/doctor``: health check — binaries, config, provider, connectivity,
    and every subsystem, with a pass/warn/fail mark per line."""
    import asyncio
    import shutil

    from lecode.auth import AuthError, resolve_api_key
    from lecode.config.loader import load_config
    from lecode.deps import REQUIRED_BINARIES

    config = app.config
    lines: list[str] = []
    issues = 0

    def report(status: str, text: str) -> None:
        nonlocal issues
        mark = {"ok": "✓", "warn": "!", "fail": "✗", "skip": "–"}[status]  # noqa: RUF001
        if status in ("warn", "fail"):
            issues += 1
        lines.append(f"{mark} {text}")

    # external binaries (hard dependencies)
    for name, hint in REQUIRED_BINARIES.items():
        path = shutil.which(name)
        if path:
            report("ok", f"{name}: {path}")
        else:
            report("fail", f"{name}: MISSING — install: {hint}")

    # config files (fresh load: picks up edits since startup)
    try:
        loaded = load_config(app.runtime.ctx.cwd)
    except Exception as e:
        report("fail", f"config: failed to load — {e}")
    else:
        sources = ", ".join(str(s) for s in loaded.sources) or "defaults (no config file)"
        report("ok", f"config: {sources}")
        for warning in loaded.warnings:
            report("warn", f"config warning: {warning}")

    # prompt, project context, skills (as listed at startup)
    from lecode.tui.loading import context_step, pierre_step, prompt_step, skills_step

    for step in (
        prompt_step(config),
        context_step(app.runtime.ctx.cwd),
        skills_step(app.runtime),
    ):
        report(step.status, f"{step.label}: {step.detail}")

    # provider + API key (never prints the key)
    try:
        spec = resolve_provider(config)
        key = resolve_api_key(spec.name, config)
        auth = "no API key" if key.source == "none" else f"key from {key.source}"
        status = "warn" if key.source == "none" and config.llm.auth_policy != "none" else "ok"
        report(status, f"provider: {spec.name} · {spec.base_url} · {auth}")
    except (AuthError, ValueError) as e:
        report("fail", f"provider: {e}")

    # model + catalog
    model = config.llm.model
    try:
        info = app.catalog.get(model)
    except ModelNotFoundError, AmbiguousModelError:
        report("warn", f"model: {model} — not in the catalog (pricing/ctx unknown)")
    else:
        report(
            "ok",
            f"model: {info.id} — ctx {human_tokens(info.context_window)}"
            f" · ${info.pricing.prompt}/M in · ${info.pricing.completion}/M out",
        )

    # connectivity: one live /models fetch (also validates the key)
    app.feed.info("doctor: probing the provider…")
    from lecode.cli import fetch_catalog  # deferred: cli imports the TUI

    fetched = await asyncio.to_thread(fetch_catalog, config)
    if fetched.origin == "live":
        report("ok", f"connectivity: reachable — {fetched.remote_count} models listed")
    else:
        report("fail", "connectivity: catalog fetch failed (network/auth/base URL?)")

    # MCP servers
    manager = app.runtime.ctx.extras.get("mcp")
    statuses = manager.status() if manager is not None else []
    if statuses:
        for s in statuses:
            if s.state == "connected":
                report("ok", f"mcp {s.name}: connected · {s.tools} tools")
            elif s.state == "failed":
                report("warn", f"mcp {s.name}: failed — {s.error or 'connect error'}")
            elif s.state == "auth_required":
                report("warn", f"mcp {s.auth_hint}")
            else:
                report("skip", f"mcp {s.name}: disabled")
    else:
        report("skip", "mcp: no servers configured")

    # session file
    stats = session_stats(app.store, app.session)
    size = app.session.path.stat().st_size if app.session.path.exists() else 0
    report(
        "ok",
        f"session: {app.session.path} — {format_size(size)}, {stats.message_count} messages",
    )

    # persistent memory
    if config.memory.enabled:
        ctx = app.runtime.ctx
        root = memory_root(ctx.project_root or resolve_project_root(ctx.cwd))
        long_term = root / "MEMORY.md"
        detail = f"{root}"
        if long_term.is_file():
            detail += f" · MEMORY.md {format_size(long_term.stat().st_size)}"
        else:
            detail += " · MEMORY.md absent"
        report("ok", f"memory: {detail}")
    else:
        report("skip", "memory: disabled")

    # hooks, pierre, lsp, telemetry
    rows = hooks_status(config)
    report("ok", f"hooks: {len(rows)} handler(s)") if rows else report("skip", "hooks: none")
    pierre = pierre_step(config)
    report(pierre.status, f"pierre: {pierre.detail}")
    from lecode.config.loader import lsp_off_reason

    lsp_off = lsp_off_reason(config, read_only=app.runtime.ctx.permission_checker.hard_read_only)
    report("skip", f"lsp: {lsp_off}") if lsp_off else report("ok", "lsp: enabled")
    telemetry = config.telemetry
    if telemetry.enabled:
        bits = []
        bits.append("sentry" if telemetry.sentry_dsn else "no sentry DSN")
        bits.append(
            f"otlp {telemetry.otlp_endpoint}" if telemetry.otlp_endpoint else "no OTLP endpoint"
        )
        status = "ok" if telemetry.sentry_dsn or telemetry.otlp_endpoint else "warn"
        report(status, f"telemetry: enabled · {' · '.join(bits)}")
    else:
        report("skip", "telemetry: disabled")

    # permissions + tools
    checker = app.runtime.ctx.permission_checker
    tools = len(app.runtime.registry.names())
    report("ok", f"permissions: {checker.mode} · tools: {tools}")

    lines.append("")
    lines.append("doctor: all good" if issues == 0 else f"doctor: {issues} issue(s) — see above")
    app.feed.info("\n".join(lines))


async def cmd_agents(app: TuiApp, args: list[str]) -> None:
    """``/agents``: primaries and subagents, hidden ones marked."""
    agents = app.runtime.agents
    current = app.status.agent
    lines = ["primaries:"]
    for agent in agents.primaries():
        marker = " (current)" if agent.name == current else ""
        lines.append(f"  {agent.name}{marker} — {agent.description}")
    lines.append("subagents:")
    for agent in agents.subagents():
        marker = " (current)" if agent.name == current else ""
        lines.append(f"  {agent.name}{marker} — {agent.description}")
    hidden = [
        agent for name in agents.names() if (agent := agents.get(name)) is not None and agent.hidden
    ]
    if hidden:
        lines.append("hidden:")
        for agent in hidden:
            lines.append(f"  {agent.name} (hidden) — {agent.description}")
    app.feed.info("\n".join(lines))


async def cmd_queue(app: TuiApp, args: list[str]) -> None:
    """``/queue``: pending steered and queued prompts."""
    steered, queued = app.queued_prompts()
    if not steered and not queued:
        app.feed.info("(queues empty)")
        return
    lines = []
    if steered:
        lines.append("steered:")
        lines += [f"  {_clip(describe_content(text), 72)}" for text in steered]
    if queued:
        lines.append("queued:")
        lines += [f"  {_clip(describe_content(text), 72)}" for text in queued]
    app.feed.info("\n".join(lines))


async def cmd_runs(app: TuiApp, args: list[str]) -> None:
    """``/runs [number|id]``: list this session's agent runs, or open one in
    the live detail panel (Escape closes it)."""
    if not args:
        runs = app.roster.runs()
        if not runs:
            app.feed.info("(no agent runs this session)")
            return
        lines = [f"{run.index}. {run.agent} · {run.description} · {run.status}" for run in runs]
        lines.append("")
        lines.append("open: /runs <number|id> · close: Esc")
        app.feed.info("\n".join(lines))
        return
    run = app.roster.resolve(args[0])
    if run is None:
        app.feed.error(f"no such agent run: {args[0]}")
        return
    app.open_agent_run(run.run_id)


_AGENT_USAGE = (
    "[id|number] [send TEXT|stop [tree]|resume [TEXT]|submit|focus|"
    "inspect|integrate WORKER_HASH PARENT_HASH|cleanup|recover] | root"
)


async def cmd_agent(app: TuiApp, args: list[str]) -> None:
    """Human worker controls use the same tool permission gate as the model."""
    if args == ["root"]:
        app.focus_worker(None)
        return
    manager = app.worker_manager
    if manager is None:
        app.feed.info("(no workers this session)")
        return
    if not args:
        workers = [run for run in app.roster.runs() if run.worker]
        if not workers:
            app.feed.info("(no workers this session)")
            return
        app.feed.info(
            "\n".join(
                f"{run.index}. {run.agent} · {run.status} · {run.description} · {run.run_id}"
                for run in workers
            )
            + f"\n\ncontrol: /agent {_AGENT_USAGE}"
        )
        return
    worker = app.resolve_worker(args[0])
    if worker is None:
        app.feed.error(f"no such worker: {args[0]}")
        return
    if len(args) == 1:
        app.open_agent_run(worker.id)
        return
    action = args[1]
    rest = args[2:]
    try:
        if action == "focus" and not rest:
            app.focus_worker(worker.id)
            app.feed.info(
                f"composer focused on @{worker.agent} ({worker.id[:8]}); "
                "Esc returns to parent; /agent root returns to main"
            )
            return
        params = {"action": action, "id": worker.id}
        if action == "send" and rest:
            params["text"] = " ".join(rest)
        elif action == "resume":
            if rest:
                params["text"] = " ".join(rest)
        elif action == "stop" and rest in ([], ["tree"]):
            params["tree"] = bool(rest)
        elif action == "integrate" and len(rest) == 2:
            params["reviewed_head"] = rest[0]
            params["reviewed_parent_head"] = rest[1]
        elif action in {"submit", "inspect", "review", "cleanup", "recover"} and not rest:
            pass
        else:
            raise ValueError(f"usage: /agent {_AGENT_USAGE}")
        ctx = app.runtime.ctx
        ctx = replace(ctx, extras={**ctx.extras, HUMAN_CONTROL_EXTRA: True})
        _, result = await ctx.extras["registry"].dispatch_result(
            "human-worker-control", "workers", json.dumps(params), ctx
        )
        if result.is_error:
            app.feed.error(result.content)
        else:
            app.feed.info(result.content)
            note = result.metadata.get("notification")
            if note and note["new"] and note["deliver"]:
                await app._on_worker_notification(note)
    except (KeyError, RuntimeError, SubagentError, ValueError) as e:
        app.feed.error(str(e))


async def cmd_tasks(app: TuiApp, args: list[str]) -> None:
    """``/tasks``: background tasks (id, kind, status, age, description)."""
    manager = app.runtime.ctx.extras.get(BACKGROUND_EXTRA)
    records = manager.tasks() if manager is not None else []
    if not records:
        app.feed.info("(no background tasks)")
        return
    app.feed.info("\n".join(format_row(record) for record in records))
