"""Worktree, plan loop, prompt chain, and MCP commands."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from lecode.extras.loop_mode import DEFAULT_MAX_ITERATIONS
from lecode.extras.status_signals import GIT_CONFLICT
from lecode.extras.worktree import WorktreeError, WorktreeManager
from lecode.slash.commands._common import _busy, _refused_under_safe

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


# -- git worktrees ------------------------------------------------------------------


async def cmd_worktree(app: TuiApp, args: list[str]) -> None:
    """``/worktree <name>``: create an isolated worktree+branch and switch in."""
    if _busy(app) or _refused_under_safe(app, "/worktree", "git worktree add writes a branch"):
        return
    if app._worktree is not None:
        app.feed.error(f"already in worktree '{app._worktree.name}' (/wt-exit first)")
        return
    if not args:
        app.feed.error("usage: /worktree <name>")
        return
    try:
        manager = await WorktreeManager.discover(app.runtime.ctx.cwd)
        info = await manager.create(args[0])
    except WorktreeError as e:
        app.feed.error(str(e))
        return
    app._enter_worktree(manager, info)


async def cmd_wt_merge(app: TuiApp, args: list[str]) -> None:
    """``/wt-merge``: merge the worktree branch back; conflicts are reported,
    never auto-resolved (the merge stays in progress for manual resolution)."""
    if _busy(app) or _refused_under_safe(app, "/wt-merge", "git merge writes to the checkout"):
        return
    if app._worktree is None or app._worktree_manager is None:
        app.feed.error("not in a worktree (see /worktree)")
        return
    try:
        result = await app._worktree_manager.merge_back(app._worktree.name)
    except WorktreeError as e:
        app.feed.error(str(e))
        return
    if result.merged:
        app.feed.info(result.message)
    elif result.conflicts:
        app._signals.emit(GIT_CONFLICT, files=result.conflicts)
        listing = "\n".join(f"  {path}" for path in result.conflicts)
        app.feed.error(f"{result.message}\nconflicts:\n{listing}")
    else:
        app.feed.error(result.message)


async def cmd_wt_exit(app: TuiApp, args: list[str]) -> None:
    """``/wt-exit [--delete] [--force]``: leave the worktree and return to the
    original cwd; dirty worktrees refuse without ``--force``."""
    if _busy(app):
        return
    if app._worktree is None or app._worktree_manager is None:
        app.feed.error("not in a worktree (see /worktree)")
        return
    delete = "--delete" in args
    force = "--force" in args
    name = app._worktree.name
    try:
        await app._worktree_manager.exit_worktree(name, delete_branch=delete, force=force)
    except WorktreeError as e:
        app.feed.error(str(e))
        return
    app._exit_worktree()
    app.feed.info(f"left worktree '{name}'" + (" (branch deleted)" if delete else ""))


# -- power features: plan loop / prompt chain -------------------------------------


async def cmd_loop(app: TuiApp, args: list[str]) -> None:
    """``/loop <plan-file> [max]``: iterate the agent over a markdown checklist
    plan in the background; ``/loop stop`` cancels."""
    if args and args[0] == "stop":
        if not app.loop_running():
            app.feed.info("no loop running")
            return
        assert app._loop_task is not None
        app._loop_task.cancel()
        app.feed.info("stopping loop…")
        return
    if app.loop_running():
        app.feed.error("a loop is already running (/loop stop first)")
        return
    if _busy(app):
        return
    if not args:
        app.feed.error("usage: /loop <plan-file> [max-iterations]")
        return
    plan_path = Path(args[0])
    if not plan_path.is_absolute():
        plan_path = app.runtime.ctx.cwd / plan_path
    if not plan_path.is_file():
        app.feed.error(f"no such plan file: {plan_path}")
        return
    max_iterations = DEFAULT_MAX_ITERATIONS
    if len(args) > 1:
        if not args[1].isdigit() or int(args[1]) < 1:
            app.feed.error("usage: /loop <plan-file> [max-iterations] (positive integer)")
            return
        max_iterations = int(args[1])
    app.start_loop(plan_path, max_iterations)
    app.feed.info(
        f"loop started: {plan_path.name} (max {max_iterations} iterations) — /loop stop cancels"
    )


async def cmd_chain(app: TuiApp, args: list[str]) -> None:
    """``/chain <topic>``: brainstorm → plan → code → review as one turn."""
    if _busy(app):
        return
    topic = " ".join(args).strip()
    if not topic:
        app.feed.error("usage: /chain <topic>")
        return
    app.start_chain(topic)


async def cmd_mcp(app: TuiApp, args: list[str]) -> None:
    """``/mcp`` — states; ``enable|disable|tools|reconnect|auth|login|logout <name>``."""
    manager = app.runtime.ctx.extras.get("mcp")
    if manager is None or not manager.status():
        app.feed.info("no MCP servers configured")
        return
    if args and args[0] in ("enable", "disable"):
        if len(args) < 2:
            app.feed.error(f"usage: /mcp {args[0]} <name>")
            return
        status = await manager.set_enabled(args[1], args[0] == "enable")
        if status is None:
            app.feed.error(f"unknown MCP server: {args[1]}")
            return
        if args[0] == "disable":
            app.feed.info(f"mcp: {status.name} disabled (its tools left the model's context)")
        elif status.state == "connected":
            app.feed.info(f"mcp: {status.name} enabled ({status.tools} tools)")
        else:
            app.feed.error(f"mcp: {status.name} enable failed: {status.error}")
        return
    if args and args[0] == "reconnect":
        if len(args) < 2:
            app.feed.error("usage: /mcp reconnect <name>")
            return
        status = await manager.reconnect(args[1])
        if status is None:
            app.feed.error(f"unknown MCP server: {args[1]}")
            return
        if status.state == "connected":
            app.feed.info(f"mcp: {status.name} reconnected ({status.tools} tools)")
        else:
            app.feed.error(f"mcp: {status.name} reconnect failed: {status.error}")
        return
    if args and args[0] in ("auth", "login"):
        if len(args) < 2:
            app.feed.error(f"usage: /mcp {args[0]} <name>")
            return
        name = args[1]
        if manager.server_tools(name) is None:
            app.feed.error(f"unknown MCP server: {name}")
            return
        app.feed.info(f"mcp: {name}: opening your browser for OAuth login — approve there…")
        # login forces a fresh flow (drops cached credentials); auth reuses
        # still-valid ones.
        action = manager.login if args[0] == "login" else manager.authenticate
        status = await action(
            name,
            announce=lambda url: app.feed.info(
                f"mcp: {name}: authorization URL (a different browser works too): {url}"
            ),
        )
        if status.error and status.state == "connected":
            # e.g. /mcp auth on a server without auth = "oauth"
            app.feed.error(f"mcp: {name}: {status.error}")
        elif status.state == "connected":
            app.feed.info(f"mcp: {name} authenticated ({status.tools} tools)")
        elif status.state == "auth_required":
            app.feed.error(
                f"mcp: {name} authentication failed: {status.error} — try /mcp auth {name}"
            )
        else:
            app.feed.error(f"mcp: {name} authentication failed: {status.error}")
        return
    if args and args[0] == "logout":
        if len(args) < 2:
            app.feed.error("usage: /mcp logout <name>")
            return
        status = await manager.logout(args[1])
        if status is None:
            app.feed.error(f"unknown MCP server: {args[1]}")
            return
        if status.error:
            app.feed.error(f"mcp: {status.name}: {status.error}")
        else:
            app.feed.info(f"mcp: {status.name} logged out — /mcp auth {status.name} to reconnect")
        return
    if args and args[0] == "tools":
        if len(args) < 2:
            app.feed.error("usage: /mcp tools <name>")
            return
        tools = manager.server_tools(args[1])
        if tools is None:
            app.feed.error(f"unknown MCP server: {args[1]}")
            return
        if not tools:
            app.feed.info(f"mcp: {args[1]} exposes no tools (not connected)")
            return
        lines = [f"{tool.name} — {(tool.description or '').strip()}" for tool in tools]
        app.feed.info(f"mcp: {args[1]} tools:\n" + "\n".join(lines))
        return
    lines = []
    for status in manager.status():
        if status.state == "connected":
            deferred = manager.deferred_count(status.name)
            note = f", {deferred} deferred — tool_search to activate" if deferred else ""
            lines.append(f"{status.name}: connected ({status.tools} tools{note})")
        elif status.state == "disabled":
            lines.append(f"{status.name}: disabled")
        elif status.state == "auth_required":
            lines.append(status.auth_hint)
        else:
            lines.append(f"{status.name}: failed — {status.error}")
    app.feed.info("\n".join(lines))
