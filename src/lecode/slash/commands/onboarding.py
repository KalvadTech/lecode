"""Init, tutor, review, notifications, and system-prompt commands."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from lecode.context.resources import load_text
from lecode.extras.proc import run_proc
from lecode.slash.commands._common import _busy, _clip, _refused_under_safe
from lecode.tui.input import open_in_editor

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


# -- onboarding & docs-ish commands -----------------------------------------------


AGENTS_MD_SKELETON = """\
# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

<!-- One paragraph: what this is, the stack, the rough layout. -->

## Build & test

- install: `…`
- test: `…`
- lint: `…`

## Conventions

<!-- Code style, naming, where things live, what to avoid. -->

## Guardrails

- Never commit or push without being asked.
- Keep changes minimal and covered by tests.
"""


async def cmd_init(app: TuiApp, args: list[str]) -> None:
    """``/init``: write a starter AGENTS.md in the cwd (never overwrites)."""
    if _refused_under_safe(app, "/init", "it writes AGENTS.md"):
        return
    path = app.runtime.ctx.cwd / "AGENTS.md"
    if path.exists():
        app.feed.error(f"AGENTS.md already exists: {path}")
        return
    path.write_text(AGENTS_MD_SKELETON, encoding="utf-8")
    app.feed.info(f"wrote {path} — fill in the placeholders for this project")


#: ``/tutor`` static topic map — built-in help text, no LLM call.
TUTOR_TOPICS: dict[str, str] = {
    "sessions": (
        "Sessions persist to disk as JSONL. /new starts one, /resume switches "
        "(or --delete), /rename renames, /undo and /rewind walk history back, "
        "/compact summarizes old context, /handoff seeds a fresh session."
    ),
    "permissions": (
        "Two modes: yolo (default, everything allowed) and readonly (read-class "
        "tools only); switch with /mode or /toggle. Rules in [permissions.rules] "
        "allow/ask/deny are glob or regex, last match wins, deny "
        "always wins but is not a sandbox. Repeat identical calls escalate (doom-loop guard)."
    ),
    "worktrees": (
        "/worktree <name> moves the session into an isolated git worktree+branch; "
        "/wt-merge merges it back (conflicts listed), /wt-exit returns without "
        "merging. --worktree <name> does this from the CLI."
    ),
    "loop": (
        "/loop <plan.md> [max] iterates the agent over a markdown checklist until "
        "every box is ticked; /loop stop cancels. CLI: --loop plan.md with "
        "--loop-cmd '<verify command>' feeding output into the next iteration."
    ),
    "chain": "/chain <topic> runs brainstorm → plan → code → review as one turn.",
    "mcp": (
        "MCP servers are configured under [mcp.servers] (stdio, http, or sse). "
        "/mcp shows state; /mcp enable|disable <name> adds or drops a server's "
        "tools for this session (session-scoped; enabled = false in the config "
        "is the persistent path); /mcp tools|reconnect|auth|login|logout "
        '<name>. Remote servers with auth = "oauth" log in via /mcp auth '
        "(opens your browser once; credentials are reused afterwards; "
        "/mcp login forces a fresh login). Tools appear as mcp:<server>:<tool>."
    ),
    "memory": (
        "Persistent markdown memory: MEMORY.md (auto-injected), daily logs, "
        "scratchpad, named notes, and source-linked fact/session recall. "
        "/memory help lists read commands; the agent uses the "
        "memory_* tools. Disable with [memory] enabled = false."
    ),
    "hooks": (
        "Lifecycle hooks ([hooks] event = commands) wrap tool calls and events; "
        "they can only narrow permission verdicts. /hooks lists them, "
        "--hooks-test dry-runs the pipeline. See docs/hooks.md."
    ),
    "agents": (
        "Custom agents are markdown files (~/.config/lecode/agents, .lecode/agents) "
        "with model/prompt/permission overlays. Tab cycles build/plan; @mention or "
        "the task tool invokes subagents. /agents lists them."
    ),
}


async def cmd_tutor(app: TuiApp, args: list[str]) -> None:
    """``/tutor <topic>``: built-in explainer for one lecode feature."""
    if not args:
        app.feed.info("usage: /tutor <topic> — topics: " + ", ".join(sorted(TUTOR_TOPICS)))
        return
    text = TUTOR_TOPICS.get(args[0])
    if text is None:
        app.feed.error(f"unknown topic: {args[0]} (topics: {', '.join(sorted(TUTOR_TOPICS))})")
        return
    app.feed.info(text)


#: Cap on the diff/file content ``/review`` sends.
REVIEW_CONTENT_CAP = 50_000


async def cmd_review(app: TuiApp, args: list[str]) -> None:
    """``/review [file…]``: review the working-tree diff, or the listed files."""
    if _busy(app):
        return
    cwd = app.runtime.ctx.cwd
    if args:
        parts = []
        for name in args:
            path = Path(name)
            if not path.is_absolute():
                path = cwd / path
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as e:
                app.feed.error(f"cannot read {name}: {e}")
                return
            parts.append(f"### {name}\n\n```\n{_clip(text, REVIEW_CONTENT_CAP)}\n```")
        subject = "these files:\n\n" + "\n\n".join(parts)
    else:
        result = await run_proc(["git", "diff", "HEAD"], cwd=cwd, timeout=10)
        if result.exit_code != 0:
            result = await run_proc(["git", "diff"], cwd=cwd, timeout=10)
        if result.exit_code != 0:
            app.feed.error("not a git repository — or pass files: /review <file>…")
            return
        diff = result.stdout.strip()
        if not diff:
            app.feed.info("nothing to review (working tree matches HEAD)")
            return
        subject = f"this git diff:\n\n```diff\n{_clip(diff, REVIEW_CONTENT_CAP)}\n```"
    persona = load_text("prompts", "personas/reviewer.md", cwd).strip()
    app.submit_prompt(f"{persona}\n\nReview {subject}")


async def cmd_notifications(app: TuiApp, args: list[str]) -> None:
    """``/notifications [on|off]``: show or toggle notifications."""
    cfg = app.config.notifications
    if args:
        if args[0] not in ("on", "off"):
            app.feed.error("usage: /notifications [on|off]")
            return
        cfg.enabled = args[0] == "on"
        app.feed.info(f"notifications: {args[0]} (session only — edit config to persist)")
        return
    app.feed.info(
        f"notifications: {'on' if cfg.enabled else 'off'} · volume {cfg.volume} · "
        f"finish {'on' if cfg.on_finish else 'off'}, "
        f"error {'on' if cfg.on_error else 'off'}, "
        f"approval {'on' if cfg.on_approval else 'off'}"
    )


async def cmd_prompt(app: TuiApp, args: list[str]) -> None:
    """``/prompt``: print the assembled system prompt for this session."""
    app.feed.info(app.runtime.system_prompt)


async def cmd_editsys(app: TuiApp, args: list[str]) -> None:
    """``/editsys``: edit the base system prompt in $EDITOR; the save
    becomes this session's ``llm.system_prompt.custom`` override."""
    from lecode.agent.prompts import base_prompt

    edited = await open_in_editor(base_prompt(app.config, app.runtime.ctx.cwd).rstrip("\n"))
    if edited is None:
        app.feed.info("unchanged (editor closed without edits, or $EDITOR unset)")
        return
    app.config.llm.system_prompt.custom = edited
    app.reload_history()  # recomputes the live prompt and replaces history[0]
    app.feed.info("system prompt overridden for this session")
