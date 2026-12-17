"""Help, welcome, and quit commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lecode.slash.registry import (
    AmbiguousCommandError,
    UnknownCommandError,
)

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


#: ``/help`` grouping (display order).
CATEGORIES: list[tuple[str, list[str]]] = [
    (
        "Sessions",
        [
            "new",
            "clear",
            "resume",
            "session",
            "undo",
            "redo",
            "rewind",
            "retry",
            "rename",
            "history",
            "handoff",
            "compact",
            "export",
            "import",
            "share",
        ],
    ),
    (
        "Model & provider",
        [
            "model",
            "models",
            "model-subagent",
            "models-subagent",
            "thinking",
            "reasoning",
        ],
    ),
    ("Permissions", ["permissions", "mode", "toggle"]),
    ("Worktrees", ["worktree", "wt-merge", "wt-exit"]),
    ("Power features", ["loop", "chain", "mcp", "review", "tasks", "runs", "agent"]),
    (
        "Interface",
        [
            "notifications",
            "copy",
            "queue",
            "btw",
            "help",
            "welcome",
            "tutor",
            "quit",
            "exit",
        ],
    ),
    (
        "Context & memory",
        [
            "memory",
            "hooks",
            "agents",
            "add",
            "drop",
            "drop-all",
            "prompt",
            "compress",
            "editsys",
            "init",
        ],
    ),
]

WELCOME_TEXT = """\
lecode — cheat sheet

  Enter            send · queue while the agent runs
  Shift-Enter      newline (Ctrl-J works everywhere)
  Alt-Enter        steer (priority queue)
  Ctrl-C           cancel turn / clear input / quit
  Ctrl-D           delete char / quit on empty input
  Tab              complete paths, or cycle agents on empty input
  Ctrl-G           open $EDITOR
  !cmd             run a shell command
  !!cmd            run a shell command and feed output to the model
  /command         slash commands (/help lists them)
  .persona text    one turn with a persona overlay
  @file / @agent   mention a file or agent

  /new /resume /session /undo /redo /rewind /retry /compact
  /model /thinking /permissions /memory /hooks /quit"""


# -- help / welcome / quit ---------------------------------------------------------


async def cmd_help(app: TuiApp, args: list[str]) -> None:
    """``/help [cmd]``: one command's usage, or the catalog grouped."""
    if args:
        try:
            command = app.commands.match(args[0])
        except UnknownCommandError:
            app.feed.error(f"unknown command: /{args[0]}")
            return
        except AmbiguousCommandError as e:
            app.feed.error(str(e))
            return
        hint = f" {command.arg_hint}" if command.arg_hint else ""
        app.feed.info(f"/{command.name}{hint} — {command.description}")
        return
    known: set[str] = set()
    lines = []
    for label, names in CATEGORIES:
        lines.append(f"{label}:")
        for name in names:
            command = app.commands.get(name)
            if command is None:
                continue
            known.add(name)
            lines.append(f"  /{name} — {command.description}")
    extra = [c for c in app.commands.list() if c.name not in known]
    if extra:
        lines.append("Skills:")
        lines += [f"  /{c.name} — {c.description}" for c in extra]
    lines.append("details: /help <command>")
    app.feed.info("\n".join(lines))


async def cmd_welcome(app: TuiApp, args: list[str]) -> None:
    """``/welcome``: the shortcuts cheat-sheet."""
    app.feed.info(WELCOME_TEXT)


async def cmd_quit(app: TuiApp, args: list[str]) -> None:
    """``/quit``/``/exit``: leave the chat."""
    app.request_quit()
