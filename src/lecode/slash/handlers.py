"""Slash-command registry assembly.

Handlers live in :mod:`lecode.slash.commands`, one module per feature group.
Each handler is ``async (app, args) -> None``: it renders through
``app.feed`` and mutates app/session state via the app's public seams
(:class:`~lecode.tui.app.TuiApp`). Commands whose features land in later
phases (MCP, worktrees, loop, export, …) are registered as stubs that say
so. Pickers are inline numbered lists — no dialogs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lecode.slash.catalog import BUILTIN_COMMANDS
from lecode.slash.commands.completions import _ARG_COMPLETIONS
from lecode.slash.commands.content import (
    cmd_add,
    cmd_btw,
    cmd_copy,
    cmd_drop,
    cmd_drop_all,
    cmd_export,
    cmd_import,
    cmd_share,
)
from lecode.slash.commands.help import cmd_help, cmd_quit, cmd_welcome
from lecode.slash.commands.interface import (
    _AGENT_USAGE,
    cmd_agent,
    cmd_agents,
    cmd_doctor,
    cmd_hooks,
    cmd_memory,
    cmd_queue,
    cmd_runs,
    cmd_tasks,
)
from lecode.slash.commands.model import (
    cmd_model,
    cmd_model_subagent,
    cmd_models,
    cmd_models_subagent,
    cmd_permissions,
    cmd_pierre,
    cmd_thinking,
    cmd_toggle,
)
from lecode.slash.commands.onboarding import (
    cmd_editsys,
    cmd_init,
    cmd_notifications,
    cmd_prompt,
    cmd_review,
    cmd_tutor,
)
from lecode.slash.commands.sessions import (
    cmd_clear,
    cmd_compact,
    cmd_handoff,
    cmd_history,
    cmd_new,
    cmd_redo,
    cmd_rename,
    cmd_resume,
    cmd_retry,
    cmd_rewind,
    cmd_session,
    cmd_undo,
)
from lecode.slash.commands.status import cmd_status
from lecode.slash.commands.workflow import (
    cmd_chain,
    cmd_loop,
    cmd_mcp,
    cmd_worktree,
    cmd_wt_exit,
    cmd_wt_merge,
)
from lecode.slash.registry import (
    CommandRegistry,
    SlashCommand,
)

if TYPE_CHECKING:
    from lecode.context.skills import SkillRegistry
    from lecode.tui.app import TuiApp

STUB_MESSAGE = "/{name} is not yet available — it lands in a later release"


# -- registry assembly -----------------------------------------------------------

_HANDLERS = {
    "new": cmd_new,
    "clear": cmd_clear,
    "resume": cmd_resume,
    "session": cmd_session,
    "status": cmd_status,
    "undo": cmd_undo,
    "redo": cmd_redo,
    "rewind": cmd_rewind,
    "retry": cmd_retry,
    "rename": cmd_rename,
    "history": cmd_history,
    "quit": cmd_quit,
    "exit": cmd_quit,
    "handoff": cmd_handoff,
    "compact": cmd_compact,
    "model": cmd_model,
    "models": cmd_models,
    "model-subagent": cmd_model_subagent,
    "models-subagent": cmd_models_subagent,
    "thinking": cmd_thinking,
    "reasoning": cmd_thinking,
    "permissions": cmd_permissions,
    "mode": cmd_permissions,
    "toggle": cmd_toggle,
    "memory": cmd_memory,
    "hooks": cmd_hooks,
    "agents": cmd_agents,
    "queue": cmd_queue,
    "runs": cmd_runs,
    "agent": cmd_agent,
    "tasks": cmd_tasks,
    "btw": cmd_btw,
    "copy": cmd_copy,
    "help": cmd_help,
    "welcome": cmd_welcome,
    "pierre": cmd_pierre,
    "add": cmd_add,
    "drop": cmd_drop,
    "drop-all": cmd_drop_all,
    "export": cmd_export,
    "import": cmd_import,
    "share": cmd_share,
    "worktree": cmd_worktree,
    "wt-merge": cmd_wt_merge,
    "wt-exit": cmd_wt_exit,
    "loop": cmd_loop,
    "chain": cmd_chain,
    "mcp": cmd_mcp,
    "init": cmd_init,
    "tutor": cmd_tutor,
    "review": cmd_review,
    "notifications": cmd_notifications,
    "prompt": cmd_prompt,
    "compress": cmd_compact,
    "editsys": cmd_editsys,
    "doctor": cmd_doctor,
}

#: Usage hints shown by ``/help <name>``.
ARG_HINTS = {
    "new": "[name]",
    "resume": "[name-or-id] | --delete <name-or-id>",
    "rewind": "[seq]",
    "rename": "<name>",
    "handoff": "[name]",
    "model": "[model]",
    "model-subagent": "[model]",
    "thinking": "[auto|none|low|medium|high|...]",
    "reasoning": "[auto|none|low|medium|high|...]",
    "permissions": "[mode]",
    "mode": "[mode]",
    "memory": "[show|edit|search|log|notes|facts|recall|read]",
    "btw": "<text>",
    "help": "[command]",
    "add": "<path>…",
    "drop": "[n|name]",
    "export": "[path]",
    "import": "<path>",
    "worktree": "<name>",
    "wt-exit": "[--delete] [--force]",
    "loop": "<plan-file> [max-iterations]",
    "chain": "<topic>",
    "mcp": "[enable|disable|tools|reconnect|auth|login|logout <name>]",
    "tutor": "<topic>",
    "review": "[file…]",
    "notifications": "[on|off]",
    "runs": "[number|id]",
    "agent": _AGENT_USAGE,
}


def _make_stub(name: str):
    """A 'not yet available' handler for later-phase commands."""

    async def handler(app: TuiApp, args: list[str], _name: str = name) -> None:
        app.feed.info(STUB_MESSAGE.format(name=_name))

    return handler


def build_registry(skills: SkillRegistry | None = None) -> CommandRegistry:
    """The default registry: catalog commands + skill-registered commands.

    Commands without a Phase 9 handler are registered as stubs.
    """
    registry = CommandRegistry()
    for name, description in BUILTIN_COMMANDS:
        handler = _HANDLERS.get(name) or _make_stub(name)
        completions, empty_hint = _ARG_COMPLETIONS.get(name, (None, None))
        registry.register(
            SlashCommand(
                name,
                description,
                handler,
                arg_hint=ARG_HINTS.get(name),
                arg_completions=completions,
                arg_empty_hint=empty_hint,
            )
        )
    if skills is not None:
        registry.register_skills(skills)
    return registry
