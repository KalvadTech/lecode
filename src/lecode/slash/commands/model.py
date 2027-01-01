"""Model, thinking, permission, and Pierre commands."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, get_args

from lecode.config.models import PermissionMode
from lecode.providers.catalog import (
    AmbiguousModelError,
    ModelNotFoundError,
)
from lecode.providers.thinking import describe_thinking, thinking_levels
from lecode.tui.statusline import human_tokens

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


# -- model / provider / thinking -------------------------------------------------


async def cmd_model(app: TuiApp, args: list[str]) -> None:
    """``/model [ref]``: show or switch the model (id, unique prefix, name)."""
    if not args:
        current = app.config.llm.model
        try:
            info = app.catalog.get(current)
        except ModelNotFoundError:
            app.feed.info(f"model: {current} (not in catalog)")
            return
        app.feed.info(
            f"model: {info.id} ({info.name}) — ctx {human_tokens(info.context_window)} · "
            f"${info.pricing.prompt}/M in · ${info.pricing.completion}/M out"
        )
        return
    ref = " ".join(args)
    try:
        info = app.catalog.get(ref)
    except AmbiguousModelError as e:
        app.feed.error(str(e))
        return
    except ModelNotFoundError:
        app.feed.error(f"unknown model: {ref} (see /models, or /models-add {ref})")
        return
    app.config.llm.model = info.id
    app.runner.model = info.id
    app.store.set_model(app.session, info.id)
    app.status.model = info.id
    app.status.context_window = info.context_window
    app.refresh()
    app.feed.info(f"model: {info.id}")
    if (level := app.config.llm.thinking) not in thinking_levels(info.id, app.catalog):
        app.set_thinking("auto")
        shown = describe_thinking("auto", info.id, app.catalog)
        app.feed.info(f"thinking: {shown} ({level} is not available for this model)")


def _is_hidden(model_id: str, hidden: list[str]) -> bool:
    return any(model_id == h or model_id.startswith(h) for h in hidden)


async def cmd_models(app: TuiApp, args: list[str]) -> None:
    """``/models``: the catalog table, minus ``ui.hidden_models`` entries."""
    entries = [e for e in app.catalog.all() if not _is_hidden(e.id, app.config.ui.hidden_models)]
    app.feed.models(entries, marked_id=app.config.llm.model, marker="(current)")


async def cmd_model_subagent(app: TuiApp, args: list[str]) -> None:
    """``/model-subagent [model]``: show or set the subagent model override
    (session-scoped, in-memory); ``default`` resets to inheriting the main
    model. Agent frontmatter ``model:`` still wins over this override."""
    current = app.config.agent.subagent_model
    if not args:
        if current is None:
            app.feed.info(f"subagent model: (inherits main: {app.config.llm.model})")
        else:
            app.feed.info(f"subagent model: {current}")
        return
    ref = " ".join(args)
    if ref == "default":
        app.config.agent.subagent_model = None
        app.feed.info(f"subagent model: (inherits main: {app.config.llm.model})")
        return
    try:
        info = app.catalog.get(ref)
    except AmbiguousModelError as e:
        app.feed.error(str(e))
        return
    except ModelNotFoundError:
        app.feed.error(f"unknown model: {ref} (see /models-subagent)")
        return
    app.config.agent.subagent_model = info.id
    app.feed.info(f"subagent model: {info.id}")


async def cmd_models_subagent(app: TuiApp, args: list[str]) -> None:
    """``/models-subagent``: the catalog table, marking the effective subagent model."""
    effective = app.config.agent.subagent_model or app.config.llm.model
    entries = [e for e in app.catalog.all() if not _is_hidden(e.id, app.config.ui.hidden_models)]
    app.feed.models(entries, marked_id=effective, marker="(subagent)")
    app.feed.info("set: /model-subagent <model> · reset: /model-subagent default")


async def cmd_thinking(app: TuiApp, args: list[str]) -> None:
    """``/thinking [level]``: show/set the reasoning effort (next turns)."""
    model = app.config.llm.model
    levels = thinking_levels(model, app.catalog)
    if not args:
        shown = describe_thinking(app.config.llm.thinking, model, app.catalog)
        app.feed.info(f"thinking: {shown} (one of: {', '.join(levels)})")
        return
    level = args[0].lower()
    if level not in levels:
        app.feed.error(f"unknown thinking level: {level} (one of: {', '.join(levels)})")
        return
    app.set_thinking(level)
    shown = describe_thinking(app.config.llm.thinking, model, app.catalog)
    app.feed.info(f"thinking: {shown} (applies from the next turn)")


# -- permissions ------------------------------------------------------------------

PERMISSION_MODES = get_args(PermissionMode)


async def cmd_permissions(app: TuiApp, args: list[str]) -> None:
    """``/permissions [mode]``: show or switch the permission mode."""
    if not args:
        checker = app.runtime.ctx.permission_checker
        rules = app.config.permissions.rules
        counts = " · ".join(
            f"{sum(len(v) for v in table.values())} {kind}"
            for kind, table in (("allow", rules.allow), ("ask", rules.ask), ("deny", rules.deny))
        )
        session_perms = app.runtime.ctx.session_perms
        grants = len(session_perms.grants) if session_perms is not None else 0
        app.feed.info(
            f"permission mode: {checker.mode} (modes: {', '.join(PERMISSION_MODES)})\n"
            f"rules: {counts} · session grants: {grants}"
        )
        return
    mode = args[0]
    if mode not in PERMISSION_MODES:
        app.feed.error(f"unknown mode: {mode} (modes: {', '.join(PERMISSION_MODES)})")
        return
    _switch_permission_mode(app, cast(PermissionMode, mode))


def _switch_permission_mode(app: TuiApp, mode: PermissionMode) -> None:
    app.set_permission_mode(mode)
    checker = app.runtime.ctx.permission_checker
    if checker.hard_read_only:
        app.feed.info("permission mode: readonly (kept read-only by --safe)")
    elif checker.mode != mode:
        app.feed.info(
            f"permission mode: {mode} (the {app.runtime.agent_name} agent stays read-only)"
        )
    else:
        app.feed.info(f"permission mode: {mode}")


async def cmd_toggle(app: TuiApp, args: list[str]) -> None:
    """``/toggle``: cycle the readonly ↔ yolo pair."""
    current = app.runtime.ctx.permission_checker.mode
    mode = "readonly" if current == "yolo" else "yolo"
    _switch_permission_mode(app, mode)


# -- pierre ---------------------------------------------------------------------


async def cmd_pierre(app: TuiApp, args: list[str]) -> None:
    """``/pierre``: status, or tune the post-task reviewer (session-scoped)."""
    cfg = app.config.pierre
    if not args:
        app.feed.info(
            f"pierre: {'on' if cfg.enabled else 'off'} · model: {cfg.model or app.config.llm.model}"
        )
        return
    sub = args[0]
    if sub == "on":
        if not cfg.model:
            app.feed.error("pierre: no reviewer model set — pick one: /pierre model <id>")
            return
        if cfg.model == app.config.llm.model:
            app.feed.error(
                f"pierre: the reviewer must differ from the main model ({cfg.model})"
                " — pick another: /pierre model <id>"
            )
            return
        cfg.enabled = True
        app.feed.info(f"pierre: on — every finished task gets reviewed by {cfg.model}")
    elif sub == "off":
        cfg.enabled = False
        app.feed.info("pierre: off")
    elif sub == "model":
        if len(args) < 2:
            app.feed.error("usage: /pierre model <model-id>")
            return
        cfg.model = " ".join(args[1:])
        app.feed.info(f"pierre model: {cfg.model}")
    else:
        app.feed.error("usage: /pierre [on|off|model <id>]")
