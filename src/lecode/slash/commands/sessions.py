"""Session commands: new, resume, undo, rewind, compact, ..."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lecode.session.compaction import COMPACT_KEEP_TAIL, compact_session
from lecode.session.handoff import handoff as handoff_session
from lecode.session.naming import auto_name, unique_name, validate_name
from lecode.session.stats import session_stats
from lecode.session.storage import AmbiguousSessionError, SessionInUseError, SessionNotFoundError
from lecode.slash.commands._common import _ask_name, _busy, _clip, _text_of
from lecode.tui.statusline import format_cost

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


#: Message seqs listed by ``/rewind`` without an argument.
REWIND_LIST_LIMIT = 10

#: Messages shown by ``/history``.
HISTORY_LIMIT = 30


# -- sessions -----------------------------------------------------------------


async def cmd_new(app: TuiApp, args: list[str]) -> None:
    """``/new [name]``: start a fresh session and switch to it."""
    if _busy(app):
        return
    if args:
        wanted = " ".join(args)
        if (error := validate_name(wanted)) is not None:
            app.feed.error(error)
            return
        name = unique_name(wanted, app.store)
        auto_title = False
    else:
        name = auto_name(app.store)
        auto_title = True
    session = app.store.create(
        name, app.runtime.ctx.cwd, model=app.config.llm.model, auto_title=auto_title
    )
    if app.switch_session(session):
        app.feed.info(f"new session: {session.name}")


async def cmd_clear(app: TuiApp, args: list[str]) -> None:
    """``/clear``: drop the in-memory conversation (a marker event keeps the
    file intact; replay starts after it)."""
    app.store.append_event(app.session, "clear")
    app.reload_history()
    app.feed.info("conversation cleared (history kept on disk)")


async def cmd_resume(app: TuiApp, args: list[str]) -> None:
    """``/resume [ref]``: switch sessions; no arg lists them, ``--delete``
    removes one. Only sessions created in the current folder are considered.
    Resolution: id, unique id prefix, exact name, ``latest``."""
    cwd = app.runtime.ctx.cwd
    if _busy(app):
        return
    if args and args[0] == "--delete":
        _delete_session(app, args[1:])
        return
    if args:
        ref = " ".join(args)
        try:
            meta = app.store.resolve(ref, cwd=cwd)
        except (SessionNotFoundError, AmbiguousSessionError) as e:
            app.feed.error(str(e))
            return
        if meta.id == app.session.id:
            app.feed.info("already in this session")
            return
        session = app.store.open(meta.id)
        if app.switch_session(session):
            app.feed.info(f"resumed session: {session.name}")
        return
    sessions = app.store.list_sessions(cwd)
    if not sessions:
        app.feed.info("(no sessions in this folder)")
        return
    lines = []
    for index, meta in enumerate(sessions, 1):
        marker = " (current)" if meta.id == app.session.id else ""
        pid = app.store.lock_holder(meta.id)
        in_use = f" — in use (pid {pid})" if pid else ""
        lines.append(f"{index}. {meta.name}{marker} — {meta.id} — {meta.created_at}{in_use}")
    lines.append("")
    lines.append("switch: /resume <name-or-id> · delete: /resume --delete <name-or-id>")
    app.feed.info("\n".join(lines))


def _delete_session(app: TuiApp, args: list[str]) -> None:
    if not args:
        app.feed.error("usage: /resume --delete <name-or-id>")
        return
    ref = " ".join(args)
    try:
        meta = app.store.resolve(ref, cwd=app.runtime.ctx.cwd)
    except (SessionNotFoundError, AmbiguousSessionError) as e:
        app.feed.error(str(e))
        return
    if meta.id == app.session.id:
        app.feed.error("cannot delete the current session")
        return
    if (pid := app.store.lock_holder(meta.id)) is not None:
        app.feed.error(f"session '{meta.name}' is open in another lecode process (pid {pid})")
        return
    try:
        app.store.delete(meta.id)
    except (SessionInUseError, SessionNotFoundError) as e:
        app.feed.error(str(e))
        return
    app.feed.info(f"deleted session: {meta.name}")


async def cmd_session(app: TuiApp, args: list[str]) -> None:
    """``/session``: metadata plus token/cost stats."""
    session = app.session
    stats = session_stats(app.store, session)
    input_tokens, output_tokens, cost_usd, incomplete = app.current_session_usage()
    roles = " · ".join(f"{role} x{count}" for role, count in sorted(stats.role_counts.items()))
    lines = [
        f"session: {session.name} ({session.id})",
        f"cwd: {session.meta.cwd}",
        f"created: {stats.created_at}"
        + (f" · last active: {stats.last_active}" if stats.last_active else ""),
        f"agent: {session.meta.agent} · model: {session.meta.model or app.config.llm.model}",
        f"messages: {stats.message_count} ({roles or 'none'})"
        f" · tombstones: {stats.tombstone_count}",
        f"tokens: {input_tokens} in / {output_tokens} out"
        f" · cost {format_cost(cost_usd, incomplete=incomplete)}"
        + (" (incomplete)" if incomplete else ""),
    ]
    app.feed.info("\n".join(lines))


async def cmd_undo(app: TuiApp, args: list[str]) -> None:
    """``/undo``: hide the last user turn (tombstone; redoable)."""
    if app.store.undo(app.session) is None:
        app.feed.info("nothing to undo")
        return
    app.reload_history()
    app.feed.info("undid the last user turn")


async def cmd_redo(app: TuiApp, args: list[str]) -> None:
    """``/redo``: cancel the most recent undo."""
    if not app.store.redo(app.session):
        app.feed.info("nothing to redo")
        return
    app.reload_history()
    app.feed.info("restored the undone turn")


async def cmd_rewind(app: TuiApp, args: list[str]) -> None:
    """``/rewind [seq]``: no arg lists recent user turns; with a seq, hides
    everything after it (a restore point is recorded first)."""
    if not args:
        turns = [m for m in app.store.load_messages(app.session) if m.role == "user"]
        if not turns:
            app.feed.info("(no turns yet)")
            return
        lines = ["recent turns:"]
        for record in turns[-REWIND_LIST_LIMIT:]:
            lines.append(f"  seq {record.seq}: {_clip(_text_of(record.message), 60)}")
        lines.append("rewind: /rewind <seq> — hides everything after that turn")
        app.feed.info("\n".join(lines))
        return
    try:
        seq = int(args[0])
    except ValueError:
        app.feed.error("usage: /rewind <seq>")
        return
    visible = app.store.load_messages(app.session)
    if not any(m.seq == seq for m in visible):
        app.feed.error(f"no visible message with seq {seq}")
        return
    hidden = sum(1 for m in visible if m.seq > seq)
    app.store.rewind_to(app.session, seq)
    app.reload_history()
    app.feed.info(f"rewound to seq {seq} ({hidden} message(s) hidden; restore point recorded)")


async def cmd_retry(app: TuiApp, args: list[str]) -> None:
    """``/retry``: undo the last turn and re-run its user prompt."""
    if _busy(app):
        return
    messages = app.store.load_messages(app.session)
    last_user = next((m for m in reversed(messages) if m.role == "user"), None)
    if last_user is None:
        app.feed.info("nothing to retry")
        return
    content = last_user.message.get("content")
    if not isinstance(content, str):
        app.feed.error("cannot retry a non-text message")
        return
    app.store.undo(app.session)
    app.reload_history()
    app.submit_prompt(content)


async def cmd_rename(app: TuiApp, args: list[str]) -> None:
    """``/rename <name>``: validate, deduplicate, append a rename event."""
    if not args:
        app.feed.error("usage: /rename <name>")
        return
    wanted = " ".join(args)
    if (error := validate_name(wanted)) is not None:
        app.feed.error(error)
        return
    if wanted.strip() == app.session.name:
        app.feed.info(f"already named: {app.session.name}")
        return
    app.session.auto_title = False
    name = unique_name(wanted, app.store)
    app.store.rename(app.session, name)
    app.status.session_name = name
    app.refresh()
    app.feed.info(f"renamed to: {name}")


async def cmd_history(app: TuiApp, args: list[str]) -> None:
    """``/history``: the session's messages, one compact line each."""
    messages = app.store.load_messages(app.session)
    if not messages:
        app.feed.info("(empty session)")
        return
    lines = []
    for record in messages[-HISTORY_LIMIT:]:
        text = _clip(_text_of(record.message) or "(tool calls)", 72)
        lines.append(f"{record.seq:>4} {record.role:<9} {text}")
    app.feed.info("\n".join(lines))


async def cmd_handoff(app: TuiApp, args: list[str]) -> None:
    """``/handoff [name]``: seed a fresh session with a brief of this one."""
    if _busy(app):
        return
    if args:
        name = " ".join(args)
    else:
        name = await _ask_name(app)
        if name is None:
            return
    try:
        session = handoff_session(app.session, app.store, name)
    except ValueError as e:
        app.feed.error(str(e))
        return
    if app.switch_session(session):
        app.feed.info(f"handed off to: {session.name}")


async def cmd_compact(app: TuiApp, args: list[str]) -> None:
    """``/compact``: summarize all but the last few messages via the provider,
    then record a compaction event."""
    if app.turn_busy():
        app.feed.error("a turn is running; wait before /compact")
        return
    messages = app.store.visible_messages(app.session)
    if len(messages) <= COMPACT_KEEP_TAIL:
        app.feed.info("not enough history to compact")
        return
    older = len(messages) - COMPACT_KEEP_TAIL
    app.feed.info(f"compacting {older} messages…")
    summary = await compact_session(
        app.runner.provider,
        app.store,
        app.session,
        app.runner.model,
        hooks=app.runtime.hooks,
        config=app.config,
        catalog=app.catalog,
        ctx=app.runtime.ctx,
    )
    if summary is None:
        app.feed.error("compaction failed: no safe coverage, invalid summary, or sources changed")
        return
    app.reload_history()
    app.feed.info(f"compacted {older} messages into a {len(summary)}-char summary")
