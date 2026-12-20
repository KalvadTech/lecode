"""Attachment, export, import, and share commands."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from lecode.extras.export import ShareError, export_html, share_gist
from lecode.multimodal import format_size, load_attachment
from lecode.tui.clipboard import osc8_link

if TYPE_CHECKING:
    from lecode.tui.app import TuiApp


# -- multimodal attachments ---------------------------------------------------------


async def cmd_add(app: TuiApp, args: list[str]) -> None:
    """``/add <path…>``: attach image/audio/PDF files to the next submission."""
    if not args:
        app.feed.error("usage: /add <path>…")
        return
    for raw in args:
        path = Path(raw)
        if not path.is_absolute():
            path = app.runtime.ctx.cwd / path
        try:
            attachment = load_attachment(path)
        except (OSError, ValueError) as e:
            app.feed.error(str(e))
            continue
        app.attachments.add(attachment)
        app.feed.info(
            f"📎 {attachment.path.name} ({attachment.media_kind}, "
            f"{format_size(attachment.size_bytes)})"
        )


async def cmd_drop(app: TuiApp, args: list[str]) -> None:
    """``/drop <n|name>``: drop a pending attachment; no arg lists them."""
    if not args:
        attachments = app.attachments.list()
        if not attachments:
            app.feed.info("(no pending attachments)")
            return
        lines = [
            f"{i}. {a.path.name} ({a.media_kind}, {format_size(a.size_bytes)})"
            for i, a in enumerate(attachments, 1)
        ]
        app.feed.info("\n".join(lines))
        return
    dropped = app.attachments.drop(args[0])
    if dropped is None:
        app.feed.error(f"no such attachment: {args[0]} (see /drop)")
        return
    app.feed.info(f"dropped {dropped.path.name}")


async def cmd_drop_all(app: TuiApp, args: list[str]) -> None:
    """``/drop-all``: drop every pending attachment."""
    count = app.attachments.clear()
    app.feed.info(f"dropped {count} attachment(s)" if count else "(no pending attachments)")


async def cmd_btw(app: TuiApp, args: list[str]) -> None:
    """``/btw <text>``: a side note prepended to the next submission."""
    if not args:
        app.feed.error("usage: /btw <note>")
        return
    app.add_note(" ".join(args))
    app.feed.info("noted — included with your next message")


async def cmd_copy(app: TuiApp, args: list[str]) -> None:
    """``/copy``: last assistant response to the clipboard."""
    await app.copy_last_response()


# -- export / import / share -----------------------------------------------------


async def cmd_export(app: TuiApp, args: list[str]) -> None:
    """``/export [path]``: standalone HTML of the session (logical view)."""
    out = Path(" ".join(args)) if args else None
    if out is not None and not out.is_absolute():
        out = app.runtime.ctx.cwd / out
    try:
        path = export_html(app.session, app.store, out)
    except OSError as e:
        app.feed.error(f"export failed: {e}")
        return
    app.feed.info(f"exported: {path}")


async def cmd_import(app: TuiApp, args: list[str]) -> None:
    """``/import <path>``: validate and import a session JSONL file."""
    if not args:
        app.feed.error("usage: /import <path>")
        return
    path = Path(args[0])
    if not path.is_absolute():
        path = app.runtime.ctx.cwd / path
    try:
        session = app.store.import_session(path)
    except (OSError, ValueError) as e:
        app.feed.error(f"import failed: {e}")
        return
    app.feed.info(f"imported: {session.name} ({session.id}) — resume with /resume {session.id}")


async def cmd_share(app: TuiApp, args: list[str]) -> None:
    """``/share``: create a secret gist with the session JSONL + summary."""
    try:
        url = await share_gist(app.session, app.store)
    except ShareError as e:
        app.feed.error(str(e))
        return
    app.feed.info(f"shared: {osc8_link(url, url, no_color=app.config.ui.no_color)}")
