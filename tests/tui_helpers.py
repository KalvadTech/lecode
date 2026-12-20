"""Shared builders for tests that drive the interactive TUI."""

from __future__ import annotations

import asyncio
from io import StringIO
from typing import Any, ClassVar

from rich.console import Console
from tests.fakes import FakeProvider, sample_catalog

from lecode.agent.builder import build_runtime
from lecode.config.models import Config
from lecode.providers.types import Done, TokenDelta
from lecode.session.storage import SessionStore
from lecode.tui.app import TuiApp


def build_tui_app(
    tmp_path,
    provider: Any,
    config: Config,
    *,
    session_name: str = "s",
    catalog: Any = None,
    read_only: bool = False,
) -> tuple[TuiApp, StringIO]:
    """A TuiApp over ``provider`` in a new session, with a recorded console."""
    store = SessionStore()
    session = store.create(session_name, tmp_path, model=config.llm.model)
    runtime = build_runtime(config, tmp_path, session=session, store=store, read_only=read_only)
    out = StringIO()
    console = Console(record=True, file=out, width=200)
    app = TuiApp(config, runtime, provider, session, store, console=console, catalog=catalog)
    return app, out


def make_app(tmp_path, monkeypatch, script, config=None, read_only=False):
    """A TuiApp over a FakeProvider with a recorded console."""
    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LECODE_SKILLS_DIR", str(tmp_path / "global-skills"))
    monkeypatch.chdir(tmp_path)
    config = config or Config()
    config.notifications.enabled = False  # never play sounds in tests
    provider = FakeProvider(script)
    app, out = build_tui_app(
        tmp_path,
        provider,
        config,
        session_name="test-session",
        catalog=sample_catalog(),
        read_only=read_only,
    )
    return app, provider, out


class BlockingProvider:
    """Streams nothing until ``release`` is set; then a short answer."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.release = asyncio.Event()
        self.blocked = True

    def stream_chat(self, messages, model, tools=None, **kwargs):
        self.requests.append({"messages": [dict(m) for m in messages], "model": model})
        return self._stream()

    async def _stream(self):
        if self.blocked:
            await self.release.wait()
        yield TokenDelta(text="done")
        yield Done(finish_reason="stop")


def make_blocking_app(tmp_path, monkeypatch, config=None, read_only=False):
    app, _, out = make_app(tmp_path, monkeypatch, [], config=config, read_only=read_only)
    provider = BlockingProvider()
    app._runner.provider = provider
    return app, provider, out


async def wait_for(cond, timeout=5.0):
    """Poll ``cond`` until true; fail the test on timeout."""
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met within timeout")


class FakeTui:
    """Records construction args; ``run`` does nothing and exits 0."""

    instances: ClassVar[list[FakeTui]] = []

    def __init__(self, config, runtime, provider, session, store, **kwargs):
        self.config = config
        self.runtime = runtime
        self.session = session
        FakeTui.instances.append(self)

    async def run(self) -> int:
        return 0

    def attach_worktree(self, manager, info, original_cwd) -> None:
        self.worktree = info


def _name_prompt(value):
    async def _prompt(store, **kwargs):
        return value

    return _prompt
