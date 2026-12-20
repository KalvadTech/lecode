"""Tests for the interactive TUI application and the CLI interactive path."""

from __future__ import annotations

import asyncio
import re
from io import StringIO

import pytest
from prompt_toolkit.formatted_text import to_formatted_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from tests.fakes import FakeProvider, sample_catalog
from tests.tui_helpers import (
    BlockingProvider,
    FakeTui,
    make_app,
    make_blocking_app,
    wait_for,
)
from typer.testing import CliRunner

from lecode.agent.builder import build_runtime
from lecode.cli import app as cli_app
from lecode.config.models import Config
from lecode.memory import MemoryStore, memory_root
from lecode.providers.catalog import Catalog
from lecode.providers.types import CompletedMessage
from lecode.session.storage import SessionStore
from lecode.tui.app import QUEUE_LIMIT, TuiApp
from lecode.tui.statusline import StatusLineState


class TitleProvider(FakeProvider):
    def __init__(self, title: str | None = "Fix login bug") -> None:
        super().__init__([{"text": "ok"}])
        self.title = title
        self.title_requests: list[list[dict]] = []

    async def complete(self, messages, model, **kwargs):
        self.title_requests.append([dict(m) for m in messages])
        return CompletedMessage(content=self.title or "")


class BlockingTitleProvider(TitleProvider):
    def __init__(self, title: str) -> None:
        super().__init__(title)
        self.release = asyncio.Event()

    async def complete(self, messages, model, **kwargs):
        self.title_requests.append([dict(m) for m in messages])
        await self.release.wait()
        return CompletedMessage(content=self.title or "")


# -- submissions / runner wiring --------------------------------------------


async def test_unknown_model_keeps_configured_window(tmp_path, monkeypatch):
    """A model outside the catalog falls back to the configured window."""
    config = Config()
    config.llm.model = "no/such-model"
    app, _, _ = make_app(tmp_path, monkeypatch, [], config=config)
    assert app.status.context_window == config.agent.context_window


def test_layout_is_chatbox_above_statusline(tmp_path, monkeypatch):
    """The input is a framed chatbox directly above the 3-line statusline;
    the frame's bottom border is the split between them. Conditional regions
    for streamed text and for the live agent roster/detail panel sit above
    the chatbox, and the themed picker panel anchors below the input for all
    trigger menus."""
    from prompt_toolkit.layout.containers import ConditionalContainer, Window, to_container
    from prompt_toolkit.widgets import Frame

    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        pt_app = app._build_app(input=inp, output=DummyOutput())
    assert isinstance(app._chatbox, Frame) and app._chatbox.body is app._input_area
    children = pt_app.layout.container.children
    assert len(children) == 5
    assert isinstance(children[0], ConditionalContainer)  # live stream region
    assert isinstance(children[1], ConditionalContainer)  # agent roster/detail panel
    assert children[2] is to_container(app._chatbox)  # Frame unwraps to its HSplit
    assert isinstance(children[3], ConditionalContainer)  # picker panel sizes to its rows
    assert isinstance(children[4], Window) and children[4].height == 2
    assert pt_app.full_screen is False


def test_live_region_renders_markdown_tail(tmp_path, monkeypatch):
    """Streamed text shows as Markdown (no raw ** or backticks), cut to the tail."""
    from prompt_toolkit.formatted_text import to_formatted_text

    from lecode.tui.app import LIVE_MAX_ROWS

    app, _, _ = make_app(tmp_path, monkeypatch, [])

    def shown() -> str:
        return "".join(part[1] for part in to_formatted_text(app._live_render()))

    app._live_write("some **bold** and `code`")
    assert "some bold and code" in shown()
    assert "**" not in shown() and "`" not in shown()
    app._live_write("".join(f"\n\nline {i}" for i in range(30)))
    rows = shown().split("\n")
    assert len(rows) <= LIVE_MAX_ROWS
    assert rows[-1].strip() == "line 29"
    app._live_clear()
    assert app._live_text == "" and app._live_cache is None


def test_roster_panel_renders_as_prompt_toolkit_text(tmp_path, monkeypatch):
    """A live run must not feed Rich Text into FormattedTextControl: its
    fragment cache hashes the fragments, and Rich Text is unhashable."""
    from prompt_toolkit.layout.controls import FormattedTextControl

    from lecode.agent.runner import LlmCall
    from lecode.extras.subagents import SubagentProgress

    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app._on_child_event(
        SubagentProgress(
            run_id="r1",
            agent="explore",
            description="Scan src",
            event=LlmCall(model="m", turn=1),
        )
    )
    for detail in (False, True):
        if detail:
            assert app.open_agent_run("r1") is True
        content = FormattedTextControl(app._roster_text).create_content(80, None)
        rendered = "".join(
            fragment[1] for i in range(content.line_count) for fragment in content.get_line(i)
        )
        assert "Scan src" in rendered


async def test_worker_focus_preserves_drafts_and_routes_composer(tmp_path, monkeypatch):
    app, _, _ = make_app(
        tmp_path,
        monkeypatch,
        [{"text": "initial"}, {"text": "follow-up"}],
    )
    manager = app.worker_manager
    assert manager is not None
    with create_pipe_input() as inp:
        app._build_app(input=inp, output=DummyOutput())
        worker = await manager.start(
            app.runtime.ctx,
            agent="explore",
            prompt="inspect this",
            origin="human",
            background=True,
        )
        await manager.wait(worker.id)
        app._input_area.buffer.text = "main draft"
        assert app.focus_worker(worker.id)
        app._input_area.buffer.text = "worker draft"
        assert app.focus_worker(None)
        assert app._input_area.text == "main draft"
        assert app.focus_worker(worker.id)
        assert app._input_area.text == "worker draft"
        await app._submit("follow up")
        assert (await manager.wait(worker.id)).final_text == "follow-up"
        assert "follow up" in [item["text"] for item in manager.pending(worker.id)] or any(
            message["content"] == "follow up"
            for message in app.store.load_for_model(worker.session)
        )
        notes = app.store.load_events(app.session, "worker_notification")
        assert any(
            note.get("kind") == "human_message"
            and note["worker_id"] == worker.id
            and note["content"] == "follow up"
            for note in notes
        )
    await manager.shutdown()


@pytest.mark.parametrize(
    "command",
    ["blocked follow-up", "/agent 1 send blocked follow-up", "/agent 1 resume blocked follow-up"],
)
async def test_focused_prompt_hook_denial_prevents_delivery(tmp_path, monkeypatch, command):
    config = Config()
    config.hooks = {"UserPromptSubmit": ['echo \'{"verdict":"deny","reason":"closed"}\'']}
    app, _, out = make_app(tmp_path, monkeypatch, [{"text": "initial"}], config=config)
    manager = app.worker_manager
    worker = await manager.start(
        app.runtime.ctx, agent="explore", prompt="initial", origin="human", background=True
    )
    await manager.wait(worker.id)
    before = app.store.load_for_model(worker.session)
    assert app.focus_worker(worker.id)
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text(command + "\r")
        await wait_for(lambda: "prompt blocked by hook: closed" in out.getvalue())
        assert app.store.load_for_model(worker.session) == before
        assert manager.pending(worker.id) == []
        assert not any(
            event.get("text") in {command, "blocked follow-up"}
            for event in app.store.load_events(app.session, "input")
        )
        assert not any(
            note.get("content") == "blocked follow-up"
            for note in app.store.load_events(app.session, "worker_notification")
        )
        inp.send_text("/quit\r")
        assert await task == 0


@pytest.mark.parametrize("route", ["main", "focused", "mention", "expanded", "send", "resume"])
async def test_human_dispatch_hooks_once_and_preserves_prompt(tmp_path, monkeypatch, route):
    import json

    config = Config()
    config.hooks = {"UserPromptSubmit": ["cat >> prompts.jsonl"]}
    app, provider, _ = make_app(tmp_path, monkeypatch, [{"text": "answer"}] * 2, config=config)
    if route in {"focused", "send", "resume"}:
        worker = await app.worker_manager.start(
            app.runtime.ctx, agent="explore", prompt="initial", origin="human", background=True
        )
        await app.worker_manager.wait(worker.id)
        app.focus_worker(worker.id)
    prompt = "@explore inspect" if route == "mention" else "expanded instructions"
    before = len(provider.requests)
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        if route == "expanded":
            app.submit_prompt(prompt, echo="/skill")
        elif route in {"send", "resume"}:
            inp.send_text(f"/agent 1 {route} {prompt}\r")
        else:
            inp.send_text(prompt + "\r")
        await wait_for(lambda: len(provider.requests) > before)
        sent = [m["content"] for m in provider.requests[-1]["messages"] if m["role"] == "user"]
        assert ("inspect" if route == "mention" else prompt) in sent
        hooks = [json.loads(line) for line in (tmp_path / "prompts.jsonl").read_text().splitlines()]
        assert [hook["prompt"] for hook in hooks] == ["inspect" if route == "mention" else prompt]
        inp.send_text("/quit\r")
        assert await task == 0


@pytest.mark.parametrize("deny", [False, True])
async def test_retry_hook_runs_before_undo_and_only_once(tmp_path, monkeypatch, deny):
    import json

    config = Config()
    config.hooks = {
        "UserPromptSubmit": [
            "cat >> prompts.jsonl; echo >> prompts.jsonl; "
            'if test -e deny; then echo \'{"verdict":"deny"}\'; fi'
        ]
    }
    app, _, out = make_app(
        tmp_path, monkeypatch, [{"text": "first"}, {"text": "retry"}], config=config
    )
    await app._submit("original prompt")
    await app._turn_task
    before = app.store.load_for_model(app.session)
    if deny:
        (tmp_path / "deny").touch()
    await app.handle_command("/retry")
    if deny:
        await wait_for(lambda: "prompt blocked by hook" in out.getvalue())
        assert app.store.load_for_model(app.session) == before
    else:
        await wait_for(
            lambda: "retry" in [m.get("content") for m in app.store.load_for_model(app.session)]
        )
    prompts = [
        json.loads(line)["prompt"] for line in (tmp_path / "prompts.jsonl").read_text().splitlines()
    ]
    assert prompts == ["original prompt", "original prompt"]


@pytest.mark.parametrize("command", ["go", ".reviewer go", "/review note.py"])
async def test_notes_hook_checks_composed_prompt_before_persistence(tmp_path, monkeypatch, command):
    import json

    config = Config()
    config.hooks = {
        "UserPromptSubmit": [
            'payload=$(cat); printf "%s\\n" "$payload" >> prompts.jsonl; '
            'case "$payload" in *BLOCKED*) echo \'{"verdict":"deny"}\' ;; esac'
        ]
    }
    app, provider, out = make_app(tmp_path, monkeypatch, [{"text": "unused"}], config=config)
    (tmp_path / "note.py").write_text("print('safe')\n")
    await app._submit("/btw BLOCKED")
    before = app.store.read_records(app.session)
    await app._submit(command)
    await wait_for(lambda: "prompt blocked by hook" in out.getvalue())
    assert not provider.requests
    assert app.store.read_records(app.session) == before
    assert app._pending_notes == ["BLOCKED"]
    prompts = [
        json.loads(line)["prompt"] for line in (tmp_path / "prompts.jsonl").read_text().splitlines()
    ]
    assert len(prompts) == 1
    if command.startswith("/review"):
        assert prompts[0].startswith("BLOCKED\n\n")
        assert "meticulous code reviewer" in prompts[0] and "print('safe')" in prompts[0]
    else:
        assert prompts == ["BLOCKED\n\ngo"]


@pytest.mark.parametrize("route", ["chain", "loop"])
@pytest.mark.parametrize("deny_after", [0, 1])
async def test_generated_prompts_are_guarded_at_each_submission(
    tmp_path, monkeypatch, route, deny_after
):
    import json

    config = Config()
    config.hooks = {
        "UserPromptSubmit": [
            'payload=$(cat); printf "%s\\n" "$payload" >> prompts.jsonl; '
            'case "$payload" in *BLOCKED*) echo \'{"verdict":"deny"}\' ;; esac'
        ]
    }
    app, provider, out = make_app(tmp_path, monkeypatch, [{"text": "BLOCKED"}] * 4, config=config)
    topic = "BLOCKED" if deny_after == 0 else "safe"
    plan = tmp_path / "plan.md"
    plan.write_text(f"- [ ] {topic}\n")
    if route == "loop" and deny_after:
        original = provider.stream_chat

        def stream_chat(*args, **kwargs):
            plan.write_text("- [ ] BLOCKED\n")
            return original(*args, **kwargs)

        monkeypatch.setattr(provider, "stream_chat", stream_chat)
    before = app.store.read_records(app.session)
    await app._submit(f"/chain {topic}" if route == "chain" else "/loop plan.md 3")
    await (app._turn_task if route == "chain" else app._loop_task)
    assert "prompt blocked by hook" in out.getvalue()
    assert len(provider.requests) == deny_after
    prompts = [
        json.loads(line)["prompt"] for line in (tmp_path / "prompts.jsonl").read_text().splitlines()
    ]
    assert len(prompts) == deny_after + 1
    for prompt, request in zip(prompts[:-1], provider.requests, strict=True):
        assert prompt == request["messages"][-1]["content"]
    assert "BLOCKED" in prompts[-1]
    if deny_after == 0:
        assert app.store.read_records(app.session) == before
    assert not any(
        m.get("role") == "user" and "BLOCKED" in m.get("content", "")
        for m in app.store.load_for_model(app.session)
    )


@pytest.mark.parametrize("state", ["running", "stopped", "completed"])
async def test_worker_focus_and_detail_follow_same_target_and_escape_parent(
    tmp_path, monkeypatch, state
):
    from dataclasses import replace

    app, _, _ = make_app(tmp_path, monkeypatch, [{"text": "answer A"}, {"text": "answer B"}])
    manager = app.worker_manager
    parent = await manager.start(app.runtime.ctx, agent="explore", prompt="A", origin="human")
    await manager.wait(parent.id)
    child_ctx = replace(app.runtime.ctx, extras={**app.runtime.ctx.extras, "worker_id": parent.id})
    if state != "completed":
        child_ctx.extras["provider"] = BlockingProvider()
    child = await manager.start(child_ctx, agent="explore", prompt="B", origin="human")
    if state == "completed":
        await manager.wait(child.id)
    else:
        await wait_for(lambda: bool(child_ctx.extras["provider"].requests))
        if state == "stopped":
            await manager.stop(child.id)
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        try:
            await wait_for(lambda: app._input_area is not None)
            app._input_area.buffer.text = "main draft"
            await app.handle_command("/agent 1")
            inp.send_text("/agent 2 focus\r")
            await wait_for(lambda: app._focused_worker_id == child.id)
            assert app.detail_run_id == app._focused_worker_id == child.id
            if state == "completed":
                assert "answer B" in str(app._roster_text())
            assert "answer A" not in str(app._roster_text())
            inp.send_text("child draft")
            await wait_for(lambda: app._input_area.text == "child draft")
            inp.send_text("\x1b")
            await wait_for(lambda: app._focused_worker_id == parent.id)
            assert app.detail_run_id == parent.id
            assert "answer A" in str(app._roster_text())
            inp.send_text("parent draft")
            await wait_for(lambda: app._input_area.text == "parent draft")
            inp.send_text("\x1b")
            await wait_for(lambda: app._focused_worker_id is None)
            assert app.detail_run_id is None
            assert app._input_area.text == "main draft"
            await app.handle_command("/agent 2 focus")
            assert app._input_area.text == "child draft"
            await app.handle_command("/agent 1")
            assert app.detail_run_id == app._focused_worker_id == parent.id
            assert app._input_area.text == "parent draft"
            inp.send_text("\x15")  # clear the draft before entering a command
            await wait_for(lambda: app._input_area.text == "")
            inp.send_text("/agent root\r")
            await wait_for(lambda: app._focused_worker_id is None, timeout=1)
            assert app.detail_run_id is None
            assert app._input_area.text == "main draft"
        finally:
            app.request_quit()
            await task


async def test_worker_detail_renders_persisted_child_transcript(tmp_path, monkeypatch):
    """Worker detail reads the child session, not just the bounded live trail."""
    (tmp_path / "note.txt").write_text("persisted tool result", encoding="utf-8")
    app, _, _ = make_app(
        tmp_path,
        monkeypatch,
        [
            {"tool_calls": [{"name": "read", "arguments": '{"path": "note.txt"}'}]},
            {"text": "persisted child answer"},
        ],
    )
    manager = app.worker_manager
    assert manager is not None
    worker = await manager.start(
        app.runtime.ctx,
        agent="explore",
        prompt="inspect the child transcript",
        origin="human",
        background=True,
    )
    await manager.wait(worker.id)

    assert app.open_agent_run(worker.id)
    detail = "".join(fragment[1] for fragment in to_formatted_text(app._roster_text()))
    assert "inspect the child transcript" in detail
    assert "read" in detail
    assert "persisted tool result" in detail
    assert "persisted child answer" in detail
    await manager.shutdown()


def _buffer(app):
    return app._input_area.buffer


def _command_texts(state) -> list[str]:
    return [c.text for c in state.completions]


async def test_slash_menu_opens_with_all_commands(tmp_path, monkeypatch):
    """Typing '/' at input start opens the dropdown with every command."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/")
        await wait_for(lambda: _buffer(app).complete_state is not None)
        texts = _command_texts(_buffer(app).complete_state)
        assert "/quit " in texts and "/queue " in texts
        assert len([t for t in texts if t.startswith("/model")]) > 1  # several model-* rows
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_prefix_filters_while_typing(tmp_path, monkeypatch):
    """'/cop' narrows to commands starting with 'cop'."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/cop")
        await wait_for(
            lambda: (
                _buffer(app).complete_state is not None
                and "/copy " in _command_texts(_buffer(app).complete_state)
            )
        )
        for text in _command_texts(_buffer(app).complete_state):
            assert text.lower().startswith("/cop")
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_enter_fills_without_submitting(tmp_path, monkeypatch):
    """Enter fills the first match; only a second Enter submits it."""
    app, provider, out = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/cop")
        await wait_for(
            lambda: (
                _buffer(app).complete_state is not None
                and "/copy " in _command_texts(_buffer(app).complete_state)
            )
        )
        inp.send_text("\r")  # accept: fill, do not submit
        await wait_for(
            lambda: _buffer(app).text == "/copy " and _buffer(app).complete_state is None
        )
        assert provider.requests == []
        assert "nothing to copy" not in out.getvalue()
        inp.send_text("\r")  # now submit the filled command
        await wait_for(lambda: "nothing to copy" in out.getvalue())
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_arrows_navigate_and_wrap(tmp_path, monkeypatch):
    """Up/Down move through matches (Down = first, Up past first selects last)."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/mod")
        await wait_for(
            lambda: (
                _buffer(app).complete_state is not None
                and "/mode " in _command_texts(_buffer(app).complete_state)
            )
        )
        state = _buffer(app).complete_state
        first, last = state.completions[0].text, state.completions[-1].text
        inp.send_text("\x1b[B")  # Down -> first
        await wait_for(lambda: _buffer(app).text == first)
        inp.send_text("\x1b[A")  # Up from first -> deselect, restores what was typed
        await wait_for(lambda: _buffer(app).text == "/mod")
        inp.send_text("\x1b[A")  # Up again -> wrap to last
        await wait_for(lambda: _buffer(app).text == last)
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_tab_accepts_first_match(tmp_path, monkeypatch):
    """Tab fills the first match like Enter does."""
    app, provider, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/mod")
        await wait_for(
            lambda: (
                _buffer(app).complete_state is not None
                and "/mode " in _command_texts(_buffer(app).complete_state)
            )
        )
        inp.send_text("\t")
        await wait_for(lambda: _buffer(app).text == "/mode ")
        assert provider.requests == []
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_tab_accepts_navigated_match_without_submitting(tmp_path, monkeypatch):
    """Tab fills the navigated command; with argument rows, its picker reopens."""
    app, provider, out = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/mod")
        await wait_for(lambda: _buffer(app).complete_state is not None)
        inp.send_text("\x1b[B\x1b[B")
        await wait_for(lambda: _buffer(app).text == "/model ")
        inp.send_text("\t")
        await wait_for(
            lambda: (
                _buffer(app).text == "/model "
                and _buffer(app).complete_state is not None
                and _buffer(app).complete_state.original_document.text == "/model "
                and _command_texts(_buffer(app).complete_state)
            )
        )  # accepting '/model ' reopens completion: the model picker
        assert "openai/gpt-5 " in _command_texts(_buffer(app).complete_state)
        assert provider.requests == []
        assert out.getvalue() == ""
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_escape_dismisses_and_restores(tmp_path, monkeypatch):
    """Escape closes the menu and restores the typed text; later tabs reopen it."""
    app, provider, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/mod")
        await wait_for(lambda: _buffer(app).complete_state is not None)
        inp.send_text("\x1b[B")  # navigate: text becomes '/mode ' ... first
        await wait_for(lambda: _buffer(app).text != "/mod")
        inp.send_text("\x1b")  # Escape: restore '/mod', close menu
        await wait_for(lambda: _buffer(app).text == "/mod" and _buffer(app).complete_state is None)
        inp.send_text("\t")  # Tab reopens the menu
        await wait_for(lambda: _buffer(app).complete_state is not None)
        inp.send_text("\x1b")  # Escape again: dismiss without filling
        await wait_for(lambda: _buffer(app).complete_state is None and _buffer(app).text == "/mod")
        assert provider.requests == []
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_closes_after_command_name(tmp_path, monkeypatch):
    """A space after an ambiguous command prefix closes the menu for good."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/mod")
        await wait_for(lambda: _buffer(app).complete_state is not None)
        inp.send_text(" ")
        await wait_for(lambda: _buffer(app).text == "/mod ")
        await asyncio.sleep(0.3)  # give any spurious recompletion time to fire
        assert _buffer(app).complete_state is None
        inp.send_text("\x15/quit\r")
        assert await task == 0


# -- command-argument pickers ------------------------------------------------------


async def test_model_argument_picker_opens_on_space(tmp_path, monkeypatch):
    """/model + space opens the shared panel with the catalog rows."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/model ")
        await wait_for(
            lambda: (
                _buffer(app).complete_state is not None
                and _command_texts(_buffer(app).complete_state)
            )
        )
        assert "openai/gpt-5 " in _command_texts(_buffer(app).complete_state)
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_model_picker_select_then_submit(tmp_path, monkeypatch):
    """Down selects a row, Enter fills it (the menu closes), Enter executes."""
    app, provider, out = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/model ")
        await wait_for(
            lambda: (
                _buffer(app).complete_state is not None
                and _command_texts(_buffer(app).complete_state)
            )
        )
        inp.send_text("\x1b[B")  # Down -> first row (anthropic/claude-sonnet-4)
        await wait_for(lambda: _buffer(app).text == "/model anthropic/claude-sonnet-4 ")
        inp.send_text("\r")  # accept: the position is consumed, the menu closes
        await wait_for(lambda: _buffer(app).complete_state is None)
        assert provider.requests == []
        inp.send_text("\r")  # now submit the filled command
        await wait_for(lambda: "model: anthropic/claude-sonnet-4" in out.getvalue())
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_model_picker_inert_row_and_escape(tmp_path, monkeypatch):
    """Empty catalog: the hint row shows; Escape dismisses it until edited."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        app.set_catalog(Catalog([]), origin="live", count=0)  # the fetch lands empty
        inp.send_text("/model z")
        await wait_for(lambda: app._arg_no_match() is not None)
        assert "no models available" in app._arg_no_match()[1]
        inp.send_text("\x1b")  # Escape dismisses the inert row
        await wait_for(lambda: app._arg_no_match() is None)
        inp.send_text("z")  # any edit: the hint is back for the new text
        await wait_for(lambda: app._arg_no_match() is not None)
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_argument_picker_no_matching_options_row(tmp_path, monkeypatch):
    """Rows exist but the filter misses: the generic no-match row shows."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/model zzz")
        await wait_for(lambda: app._arg_no_match() is not None)
        assert app._arg_no_match()[1] == "no matching options"
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_no_match_row_escape_dismisses_and_reopens(tmp_path, monkeypatch):
    """Escape dismisses the inert no-match row; editing or Tab brings it back."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("/zz")
        await wait_for(lambda: app._slash_menu_empty())
        inp.send_text("\x1b")  # Escape dismisses the row (no completion state)
        await wait_for(lambda: not app._slash_menu_empty())
        inp.send_text("z")  # editing the prefix reopens it
        await wait_for(lambda: app._slash_menu_empty())
        inp.send_text("\x1b")  # dismiss again
        await wait_for(lambda: not app._slash_menu_empty())
        inp.send_text("\t")  # Tab reopens the dismissed row
        await wait_for(lambda: app._slash_menu_empty())
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_personas_trigger_does_not_list_dotfiles(tmp_path, monkeypatch):
    """A leading '.' belongs to the personas picker: dotfiles don't flood the
    menu at input start, but they still complete mid-message."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    (tmp_path / ".env").write_text("KEY=1", encoding="utf-8")
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text(".en")
        await asyncio.sleep(0.4)  # give any spurious path completion time to land
        state = _buffer(app).complete_state
        texts = _command_texts(state) if state is not None else []
        assert all(text.startswith(".") for text in texts), f"personas only, got: {texts}"
        assert ".env" not in texts, "dotfiles must not complete at input start"
        inp.send_text("\x15read .en")  # mid-message: the dotfile is a path token again
        await wait_for(
            lambda: (
                _buffer(app).complete_state is not None
                and ".env" in _command_texts(_buffer(app).complete_state)
            )
        )
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_slash_menu_mid_message_does_not_open(tmp_path, monkeypatch):
    """The menu only responds to '/' at the start of the input."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("hey /qu")
        await asyncio.sleep(0.3)
        assert _buffer(app).complete_state is None
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_resume_restores_status_usage(tmp_path, monkeypatch):
    """A session with stored usage opens with the statusline pre-filled."""
    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LECODE_SKILLS_DIR", str(tmp_path / "global-skills"))
    monkeypatch.chdir(tmp_path)
    config = Config()
    config.notifications.enabled = False
    store = SessionStore()
    session = store.create("resumed", tmp_path, model=config.llm.model)
    store.append_message(session, {"role": "user", "content": "hi"})
    store.append_message(
        session,
        {"role": "assistant", "content": "hello"},
        usage={"input_tokens": 12_000, "output_tokens": 800, "cost_usd": 0.02},
    )
    runtime = build_runtime(config, tmp_path, session=session, store=store)
    out = StringIO()
    app = TuiApp(
        config,
        runtime,
        FakeProvider([]),
        session,
        store,
        console=Console(record=True, file=out, width=200),
    )
    assert app._status.context_used == 12_000
    assert app._status.input_tokens == 12_000
    assert app._status.output_tokens == 800
    assert app._status.cost_usd == 0.02

    # Undo drops the hidden turn from the live context line.
    await app.handle_command("/undo")
    assert app._status.context_used == 0


async def test_submit_streams_answer(tmp_path, monkeypatch):
    script = [{"text": ["Hello", " world"], "usage": {"input_tokens": 10, "output_tokens": 5}}]
    app, provider, out = make_app(tmp_path, monkeypatch, script)
    await app._submit("hi")
    await app._turn_task
    rendered = out.getvalue()
    assert rendered.startswith("\n> hi\n")
    assert "Hello world" in rendered
    assert provider.requests[0]["messages"][-1] == {"role": "user", "content": "hi"}


async def test_first_message_auto_titles_auto_named_session(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app._session.auto_title = True
    title_provider = TitleProvider("Fix login bug")
    app._runner.provider = title_provider
    await app._submit("help me fix the login bug")
    await app._turn_task
    await wait_for(lambda: app.session.name == "Fix login bug")
    assert app.status.session_name == "Fix login bug"
    assert app.session.auto_title is False
    assert title_provider.title_requests[0][1] == {
        "role": "user",
        "content": "help me fix the login bug",
    }
    assert app.store.open(app.session.id).meta.name == "Fix login bug"
    assert [m.name for m in app.store.list_sessions()] == ["Fix login bug"]


async def test_explicit_session_name_never_auto_titled(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    title_provider = TitleProvider("Sneaky rename")
    app._runner.provider = title_provider
    await app._submit("hello")
    await app._turn_task
    assert title_provider.title_requests == []
    assert app.session.name == "test-session"


async def test_rename_beats_pending_auto_title(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app._session.auto_title = True
    title_provider = BlockingTitleProvider("AI title")
    app._runner.provider = title_provider
    await app._submit("build a thing")
    await app._turn_task
    await wait_for(lambda: bool(title_provider.title_requests))
    title_task = app._title_task
    await app.handle_command("/rename my choice")
    title_provider.release.set()
    await title_task
    assert app.session.name == "my choice"
    assert app.store.open(app.session.id).meta.name == "my choice"


async def test_unusable_ai_title_keeps_fallback_name(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app._session.auto_title = True
    fallback = app.session.name
    app._runner.provider = TitleProvider(".bad")
    await app._submit("hello")
    await app._turn_task
    await wait_for(lambda: app._title_task is None)
    assert app.session.name == fallback
    assert [m.name for m in app.store.list_sessions()] == [fallback]


async def test_each_auto_named_session_gets_a_title(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app._runner.provider = TitleProvider("Same title")
    await app.handle_command("/new")
    first_id = app.session.id
    await app._submit("build one")
    await app._turn_task
    await wait_for(lambda: app.session.name == "Same title")
    await app.handle_command("/new")
    assert app.session.id != first_id
    await app._submit("build two")
    await app._turn_task
    await wait_for(lambda: app.session.name == "Same title-2")
    assert app.session.name == "Same title-2"


def test_set_catalog_binds_late(tmp_path, monkeypatch):
    """The background catalog fetch lands after the chat opened: runner, ctx,
    and the statusline context window all rebind, and the feed announces it."""
    app, _, out = make_app(tmp_path, monkeypatch, [])
    fresh = sample_catalog()
    app.set_catalog(fresh, origin="live", count=42)
    assert app._catalog is fresh
    assert app._runner._catalog is fresh
    assert app.runtime.ctx.catalog is fresh
    assert "models: 42 fetched live" in out.getvalue()


def test_set_catalog_failed_fetch(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    app.set_catalog(sample_catalog(), origin="empty", count=0)
    assert "models: catalog unavailable" in out.getvalue()


async def test_submit_prints_per_answer_stats_line(tmp_path, monkeypatch):
    script = [{"text": "done", "usage": {"input_tokens": 1234, "output_tokens": 42}}]
    app, _, out = make_app(tmp_path, monkeypatch, script)
    await app._submit("hi")
    await app._turn_task
    rendered = out.getvalue()
    assert "ctx 1.2k/" in rendered  # last call's prompt size over the model window
    assert "answer: ↑1.2k in · ↓42 out" in rendered
    assert "1 round" in rendered


def test_status_average_accumulates_response_tokens_and_time(tmp_path, monkeypatch):
    from lecode.agent.runner import LlmResponse

    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app._on_event(LlmResponse("m", 1, 10, 100, 0.0, elapsed_s=2.0))
    app._on_event(LlmResponse("m", 2, 10, 50, 0.0, elapsed_s=4.0))
    app._on_event(LlmResponse("m", 3, 10, 90, 0.0))
    assert app._status.timed_output_tokens == 150
    assert app._status.model_elapsed_s == 6.0


async def test_reasoning_and_tool_events_render(tmp_path, monkeypatch):
    script = [
        {
            "reasoning": "let me think",
            "tool_calls": [{"name": "bash", "arguments": '{"command": "echo hi"}'}],
        },
        {"text": "all done"},
    ]
    app, _, out = make_app(tmp_path, monkeypatch, script)
    await app._submit("go")
    await app._turn_task
    rendered = out.getvalue()
    assert "▸ thinking (~3 tokens)" in rendered
    assert "⚙ bash(" in rendered
    assert "all done" in rendered


async def test_queue_and_steer_while_running(tmp_path, monkeypatch):
    app, provider, out = make_blocking_app(tmp_path, monkeypatch)
    await app._submit("first")
    await wait_for(lambda: len(provider.requests) == 1)
    await app._submit("queued-msg")
    await app._submit("steer-msg", steer=True)
    assert app._input_queue.qsize() == 1
    assert app._steer_queue.qsize() == 1
    assert app._chatbox_title() == "message · queue: queued-msg · steer: steer-msg"
    # queued messages are NOT printed while waiting — they are listed in the
    # chatbox title instead
    rendered = out.getvalue()
    assert "> queued-msg" not in rendered
    assert "> steer-msg" not in rendered
    title = app._chatbox_title()
    assert "queue: queued-msg" in title
    assert "steer: steer-msg" in title
    provider.blocked = False
    provider.release.set()
    await wait_for(
        lambda: not app._turn_running() and app._input_queue.empty() and app._steer_queue.empty()
    )
    rendered = out.getvalue()
    # steer queue drains first: its message reaches the model before the queued one
    user_msgs = [
        m["content"] for req in provider.requests for m in req["messages"] if m["role"] == "user"
    ]
    assert user_msgs.index("steer-msg") < user_msgs.index("queued-msg")
    # echoed exactly once, when the model actually saw the message
    assert rendered.count("> queued-msg") == 1
    assert rendered.count("> steer-msg") == 1
    assert app._chatbox_title() == "message"  # drained: title back to rest


async def test_queue_limit_message(tmp_path, monkeypatch):
    app, provider, out = make_blocking_app(tmp_path, monkeypatch)
    await app._submit("first")
    await wait_for(lambda: len(provider.requests) == 1)
    for i in range(QUEUE_LIMIT):
        await app._submit(f"q{i}")
    await app._submit("overflow")
    assert f"input queue is full ({QUEUE_LIMIT})" in out.getvalue()
    provider.blocked = False
    provider.release.set()
    await wait_for(lambda: not app._turn_running() and app._input_queue.empty())


async def test_ctrl_c_cancels_running_turn(tmp_path, monkeypatch):
    app, provider, out = make_blocking_app(tmp_path, monkeypatch)
    await app._submit("go")
    await wait_for(lambda: len(provider.requests) == 1)
    assert app.cancel_turn() is True
    await app._turn_task
    assert "turn cancelled" in out.getvalue()
    assert app._status.state is StatusLineState.IDLE
    assert app.cancel_turn() is False  # nothing running now


async def test_ctrl_c_denies_only_pending_approval(tmp_path, monkeypatch):
    from lecode.permission import Deny

    app, provider, _ = make_blocking_app(tmp_path, monkeypatch)
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("root work\r")
        await wait_for(lambda: len(provider.requests) == 1)
        callback = app.runtime.ctx.approval_callback
        first = asyncio.create_task(callback("bash", {"command": "ls"}, ""))
        second = asyncio.create_task(callback("bash", {"command": "pwd"}, ""))
        await wait_for(lambda: app._approval.is_pending)
        inp.send_text("\x03")
        assert await first == Deny()
        assert not second.done()
        assert not app._turn_task.done()
        inp.send_text("n")
        assert await second == Deny()
        provider.blocked = False
        provider.release.set()
        await wait_for(lambda: not app._turn_running())
        inp.send_text("/quit\r")
        assert await task == 0


@pytest.mark.parametrize("direct", [False, True])
async def test_ctrl_c_stops_focused_worker_not_root_or_waiter(tmp_path, monkeypatch, direct):
    app, provider, out = make_blocking_app(tmp_path, monkeypatch)
    app.runtime.ctx.extras["provider"] = provider
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("@explore inspect\r" if direct else "root work\r")
        await wait_for(lambda: len(provider.requests) == 1)
        if direct:
            worker = app.worker_manager.list()[0]
        else:
            inp.send_text("root queued\r")
            await wait_for(lambda: app.queued_prompts() == ([], ["root queued"]))
            worker = await app.worker_manager.start(
                app.runtime.ctx,
                agent="explore",
                prompt="child work",
                origin="human",
                background=True,
            )
            await wait_for(lambda: len(provider.requests) == 2)
        assert app.focus_worker(worker.id)
        inp.send_text("child draft")
        await wait_for(lambda: app._input_area.text == "child draft")
        inp.send_text("\x03")
        await wait_for(lambda: worker.state == "stopped")
        assert app._input_area.text == "child draft"
        if not direct:
            assert not app._turn_task.done()
            assert app.queued_prompts() == ([], ["root queued"])
            assert "turn cancelled" not in out.getvalue()
        provider.blocked = False
        provider.release.set()
        await wait_for(lambda: not app._turn_running())
        inp.send_text("\x15/quit\r")
        assert await task == 0


async def test_provider_error_renders_and_recovers(tmp_path, monkeypatch):
    from lecode.providers.openai_compat import ProviderError

    error = ProviderError("boom", retryable=False)
    app, _, out = make_app(tmp_path, monkeypatch, [{"error": error}, {"text": "recovered"}])
    await app._submit("hi")
    await app._turn_task
    assert "✗" in out.getvalue() and "boom" in out.getvalue()
    await app._submit("again")
    await app._turn_task
    assert "recovered" in out.getvalue()


# -- shell-outs and slash commands -------------------------------------------


async def test_bang_runs_shell_without_llm(tmp_path, monkeypatch):
    app, provider, out = make_app(tmp_path, monkeypatch, [])
    await app._submit("!echo hello-shell")
    assert "hello-shell" in out.getvalue()
    assert provider.requests == []


async def test_bang_uses_the_detected_user_shell(tmp_path, monkeypatch):
    """!cmd runs through $SHELL -c — here /bin/echo, which prints its argv."""
    monkeypatch.setenv("SHELL", "/bin/echo")
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app._submit("!echo-marker")
    assert "-c echo-marker" in out.getvalue()


async def test_double_bang_feeds_output_to_llm(tmp_path, monkeypatch):
    app, provider, out = make_app(tmp_path, monkeypatch, [{"text": "noted"}])
    await app._submit("!!echo from-shell")
    await app._turn_task
    assert "from-shell" in out.getvalue()
    user_msg = provider.requests[0]["messages"][-1]
    assert user_msg["role"] == "user"
    assert "!echo from-shell" in user_msg["content"]
    assert "from-shell" in user_msg["content"]


async def test_bang_error_exit_code_is_error_result(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app._submit("!exit 3")
    assert "(no output)" in out.getvalue()


async def test_quit_and_exit_commands(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    await app._submit("/quit")
    assert app._quit is True
    app._quit = False
    await app._submit("/exit")
    assert app._quit is True


async def test_unknown_command_info(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app._submit("/bogus arg")
    assert "unknown command: /bogus" in out.getvalue()


# -- agent cycling / totals ----------------------------------------------------


def test_tab_cycles_primary_agents(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    base_checker = app._base_checker
    assert app._status.agent == "build"
    assert app.cycle_agent() == "plan"
    assert app._status.agent == "plan"
    assert app._runtime.ctx.permission_checker is not base_checker  # overlay applied
    assert app.cycle_agent() == "build"
    assert app._runtime.ctx.permission_checker is base_checker
    assert "agent: plan" in out.getvalue()


async def test_totals_line_on_exit(tmp_path, monkeypatch):
    script = [
        {
            "text": "hi",
            "usage": {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001},
        }
    ]
    app, _, out = make_app(tmp_path, monkeypatch, script)
    await app._submit("hello")
    await app._turn_task
    app.print_totals()
    assert "Session test-session: tokens 10 in / 5 out · cost $0.0010" in out.getvalue()


async def test_statusline_totals_update_after_turn(tmp_path, monkeypatch):
    script = [
        {
            "text": "hi",
            "usage": {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001},
        }
    ]
    app, _, _ = make_app(tmp_path, monkeypatch, script)
    await app._submit("hello")
    await app._turn_task
    assert app._status.input_tokens == 10
    assert app._status.output_tokens == 5
    assert app._status.cost_usd == pytest.approx(0.001)
    assert app._status.context_used == 10


async def test_live_total_counts_root_and_nested_workers_once(tmp_path, monkeypatch):
    from dataclasses import replace

    release = asyncio.Event()

    class PausedProvider(FakeProvider):
        async def _stream(self, entry):
            if entry.get("pause"):
                await release.wait()
            async for event in super()._stream(entry):
                yield event

    app, _, _ = make_app(tmp_path, monkeypatch, [])
    provider = PausedProvider(
        [
            {
                "tool_calls": [{"name": "read", "arguments": '{"path":"note.txt"}'}],
                "usage": {"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.1},
            },
            {
                "pause": True,
                "text": "root done",
                "usage": {"input_tokens": 200, "output_tokens": 20, "cost_usd": 0.2},
            },
            {"text": "child", "usage": {"input_tokens": 300, "output_tokens": 30, "cost_usd": 0.3}},
            {
                "text": "grandchild",
                "usage": {"input_tokens": 400, "output_tokens": 40, "cost_usd": 0.4},
            },
        ]
    )
    app.runner.provider = provider
    app.runtime.ctx.extras["provider"] = provider
    (tmp_path / "note.txt").write_text("note")
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("root work\r")
        await wait_for(lambda: len(provider.requests) == 2)
        assert app.status.cost_usd == pytest.approx(0.1)
        worker = await app.worker_manager.start(
            app.runtime.ctx, agent="explore", prompt="child", origin="human", background=True
        )
        await app.worker_manager.wait(worker.id)
        child_ctx = replace(
            app.runtime.ctx, extras={**app.runtime.ctx.extras, "worker_id": worker.id}
        )
        child = await app.worker_manager.start(
            child_ctx, agent="explore", prompt="grandchild", origin="human", background=True
        )
        await app.worker_manager.wait(child.id)
        assert app.status.cost_usd == pytest.approx(0.8)
        release.set()
        await wait_for(lambda: not app._turn_running())
        assert app.status.cost_usd == pytest.approx(1.0)
        assert app.current_session_usage()[:3] == (1000, 100, pytest.approx(1.0))
        app.reload_history()
        assert app.status.cost_usd == pytest.approx(1.0)
        inp.send_text("/quit\r")
        assert await task == 0


async def test_selected_worker_context_and_incomplete_cost_survive_idle(tmp_path, monkeypatch):
    config = Config()
    config.agent.subagent_model = "anthropic/claude-sonnet-4"
    app, _, out = make_app(
        tmp_path,
        monkeypatch,
        [
            {"text": "main", "usage": {"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.1}},
            {
                "text": "child",
                "usage": {"input_tokens": 2000, "output_tokens": 20, "cost_usd": 0.2},
            },
            {"text": "missing usage"},
        ],
        config=config,
    )
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: app._input_area is not None)
        inp.send_text("main work\r")
        await wait_for(lambda: "answer:" in out.getvalue())
        main_window = app.status.context_window
        worker = await app.worker_manager.start(
            app.runtime.ctx, agent="explore", prompt="child", origin="human", background=True
        )
        await app.worker_manager.wait(worker.id)
        assert app.focus_worker(worker.id)
        rendered = "".join(part[1] for part in to_formatted_text(app._toolbar()))
        assert "2.0k/200.0k" in rendered
        assert "anthropic/claude-sonnet-4" in rendered
        assert "· total $0.3000" in rendered
        inp.send_text("follow up\r")
        await wait_for(lambda: "sent to @explore" in out.getvalue())
        await app.worker_manager.wait(worker.id)
        assert not app.roster.has_running()
        assert app.focus_worker(None)
        assert app.status.context_window == main_window
        assert app.status.context_used == 100
        rendered = "".join(part[1] for part in to_formatted_text(app._toolbar()))
        assert "· $0.3000 incomplete" in rendered
        assert out.getvalue().count(f"worker {worker.id[:8]}") == 2
        inp.send_text("/quit\r")
        assert await task == 0


# -- end-to-end pipe-input smokes ---------------------------------------------


async def test_pipe_smoke_submit_answer_quit_totals(tmp_path, monkeypatch):
    script = [{"text": "streamed answer", "usage": {"input_tokens": 3, "output_tokens": 2}}]
    app, _, out = make_app(tmp_path, monkeypatch, script)
    with create_pipe_input() as inp:
        inp.send_text("hello\r")
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: "streamed answer" in out.getvalue())
        inp.send_text("/quit\r")
        code = await task
    assert code == 0
    assert "Session test-session: tokens 3 in / 2 out" in out.getvalue()


async def test_pipe_slash_command_echoed(tmp_path, monkeypatch):
    """A submitted slash command is echoed to the feed, like chat prompts."""
    app, _, out = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        inp.send_text("/model\r")
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: "model:" in out.getvalue())
        inp.send_text("/quit\r")
        code = await task
    assert code == 0
    assert "/model" in out.getvalue()  # the echo, not just the "model:" result


async def test_pipe_ctrl_c_exits_cleanly(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        inp.send_text("\x03")
        code = await app.run(input=inp, output=DummyOutput())
    assert code == 0


@pytest.mark.parametrize("root_running", [False, True])
async def test_ctrl_c_completed_worker_view(tmp_path, monkeypatch, root_running):
    app, provider, _ = make_blocking_app(tmp_path, monkeypatch)
    app.runtime.ctx.extras["provider"] = provider
    provider.blocked = False
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        try:
            await wait_for(lambda: app._input_area is not None)
            inp.send_text("@explore inspect\r")
            await wait_for(lambda: bool(app.worker_manager.list()))
            worker = app.worker_manager.list()[0]
            await wait_for(lambda: worker.state == "completed")
            if root_running:
                app.focus_worker(None)
                provider.blocked = True
                inp.send_text("root work\r")
                await wait_for(lambda: len(provider.requests) == 2)
            assert app.focus_worker(worker.id)
            inp.send_text("\x03")
            if root_running:
                inp.send_text("draft after interrupt")
                await wait_for(lambda: app._input_area.text == "draft after interrupt")
                assert not task.done()
                assert not app._turn_task.done()
                assert not app._turn_task.cancelling()
            else:
                await asyncio.wait({task}, timeout=1)
                assert task.done(), "Ctrl+C did not exit the idle completed-worker view"
                assert await task == 0
        finally:
            provider.release.set()
            inp.send_text("\x15/quit\r")
            await task


async def test_pipe_ctrl_d_exits_cleanly(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        inp.send_text("\x04")
        code = await app.run(input=inp, output=DummyOutput())
    assert code == 0


async def test_pipe_eof_exits_cleanly(tmp_path, monkeypatch):
    """stdin at EOF (non-tty pipe) is a clean exit, not a crash."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        pass  # closing the pipe = EOF
    code = await app.run(input=inp, output=DummyOutput())
    assert code == 0


async def test_pipe_submission_recorded_in_history(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [{"text": "ok"}])
    with create_pipe_input() as inp:
        inp.send_text("remember this\r")
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: not app._turn_running() and app._turn_task is not None)
        inp.send_text("/quit\r")
        assert await task == 0
    from lecode.tui.input import SessionHistory

    assert "remember this" in SessionHistory(app._store, app.session).load_history_strings()


async def test_pipe_shift_enter_and_ctrl_j_insert_newline(tmp_path, monkeypatch):
    """Shift-Enter (kitty sequence) and Ctrl-J insert a newline; Enter submits."""
    script = [{"text": "first answer"}, {"text": "second answer"}]
    app, provider, _ = make_app(tmp_path, monkeypatch, script)
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        inp.send_text("line one\x1b[13;2uline two\r")  # shift+enter, then enter
        await wait_for(lambda: len(provider.requests) == 1)
        inp.send_text("a\nb\r")  # ctrl-j, then enter
        await wait_for(lambda: len(provider.requests) == 2)
        inp.send_text("/quit\r")
        assert await task == 0
    contents = [r["messages"][-1]["content"] for r in provider.requests]
    assert contents[0] == "line one\nline two"
    assert contents[1] == "a\nb"


def test_set_key_modes_skips_non_tty_stdout(monkeypatch):
    """No mode sequences when stdout is piped (they'd corrupt the stream)."""
    from lecode.tui.app import _ENABLE_KEY_MODES, _set_key_modes

    fake = StringIO()  # isatty() is False
    monkeypatch.setattr("sys.stdout", fake)
    monkeypatch.delenv("TERM", raising=False)
    _set_key_modes(_ENABLE_KEY_MODES)
    assert fake.getvalue() == ""


def test_set_key_modes_skips_dumb_terminal(tmp_path, monkeypatch):
    """A tty with TERM=dumb (e.g. an Emacs shell) gets no escape sequences."""
    from lecode.tui.app import _ENABLE_KEY_MODES, _set_key_modes

    class TtyStringIO(StringIO):
        def isatty(self):
            return True

    fake = TtyStringIO()
    monkeypatch.setattr("sys.stdout", fake)
    monkeypatch.setenv("TERM", "dumb")
    _set_key_modes(_ENABLE_KEY_MODES)
    assert fake.getvalue() == ""


def test_enabled_key_modes_keep_existing_shortcuts():
    from prompt_toolkit.input.vt100_parser import Vt100Parser
    from prompt_toolkit.keys import Keys

    from lecode.tui.app import _ENABLE_KEY_MODES, _register_key_sequences

    _register_key_sequences()
    assert "\x1b[>4;2m" in _ENABLE_KEY_MODES
    cases = (
        ("\x1b[13;2u", (Keys.ControlJ,)),  # Shift-Enter
        ("\x1b[99;5u", (Keys.ControlC,)),  # Ctrl-C
        ("\x1b[100;5u", (Keys.ControlD,)),  # Ctrl-D
        ("\x1b[106;5u", (Keys.ControlJ,)),  # Ctrl-J
        ("\x1b[103;5u", (Keys.ControlG,)),  # Ctrl-G (editor)
        ("\x1b[27u", (Keys.Escape,)),
        ("\x1b[13;3u", (Keys.Escape, Keys.ControlM)),  # Alt-Enter
        ("\x1b[98;3u", (Keys.Escape, "b")),  # Alt-B
        ("\x1b[27;3;13~", (Keys.Escape, Keys.ControlM)),  # xterm Alt-Enter
        ("\x1b[27;3;98~", (Keys.Escape, "b")),  # xterm Alt-B
        ("\x1b[27;2;13~", (Keys.ControlJ,)),  # xterm Shift-Enter
        ("\x1b[27;2;65~", ("A",)),  # xterm Shift-A
        ("\x1b[27;2;9~", (Keys.BackTab,)),  # xterm Shift-Tab
        ("\x1b[27;5;99~", (Keys.ControlC,)),  # xterm Ctrl-C
        ("\x1b[27;6;99~", (Keys.ControlC,)),  # xterm Ctrl-Shift-C
    )
    for sequence, expected in cases:
        events = []
        parser = Vt100Parser(events.append)
        parser.feed(sequence)
        parser.flush()
        assert tuple(press.key for press in events) == expected, repr(sequence)


async def test_run_enables_and_restores_key_modification_modes(tmp_path, monkeypatch):
    """On a real terminal the TUI pushes the kitty/modifyOtherKeys modes that
    make Shift+Enter arrive as a distinct sequence, and restores on exit."""
    from lecode.tui.app import _DISABLE_KEY_MODES, _ENABLE_KEY_MODES

    assert "\x1b[>4m" in _DISABLE_KEY_MODES  # configured xterm default, not hard-coded 0

    class TtyStringIO(StringIO):
        def isatty(self):
            return True

    app, _, _ = make_app(tmp_path, monkeypatch, [])
    fake = TtyStringIO()
    monkeypatch.setattr("sys.stdout", fake)
    monkeypatch.setenv("TERM", "xterm-256color")
    with create_pipe_input() as inp:
        task = asyncio.ensure_future(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: _ENABLE_KEY_MODES in fake.getvalue())
        inp.send_text("/quit\r")
        assert await task == 0
    out = fake.getvalue()
    assert _DISABLE_KEY_MODES in out
    assert out.index(_ENABLE_KEY_MODES) < out.index(_DISABLE_KEY_MODES)


@pytest.mark.parametrize("level", [1, 3])
async def test_run_restores_dynamic_xterm_mode(tmp_path, monkeypatch, level):
    from lecode.tui.app import _ENABLE_KEY_MODES

    class TtyStringIO(StringIO):
        def isatty(self):
            return True

    app, _, _ = make_app(tmp_path, monkeypatch, [])
    fake = TtyStringIO()
    monkeypatch.setattr("sys.stdout", fake)
    monkeypatch.setenv("TERM", "xterm-256color")
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: _ENABLE_KEY_MODES in fake.getvalue())
        response = f"\x1b[>4;{level}m"
        inp.send_text(response)  # response to the preceding xterm mode query
        await wait_for(lambda: app._key_mode_restore == "\x1b[<u" + response)
        assert app._input_area.text == ""
        inp.send_text("/quit\r")
        assert await task == 0
    out = fake.getvalue()
    assert out.index("\x1b[?4m") < out.index(_ENABLE_KEY_MODES)
    assert out.endswith("\x1b[<u" + response)


async def test_editor_suspends_key_modes_on_original_stdout(tmp_path, monkeypatch):
    from lecode.tui.app import _DISABLE_KEY_MODES, _ENABLE_KEY_MODES

    class TtyStringIO(StringIO):
        def isatty(self):
            return True

    fake = TtyStringIO()
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    monkeypatch.setattr("sys.stdout", fake)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("EDITOR", "fake-editor")

    async def fake_editor(text):
        assert _DISABLE_KEY_MODES in fake.getvalue()
        return text + " edited"

    monkeypatch.setattr("lecode.tui.app.open_in_editor", fake_editor)
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        await wait_for(lambda: _ENABLE_KEY_MODES in fake.getvalue())
        inp.send_text("draft\x1b[103;5u")  # Kitty Ctrl-G
        await wait_for(
            lambda: app._input_area is not None and app._input_area.text == "draft edited"
        )
        inp.send_text("\x03")
        inp.send_text("/quit\r")
        assert await task == 0
    assert fake.getvalue().count(_ENABLE_KEY_MODES) == 2
    assert fake.getvalue().count(_DISABLE_KEY_MODES) == 2


async def test_key_mode_reset_failure_still_saves_draft(tmp_path, monkeypatch):
    from lecode.tui.app import _DISABLE_KEY_MODES
    from lecode.tui.input import SessionHistory

    class FailingTty(StringIO):
        def isatty(self):
            return True

        def write(self, value):
            if value == _DISABLE_KEY_MODES:
                raise OSError("terminal reset failed")
            return super().write(value)

    app, _, _ = make_app(tmp_path, monkeypatch, [])
    monkeypatch.setattr("sys.stdout", FailingTty())
    monkeypatch.setenv("TERM", "xterm-256color")
    with create_pipe_input() as inp:
        inp.send_text("unsubmitted draft")
        inp.close()
        with pytest.raises(OSError, match="terminal reset failed"):
            await app.run(input=inp, output=DummyOutput())
    assert SessionHistory(app._store, app.session).load_draft() == "unsubmitted draft"


async def test_kitty_ctrl_c_clears_draft_without_inserting_escape_text(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        try:
            inp.send_text("draft\x1b[99;5uafter")
            await wait_for(lambda: app._input_area is not None and "after" in app._input_area.text)
            assert app._input_area.text == "after"
        finally:
            inp.send_text("\x03")
            inp.send_text("/quit\r")
            await task


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [("\x1b[27;2;65~", "A"), ("\x1b[27;2;201~", "É")],
)
async def test_xterm_shift_character_inserts_character_not_escape_text(
    tmp_path, monkeypatch, sequence, expected
):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        try:
            inp.send_text(sequence)  # xterm level-2 Shift-character
            await wait_for(lambda: app._input_area is not None and bool(app._input_area.text))
            assert app._input_area.text == expected
        finally:
            inp.send_text("\x03/quit\r")
            await task


async def test_num_lock_modifier_is_ignored_in_kitty_keys(tmp_path, monkeypatch):
    """Num Lock adds 128 to Kitty's modifier field: Left, Shift+Enter, Ctrl+Backspace."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        try:
            await wait_for(lambda: app._input_area is not None)
            inp.send_text("ab\x1b[1;129DX\x1b[13;130uY\x1b[127;133u")
            await wait_for(lambda: app._input_area.text.startswith("aX"))
            await wait_for(lambda: app._input_area.text == "aX\nb")
        finally:
            inp.send_text("\x03/quit\r")
            await task


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("\x1b[127;2u", "aX"),  # Shift+Backspace
        ("\x1b[127;130u", "aX"),  # Shift+Backspace, Num Lock
        ("\x1b[127;194u", "aX"),  # Shift+Backspace, Caps+Num Lock
        ("\x1b[27;2;127~", "aX"),  # xterm Shift+Backspace
        ("\x1b[32;2u", "ab X"),  # Shift+Space
        ("\x1b[27;2u", "abX"),  # Shift+Esc
        ("\x1b[49;5u", "abX"),  # Ctrl+1: unbound, swallowed not typed
        ("\x1b[120;9u", "abX"),  # Super+x
        ("\x1b[15;3~", "abX"),  # Alt+F5
    ],
)
async def test_unbound_modified_keys_never_leak_escape_text(
    tmp_path, monkeypatch, sequence, expected
):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        try:
            await wait_for(lambda: app._input_area is not None)
            inp.send_text(f"ab{sequence}X")
            await wait_for(lambda: app._input_area.text.endswith("X"))
            assert app._input_area.text == expected
        finally:
            inp.send_text("\x03/quit\r")
            await task


async def test_xterm_alt_unicode_preserves_character(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        task = asyncio.create_task(app.run(input=inp, output=DummyOutput()))
        try:
            inp.send_text("\x1b[27;3;233~")
            await wait_for(lambda: app._input_area is not None and bool(app._input_area.text))
            assert app._input_area.text == "é"
        finally:
            inp.send_text("\x03/quit\r")
            await task


async def test_pipe_draft_persisted_on_eof_exit(tmp_path, monkeypatch):
    """Unsubmitted buffer text survives a restart as a draft."""
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    with create_pipe_input() as inp:
        inp.send_text("unsubmitted draft")
        inp.close()  # EOF with text still in the buffer
        assert await app.run(input=inp, output=DummyOutput()) == 0
    from lecode.tui.input import SessionHistory

    assert SessionHistory(app._store, app.session).load_draft() == "unsubmitted draft"


# -- CLI wiring ------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """Isolated cwd + config dir; deps check, provider, and TuiApp faked."""
    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LECODE_SKILLS_DIR", str(tmp_path / "global-skills"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("lecode.cli.check_dependencies", lambda: None)
    monkeypatch.setattr("lecode.cli.build_provider", lambda config, api_key=None: object())
    FakeTui.instances = []
    monkeypatch.setattr("lecode.tui.app.TuiApp", FakeTui)
    return tmp_path


def test_cli_default_creates_auto_named_session(cli_env):
    result = runner.invoke(cli_app, [])
    assert result.exit_code == 0
    assert len(FakeTui.instances) == 1
    session = FakeTui.instances[0].session
    assert re.fullmatch(r"session-\d{8}-\d{6}", session.name)
    assert session.auto_title is True
    assert [m.name for m in SessionStore().list_sessions()] == [session.name]


def test_cli_name_flag_creates_explicit_session(cli_env):
    result = runner.invoke(cli_app, ["--name", "Fix login"])
    assert result.exit_code == 0
    session = FakeTui.instances[0].session
    assert session.name == "Fix login"
    assert session.auto_title is False
    assert [m.name for m in SessionStore().list_sessions()] == ["Fix login"]


def test_cli_name_flag_deduplicates(cli_env):
    SessionStore().create("Fix login", cli_env)
    result = runner.invoke(cli_app, ["--name", "Fix login"])
    assert result.exit_code == 0
    assert FakeTui.instances[0].session.name == "Fix login-2"


@pytest.mark.parametrize(
    "extra",
    [
        ["-p", "hi"],
        ["--loop", "plan.md"],
        ["--chain", "topic"],
        ["--acp"],
        ["-r"],
        ["-r", "old"],
        ["-c"],
    ],
)
def test_cli_name_rejected_with_other_modes(cli_env, extra):
    result = runner.invoke(cli_app, ["--name", "nope", *extra])
    assert result.exit_code == 2
    assert "--name cannot be combined" in result.output
    assert FakeTui.instances == []


def test_cli_invalid_name_rejected(cli_env):
    result = runner.invoke(cli_app, ["--name", ".hidden"])
    assert result.exit_code == 2
    assert "invalid session name" in result.output
    assert FakeTui.instances == []


def test_cli_default_mode_is_yolo(cli_env):
    result = runner.invoke(cli_app, [])
    assert result.exit_code == 0
    assert FakeTui.instances[0].runtime.ctx.permission_checker.mode == "yolo"


def test_cli_safe_flag_forces_readonly(cli_env):
    result = runner.invoke(cli_app, ["--safe"])
    assert result.exit_code == 0
    assert FakeTui.instances[0].runtime.ctx.permission_checker.mode == "readonly"


def test_cli_read_only_alias_still_works(cli_env):
    result = runner.invoke(cli_app, ["--read-only"])
    assert result.exit_code == 0
    assert FakeTui.instances[0].runtime.ctx.permission_checker.mode == "readonly"


def test_cli_resume_keeps_name_without_prompt(cli_env):
    SessionStore().create("old-session", cli_env)
    result = runner.invoke(cli_app, ["-r", "old-session"])
    assert result.exit_code == 0
    assert FakeTui.instances[0].session.name == "old-session"


def test_cli_continue_picks_latest(cli_env):
    store = SessionStore()
    store.create("first", cli_env)
    store.create("second", cli_env)
    result = runner.invoke(cli_app, ["-c"])
    assert result.exit_code == 0
    assert FakeTui.instances[0].session.name == "second"


def test_cli_resume_unknown_ref_fails(cli_env):
    result = runner.invoke(cli_app, ["-r", "nope"])
    assert result.exit_code == 2
    assert "nope" in result.output
    assert FakeTui.instances == []


def test_cli_bare_resume_picks_from_folder_sessions(cli_env, monkeypatch):
    SessionStore().create("old-session", cli_env)
    SessionStore().create("other-folder", cli_env / "other")

    async def _pick(store, cwd, **kwargs):
        assert [m.name for m in store.list_sessions() if m.cwd == str(cwd)] == ["old-session"]
        return store.resolve("old-session")

    monkeypatch.setattr("lecode.tui.name_prompt.pick_session", _pick)
    result = runner.invoke(cli_app, ["-r"])
    assert result.exit_code == 0
    assert FakeTui.instances[0].session.name == "old-session"


def test_cli_bare_resume_abort_exits_zero(cli_env, monkeypatch):
    async def _pick(store, cwd, **kwargs):
        return None

    monkeypatch.setattr("lecode.tui.name_prompt.pick_session", _pick)
    result = runner.invoke(cli_app, ["-r"])
    assert result.exit_code == 0
    assert FakeTui.instances == []
    assert SessionStore().list_sessions() == []


def test_cli_no_color_lands_in_config(cli_env, monkeypatch):
    result = runner.invoke(cli_app, ["--no-color"])
    assert result.exit_code == 0
    assert FakeTui.instances[0].config.ui.no_color is True


async def test_ctrl_c_cancels_shell_out(tmp_path, monkeypatch):
    """Ctrl-C during a !cmd stops the command instead of quitting."""
    app, _, out = make_app(tmp_path, monkeypatch, [])
    task = asyncio.ensure_future(app._submit("!sleep 30"))
    await wait_for(lambda: app._shell_task is not None)
    assert app.cancel_action() is True
    await task
    assert "shell command cancelled" in out.getvalue()
    assert app.cancel_action() is False  # nothing running now


async def test_ctrl_c_cancels_plan_loop(tmp_path, monkeypatch):
    """Ctrl-C during /loop stops the loop instead of quitting."""
    app, provider, out = make_blocking_app(tmp_path, monkeypatch)
    plan = tmp_path / "plan.md"
    plan.write_text("- [ ] task one\n- [ ] task two\n")
    app.start_loop(plan, max_iterations=5)
    await wait_for(lambda: len(provider.requests) == 1)
    assert app.cancel_turn() is False  # the loop is not the turn task
    assert app.cancel_action() is True
    await app._loop_task
    assert "loop stopped" in out.getvalue()
    assert app._status.state is StatusLineState.IDLE


async def test_context_meter_grows_during_turn(tmp_path, monkeypatch):
    """Streamed tokens and tool results grow ctx before real usage lands."""
    script = [
        {
            "text": ["word " * 200],  # ~1k chars ≈ 250 estimated tokens
            "tool_calls": [{"name": "list_dir", "arguments": '{"path": "."}'}],
        },
        {"text": "done", "usage": {"input_tokens": 5000, "output_tokens": 300}},
    ]
    app, _, _ = make_app(tmp_path, monkeypatch, script)
    start_ctx = app._status.context_used
    await app._submit("hi")
    await app._turn_task
    # during the turn the meter grew from streaming; at turn end the real
    # usage (context_tokens = 5000) replaced the estimate
    assert app._status.context_used == 5000
    assert app._status.context_used != start_ctx


async def test_estimate_tokens():
    from lecode.tui.statusline import estimate_tokens

    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("x" * 400) == 100


async def test_char_per_token_calibrates_from_usage(tmp_path, monkeypatch):
    """Real prompt usage moves the live estimate off the 4.0 default."""
    script = [{"text": "done", "usage": {"input_tokens": 5000, "output_tokens": 10}}]
    app, _, _ = make_app(tmp_path, monkeypatch, script)
    assert app._char_per_token == 4.0
    await app._submit("hi")
    await app._turn_task
    # chars/5000 tokens is a small ratio, clamped to 2.0; EMA: (4+2)/2 = 3.0
    assert app._char_per_token == 3.0
    assert app._estimate("x" * 300) == 100


async def test_switch_session_refused_when_locked(tmp_path, monkeypatch):
    """A session attached to another live process cannot be switched into."""
    app, _, out = make_app(tmp_path, monkeypatch, [])
    other = app._store.create("elsewhere", tmp_path, model="m")
    lock = app._store.acquire_lock(other)  # simulates the other lecode process
    assert lock is not None
    current = app.session
    assert app.switch_session(other) is False
    assert app.session is current  # unchanged
    assert "already open in another lecode process" in out.getvalue()
    lock.release()
    assert app.switch_session(other) is True  # free again after release


# -- prompt refresh ------------------------------------------------------------


async def test_next_turn_sees_memory_written_after_the_previous_turn(tmp_path, monkeypatch):
    """Memory writes land in the system prompt at the start of the next run,
    replacing history[0] rather than appending another system message."""
    script = [{"text": "first"}, {"text": "second"}]
    app, provider, _ = make_app(tmp_path, monkeypatch, script)
    await app._submit("hello")
    await app._turn_task

    MemoryStore(memory_root(tmp_path)).write_long_term("fresh-note")
    await app._submit("again")
    await app._turn_task

    messages = provider.requests[-1]["messages"]
    assert messages[0]["role"] == "system"
    assert "fresh-note" in messages[0]["content"]
    assert [m["role"] for m in messages].count("system") == 1


async def test_reload_history_refreshes_system_prompt(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    MemoryStore(memory_root(tmp_path)).write_long_term("reload-note")

    app.reload_history()

    assert "reload-note" in app._history[0]["content"]


def test_cli_resume_locked_session_fails(cli_env, monkeypatch):
    from lecode.session.storage import SessionStore as _Store

    store = _Store()
    session = store.create("busy", cli_env)
    lock = store.acquire_lock(session)
    assert lock is not None
    result = runner.invoke(cli_app, ["-r", "busy"])
    assert result.exit_code == 2
    assert "already open in another lecode process" in result.output
    assert FakeTui.instances == []
