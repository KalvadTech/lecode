"""ACP front end: a real SDK client talks to LecodeAcpAgent over a socket pair."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from acp import RequestError, connect_to_agent, run_agent
from acp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AllowedOutcome,
    DeniedOutcome,
    EmbeddedResourceContentBlock,
    EnvVariable,
    FileEditToolCallContent,
    HttpHeader,
    HttpMcpServer,
    McpServerStdio,
    RequestPermissionResponse,
    ResourceContentBlock,
    TextContentBlock,
    TextResourceContents,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)
from tests.fakes import FakeProvider, sample_catalog

from lecode.acp import mapping
from lecode.acp.agent import LecodeAcpAgent
from lecode.config.models import Config
from lecode.permission.checker import AllowAlways, AllowOnce, Deny
from lecode.session.storage import SessionStore

Chooser = Callable[[Any, list[Any]], str | None]


class RecordingClient:
    def __init__(self, choose: Chooser | None = None) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permissions: list[tuple[Any, list[Any]]] = []
        self.choose = choose or (lambda tool_call, options: mapping.APPROVE_ONCE)

    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **_: Any
    ) -> RequestPermissionResponse:
        self.permissions.append((tool_call, options))
        choice = self.choose(tool_call, options)
        if choice is None:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=choice)
        )

    def of(self, kind: type) -> list[Any]:
        return [update for _, update in self.updates if isinstance(update, kind)]

    def text(self) -> str:
        return "".join(u.content.text for u in self.of(AgentMessageChunk))


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LECODE_SKILLS_DIR", str(tmp_path / "skills"))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return project


def _agent(provider: FakeProvider, config: Config | None = None) -> LecodeAcpAgent:
    async def catalog(_: Config):
        return sample_catalog()

    return LecodeAcpAgent(
        config or Config(),
        provider_factory=lambda _: provider,
        catalog_loader=catalog,
        attach_mcp=False,
    )


@asynccontextmanager
async def _connect(agent: LecodeAcpAgent, client: RecordingClient) -> AsyncIterator[Any]:
    agent_sock, client_sock = socket.socketpair()
    agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
    client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
    server = asyncio.create_task(run_agent(agent, agent_writer, agent_reader))
    conn = connect_to_agent(client, client_writer, client_reader)
    await conn.initialize(protocol_version=1)
    try:
        yield conn
    finally:
        await agent.aclose()
        await conn.close()
        server.cancel()
        await asyncio.gather(server, return_exceptions=True)


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


def _prompt(text: str) -> list[TextContentBlock]:
    return [TextContentBlock(type="text", text=text)]


async def test_initialize_advertises_load_and_list(env: Path) -> None:
    agent = _agent(FakeProvider([]))
    response = await agent.initialize(protocol_version=1)
    caps = response.agent_capabilities
    assert caps is not None and caps.load_session is True
    assert caps.session_capabilities is not None and caps.session_capabilities.list is not None
    assert response.agent_info is not None and response.agent_info.name == "lecode"


async def test_prompt_streams_text_and_persists(env: Path) -> None:
    provider = FakeProvider([{"text": ["Hel", "lo"]}])
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        response = await conn.prompt(session_id=session.session_id, prompt=_prompt("hi"))
        await _settle()
    assert response.stop_reason == "end_turn"
    assert client.text() == "Hello"
    assert provider.requests[0]["messages"][-1] == {"role": "user", "content": "hi"}
    store = SessionStore()
    stored = store.load_for_model(store.open(session.session_id))
    assert [m["role"] for m in stored] == ["user", "assistant"]


async def test_tool_call_reports_diff_and_completion(env: Path) -> None:
    write = {"path": "a.txt", "content": "one\n"}
    provider = FakeProvider(
        [
            {"tool_calls": [{"id": "c1", "name": "write", "arguments": json.dumps(write)}]},
            {"text": "done"},
        ]
    )
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("write it"))
        await _settle()
    (start,) = client.of(ToolCallStart)
    assert start.tool_call_id == "c1" and start.kind == "edit"
    assert start.content == [
        FileEditToolCallContent(type="diff", path=str(env / "a.txt"), new_text="one\n")
    ]
    (done,) = client.of(ToolCallProgress)
    assert done.tool_call_id == "c1" and done.status == "completed"
    assert (env / "a.txt").read_text() == "one\n"


@pytest.mark.parametrize(
    ("choice", "written"),
    [(mapping.APPROVE_ONCE, True), (mapping.REJECT, False), (None, False)],
)
async def test_ask_rule_requests_permission(env: Path, choice: str | None, written: bool) -> None:
    config = Config.model_validate(
        {"permissions": {"mode": "yolo", "rules": {"ask": {"write": [{"pattern": "*"}]}}}}
    )
    write = {"path": "a.txt", "content": "x"}
    provider = FakeProvider(
        [
            {"tool_calls": [{"id": "c1", "name": "write", "arguments": json.dumps(write)}]},
            {"text": "ok"},
        ]
    )
    client = RecordingClient(lambda tool_call, options: choice)
    async with _connect(_agent(provider, config), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("go"))
        await _settle()
    ((tool_call, options),) = client.permissions
    assert tool_call.tool_call_id == "c1"
    assert [o.option_id for o in options] == [
        mapping.APPROVE_ONCE,
        mapping.APPROVE_ALWAYS,
        mapping.REJECT,
    ]
    assert (env / "a.txt").exists() is written
    (done,) = client.of(ToolCallProgress)
    assert done.status == ("completed" if written else "failed")


async def test_ask_user_maps_to_permission_options(env: Path) -> None:
    questions = [{"question": "Which?", "options": [{"label": "A"}, {"label": "B"}]}]
    provider = FakeProvider(
        [
            {
                "tool_calls": [
                    {
                        "id": "q1",
                        "name": "ask_user",
                        "arguments": json.dumps({"questions": questions}),
                    }
                ]
            },
            {"text": "ok"},
        ]
    )
    client = RecordingClient(lambda tool_call, options: "opt_1")
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("ask me"))
    ((tool_call, options),) = client.permissions
    assert tool_call.tool_call_id == "q1" and tool_call.title == "Which?"
    assert [o.name for o in options] == ["A", "B", "Skip"]
    tool_message = provider.requests[1]["messages"][-1]
    assert json.loads(tool_message["content"]) == [{"question": "Which?", "answers": ["B"]}]


async def test_todo_write_sends_plan(env: Path) -> None:
    todos = [{"title": "one", "status": "done"}, {"title": "two", "status": "pending"}]
    provider = FakeProvider(
        [
            {
                "tool_calls": [
                    {"id": "t", "name": "todo_write", "arguments": json.dumps({"todos": todos})}
                ]
            },
            {"text": "ok"},
        ]
    )
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("plan"))
        await _settle()
    (plan,) = client.of(AgentPlanUpdate)
    assert [(e.content, e.status) for e in plan.entries] == [
        ("one", "completed"),
        ("two", "pending"),
    ]


async def test_load_session_replays_history(env: Path) -> None:
    provider = FakeProvider([{"text": "first answer"}])
    async with _connect(_agent(provider), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("first question"))

    client = RecordingClient()
    async with _connect(_agent(FakeProvider([])), client) as conn:
        listed = await conn.list_sessions(cwd=str(env))
        assert [s.session_id for s in listed.sessions] == [session.session_id]
        store = SessionStore()
        os.utime(store.sessions_dir / f"{session.session_id}.jsonl", (2e9, 2e9))
        [info] = (await conn.list_sessions(cwd=str(env))).sessions
        assert info.updated_at == "2033-05-18T03:33:20+00:00"
        await conn.load_session(cwd=str(env), session_id=session.session_id)
        await _settle()
    assert [u.content.text for u in client.of(UserMessageChunk)] == ["first question"]
    assert client.text() == "first answer"


async def test_session_lock_blocks_second_attach(env: Path) -> None:
    async with _connect(_agent(FakeProvider([])), RecordingClient()) as first:
        session = await first.new_session(cwd=str(env))
        async with _connect(_agent(FakeProvider([])), RecordingClient()) as second:
            with pytest.raises(RequestError) as excinfo:
                await second.load_session(cwd=str(env), session_id=session.session_id)
    assert "already open" in excinfo.value.data["message"]


async def test_cancel_stops_running_turn(env: Path) -> None:
    started = asyncio.Event()

    class SlowProvider(FakeProvider):
        async def _stream(self, entry):
            started.set()
            await asyncio.sleep(30)
            yield  # pragma: no cover

    client = RecordingClient()
    async with _connect(_agent(SlowProvider([{"text": "never"}])), client) as conn:
        session = await conn.new_session(cwd=str(env))
        turn = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=_prompt("slow"))
        )
        await asyncio.wait_for(started.wait(), 5)
        await conn.cancel(session_id=session.session_id)
        response = await asyncio.wait_for(turn, 5)
    assert response.stop_reason == "cancelled"


async def test_readonly_mode_denies_writes(env: Path) -> None:
    write = {"path": "a.txt", "content": "x"}
    provider = FakeProvider(
        [
            {"tool_calls": [{"id": "c1", "name": "write", "arguments": json.dumps(write)}]},
            {"text": "ok"},
        ]
    )
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        assert session.modes is not None and session.modes.current_mode_id == "yolo"
        await conn.set_session_mode(session_id=session.session_id, mode_id="readonly")
        await conn.prompt(session_id=session.session_id, prompt=_prompt("write"))
        await _settle()
    assert not (env / "a.txt").exists()
    (done,) = client.of(ToolCallProgress)
    assert done.status == "failed"


# -- pure mapping ----------------------------------------------------------------


def test_prompt_text_inlines_resources() -> None:
    blocks = [
        TextContentBlock(type="text", text="look"),
        EmbeddedResourceContentBlock(
            type="resource",
            resource=TextResourceContents(uri="file:///x.py", text="print(1)"),
        ),
        ResourceContentBlock(type="resource_link", uri="file:///y.py", name="y.py"),
    ]
    assert mapping.prompt_text(blocks) == (
        'look\n\n<context uri="file:///x.py">\nprint(1)\n</context>\n\n@file:///y.py'
    )


def test_edit_diff_and_title(tmp_path: Path) -> None:
    args = {"path": "src/a.py", "old_string": "a", "new_string": "b"}
    assert mapping.tool_diff("edit", args, tmp_path) == [
        FileEditToolCallContent(
            type="diff", path=str(tmp_path / "src/a.py"), old_text="a", new_text="b"
        )
    ]
    assert mapping.tool_title("bash", {"command": "ls -la\npwd"}) == "bash: ls -la"
    assert mapping.tool_kind("unknown") == "other"


def test_write_diff_carries_current_text(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("old\n")
    args = {"path": "a.txt", "content": "new\n"}
    [diff] = mapping.tool_diff("write", args, tmp_path) or []
    assert (diff.old_text, diff.new_text) == ("old\n", "new\n")
    [diff] = mapping.tool_diff("write", args, tmp_path, read_current=False) or []
    assert diff.old_text is None
    [diff] = mapping.tool_diff("write", {"path": "b.txt", "content": "x"}, tmp_path) or []
    assert diff.old_text is None
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("secret")
    [diff] = mapping.tool_diff("write", {"path": str(outside), "content": "x"}, tmp_path) or []
    assert diff.old_text is None


def test_approval_decisions() -> None:
    args = {"command": "git push origin"}
    assert mapping.approval_decision(mapping.APPROVE_ONCE, "bash", args) == AllowOnce()
    assert mapping.approval_decision(mapping.APPROVE_ALWAYS, "bash", args) == AllowAlways(
        pattern="git push origin"
    )
    assert mapping.approval_decision(None, "bash", args) == Deny()


def test_question_answer_skip_and_unknown() -> None:
    question = {"question": "Q", "options": [{"label": "A"}, {"label": "B"}]}
    assert mapping.question_answer(question, "skip") == {"question": "Q", "dismissed": True}
    assert mapping.question_answer(question, "opt_9") == {"question": "Q", "dismissed": True}
    assert mapping.question_answer(question, None) == {"question": "Q", "dismissed": True}


async def test_readonly_start_cannot_be_widened(env: Path) -> None:
    agent = LecodeAcpAgent(
        Config(),
        provider_factory=lambda _: FakeProvider([]),
        mode="readonly",
        attach_mcp=False,
    )
    async with _connect(agent, RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        assert session.modes is not None
        assert [m.id for m in session.modes.available_modes] == ["readonly"]
        with pytest.raises(RequestError):
            await conn.set_session_mode(session_id=session.session_id, mode_id="yolo")


async def test_safe_start_stays_hard_readonly_after_set_mode(env: Path) -> None:
    config = Config.model_validate(
        {"permissions": {"mode": "yolo", "rules": {"allow": {"write": [{"pattern": "*"}]}}}}
    )
    write = {"path": "a.txt", "content": "x"}
    provider = FakeProvider(
        [
            {"tool_calls": [{"id": "c1", "name": "write", "arguments": json.dumps(write)}]},
            {"text": "ok"},
        ]
    )
    agent = LecodeAcpAgent(
        config,
        provider_factory=lambda _: provider,
        mode="readonly",
        attach_mcp=False,
    )
    async with _connect(agent, RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.set_session_mode(session_id=session.session_id, mode_id="readonly")
        await conn.prompt(session_id=session.session_id, prompt=_prompt("write"))
    assert not (env / "a.txt").exists()


async def test_client_mcp_servers_are_attached(env: Path) -> None:
    mock = str(Path(__file__).parent / "mock_mcp_server.py")
    agent = LecodeAcpAgent(
        Config(),
        provider_factory=lambda _: FakeProvider([]),
        catalog_loader=None,
        attach_mcp=True,
    )
    async with _connect(agent, RecordingClient()) as conn:
        session = await conn.new_session(
            cwd=str(env),
            mcp_servers=[
                McpServerStdio(name="companion", command=sys.executable, args=[mock], env=[])
            ],
        )
        live = agent._sessions[session.session_id]
        assert "mcp:companion:echo" in live.runtime.registry.names()
        assert "companion" not in agent._config.mcp.servers


def test_mcp_server_config_mapping() -> None:
    http = HttpMcpServer(
        type="http",
        name="h",
        url="http://127.0.0.1:9/mcp",
        headers=[HttpHeader(name="Authorization", value="Bearer x")],
    )
    entry = mapping.mcp_server_config(http)
    assert entry is not None and entry.transport == "http"
    assert entry.headers == {"Authorization": "Bearer x"}
    stdio = McpServerStdio(
        name="s", command="srv", args=["-v"], env=[EnvVariable(name="K", value="V")]
    )
    entry = mapping.mcp_server_config(stdio)
    assert entry is not None and entry.command == "srv" and entry.env == {"K": "V"}


async def test_failed_open_releases_the_session(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import lecode.extras.mcp_client as mcp_client

    async def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("attach failed")

    monkeypatch.setattr(mcp_client, "attach_mcp", broken)
    agent = LecodeAcpAgent(Config(), provider_factory=lambda _: FakeProvider([]), attach_mcp=True)
    with pytest.raises(RuntimeError):
        await agent.new_session(cwd=str(env))
    assert agent._sessions == {}
    store = SessionStore()
    [meta] = store.list_sessions(str(env))
    lock = store.acquire_lock(store.open(meta.id))
    assert lock is not None
    lock.release()


def test_run_acp_applies_max_turns(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import lecode.acp.agent as acp_agent
    from lecode.cli import EXIT_OK, run_acp

    seen: list[int] = []

    async def fake_serve(agent: LecodeAcpAgent) -> None:
        seen.append(agent._config.agent.max_turns)

    monkeypatch.setattr(acp_agent, "serve", fake_serve)
    assert run_acp(api_key="test-key", max_turns=3) == EXIT_OK
    assert seen == [3]
