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
from types import SimpleNamespace
from typing import Any

import pytest
from acp import RequestError, connect_to_agent, run_agent
from acp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AllowedOutcome,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    DeniedOutcome,
    EmbeddedResourceContentBlock,
    EnvVariable,
    FileEditToolCallContent,
    HttpHeader,
    HttpMcpServer,
    ImageContentBlock,
    McpServerStdio,
    RequestPermissionResponse,
    ResourceContentBlock,
    SessionInfoUpdate,
    TextContentBlock,
    TextResourceContents,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
    UserMessageChunk,
)
from tests.fakes import FakeProvider, sample_catalog

from lecode.acp import agent as acp_agent
from lecode.acp import mapping
from lecode.acp.agent import LecodeAcpAgent
from lecode.agent.runner import CompactionFinished, CompactionStarted, UsageTotals
from lecode.config.models import Config
from lecode.extras.workers import WORKER_EXTRA
from lecode.permission.checker import AllowAlways, AllowOnce, Deny
from lecode.providers.types import CompletedMessage
from lecode.session.storage import SessionStore
from lecode.session.title import TITLE_PROMPT

Chooser = Callable[[Any, list[Any]], str | None]


class AcpProvider(FakeProvider):
    """A scripted provider whose session-title requests never use the script."""

    def __init__(self, script: list[Any], title: str | None = None) -> None:
        super().__init__(script)
        self.title = title
        self.title_requests: list[str] = []

    async def complete(self, messages: list[dict], model: str, **kwargs: Any) -> CompletedMessage:
        if messages and messages[0].get("content") == TITLE_PROMPT:
            self.title_requests.append(str(messages[-1]["content"]))
            return CompletedMessage(content=self.title or "")
        return await super().complete(messages, model, **kwargs)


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


def _agent(provider: FakeProvider, config: Config | None = None, **kwargs: Any) -> LecodeAcpAgent:
    async def catalog(_: Config):
        return sample_catalog()

    return LecodeAcpAgent(
        config or Config(),
        provider_factory=lambda _: provider,
        catalog_loader=catalog,
        attach_mcp=False,
        **kwargs,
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
    agent = _agent(AcpProvider([]))
    response = await agent.initialize(protocol_version=1)
    caps = response.agent_capabilities
    assert caps is not None and caps.load_session is True
    assert caps.session_capabilities is not None and caps.session_capabilities.list is not None
    assert response.agent_info is not None and response.agent_info.name == "lecode"


async def test_prompt_streams_text_and_persists(env: Path) -> None:
    provider = AcpProvider([{"text": ["Hel", "lo"]}])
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
    provider = AcpProvider(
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
    provider = AcpProvider(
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
    provider = AcpProvider(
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
    provider = AcpProvider(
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
    provider = AcpProvider([{"text": "first answer"}])
    async with _connect(_agent(provider), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("first question"))

    client = RecordingClient()
    async with _connect(_agent(AcpProvider([])), client) as conn:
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
    async with _connect(_agent(AcpProvider([])), RecordingClient()) as first:
        session = await first.new_session(cwd=str(env))
        async with _connect(_agent(AcpProvider([])), RecordingClient()) as second:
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
    provider = AcpProvider(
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
        provider_factory=lambda _: AcpProvider([]),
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
    provider = AcpProvider(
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
        provider_factory=lambda _: AcpProvider([]),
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
    agent = LecodeAcpAgent(Config(), provider_factory=lambda _: AcpProvider([]), attach_mcp=True)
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


# -- commands, config options, images, usage, titles --------------------------------


async def test_initialize_advertises_images(env: Path) -> None:
    response = await _agent(AcpProvider([])).initialize(protocol_version=1)
    caps = response.agent_capabilities
    assert caps is not None and caps.prompt_capabilities is not None
    assert caps.prompt_capabilities.image is True


async def test_open_sends_commands_usage_and_config_options(env: Path) -> None:
    skill = Path(os.environ["LECODE_SKILLS_DIR"]) / "greet"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\ndescription: Say hello\n---\nSay hello.\n")
    client = RecordingClient()
    async with _connect(_agent(AcpProvider([])), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await _settle()
    options = {o.id: o for o in session.config_options or []}
    assert options["model"].current_value == "deepseek/deepseek-v4-flash"
    assert "openai/gpt-4o" in {o.value for o in options["model"].options}
    assert options["model"].category == "model"
    assert options["thinking"].current_value == "auto"
    commands = client.of(AvailableCommandsUpdate)[0].available_commands
    assert {c.name for c in commands} == {"compact", "mode", "status", "greet"}
    usage = client.of(UsageUpdate)[0]
    assert usage.used == 0 and usage.size == 1048576


async def test_set_config_option_switches_model_per_session(env: Path) -> None:
    provider = AcpProvider([{"text": "a"}, {"text": "b"}])
    async with _connect(_agent(provider), RecordingClient()) as conn:
        first = await conn.new_session(cwd=str(env))
        second = await conn.new_session(cwd=str(env))
        response = await conn.set_config_option(
            config_id="model", session_id=first.session_id, value="openai/gpt-4o"
        )
        await conn.set_config_option(
            config_id="thinking", session_id=first.session_id, value="high"
        )
        await conn.prompt(session_id=first.session_id, prompt=_prompt("hi"))
        await conn.prompt(session_id=second.session_id, prompt=_prompt("hi"))
        with pytest.raises(RequestError):
            await conn.set_config_option(
                config_id="model", session_id=first.session_id, value="no/such-model"
            )
        with pytest.raises(RequestError):
            await conn.set_config_option(
                config_id="thinking", session_id=first.session_id, value="extreme"
            )
    assert {o.id: o.current_value for o in response.config_options}["model"] == "openai/gpt-4o"
    assert [r["model"] for r in provider.requests] == [
        "openai/gpt-4o",
        "deepseek/deepseek-v4-flash",
    ]


async def test_status_command_answers_without_the_model(env: Path) -> None:
    provider = AcpProvider([])
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        response = await conn.prompt(session_id=session.session_id, prompt=_prompt("/status"))
        await _settle()
    assert response.stop_reason == "end_turn"
    assert "context: " in client.text() and "cost: $" in client.text()
    assert "(session)" in client.text()
    assert provider.requests == []


async def test_compact_command_needs_history(env: Path) -> None:
    provider = AcpProvider([])
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/compact"))
        await _settle()
    assert "not enough history to compact" in client.text()
    assert provider.requests == []


async def test_skill_command_sends_the_skill_body(env: Path) -> None:
    skill = Path(os.environ["LECODE_SKILLS_DIR"]) / "greet"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\ndescription: Say hello\n---\nSay hello.\n")
    provider = AcpProvider([{"text": "hello"}])
    async with _connect(_agent(provider), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/greet to Bob"))
    content = provider.requests[0]["messages"][-1]["content"]
    assert content.startswith("Say hello.") and content.endswith("to Bob")


async def test_unknown_slash_text_goes_to_the_model(env: Path) -> None:
    provider = AcpProvider([{"text": "ok"}])
    async with _connect(_agent(provider), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/etc/hosts is odd"))
    assert provider.requests[0]["messages"][-1]["content"] == "/etc/hosts is odd"


def _image_prompt() -> list[Any]:
    return [
        TextContentBlock(type="text", text="what is this?"),
        ImageContentBlock(type="image", mime_type="image/png", data="iVBORw0KGgo="),
    ]


async def test_image_prompt_reaches_a_vision_model(env: Path) -> None:
    config = Config()
    config.llm.model = "openai/gpt-4o"
    provider = AcpProvider([{"text": "a cat"}])
    async with _connect(_agent(provider, config), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_image_prompt())
    content = provider.requests[0]["messages"][-1]["content"]
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64,iVBORw0KGgo="


async def test_image_prompt_refused_by_a_text_model(env: Path) -> None:
    provider = AcpProvider([])
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        response = await conn.prompt(session_id=session.session_id, prompt=_image_prompt())
        await _settle()
    assert response.stop_reason == "refusal"
    assert "does not support image input" in client.text()
    assert provider.requests == []


async def test_first_prompt_titles_the_session(env: Path) -> None:
    provider = AcpProvider([{"text": "ok", "usage": {"input_tokens": 50, "output_tokens": 5}}])
    provider.title = "Fix login bug"
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("fix the login bug"))
        for _ in range(50):
            await _settle()
            if client.of(SessionInfoUpdate):
                break
    assert provider.title_requests == ["fix the login bug"]
    assert client.of(SessionInfoUpdate)[0].title == "Fix login bug"
    assert SessionStore().open(session.session_id).meta.name == "Fix login bug"
    usage = client.of(UsageUpdate)[-1]
    assert usage.used == 50 and usage.cost is not None and usage.cost.amount > 0


async def test_title_arriving_mid_answer_keeps_the_answer(env: Path) -> None:
    client = RecordingClient()

    streaming = asyncio.Event()

    class TitleFirst(AcpProvider):
        async def complete(self, *args: Any, **kwargs: Any) -> CompletedMessage:
            await streaming.wait()
            return await super().complete(*args, **kwargs)

        async def _stream(self, entry: Any) -> AsyncIterator[Any]:
            streaming.set()
            async with asyncio.timeout(5):
                while not client.of(SessionInfoUpdate):
                    await asyncio.sleep(0)
            async for event in super()._stream(entry):
                yield event

    provider = TitleFirst([{"text": "the answer"}], title="Fix login bug")
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("hi"))
    assert client.text() == "the answer"
    store = SessionStore()
    messages = store.load_for_model(store.open(session.session_id))
    assert [m["role"] for m in messages] == ["user", "assistant"]


async def test_load_session_is_not_retitled(env: Path) -> None:
    store = SessionStore()
    named = store.create("kept-name", str(env))
    provider = AcpProvider([{"text": "ok"}], title="New title")
    async with _connect(_agent(provider), RecordingClient()) as conn:
        await conn.load_session(cwd=str(env), session_id=named.id)
        await conn.prompt(session_id=named.id, prompt=_prompt("hi"))
        await _settle()
    assert provider.title_requests == []
    assert SessionStore().open(named.id).meta.name == "kept-name"


def test_parse_command() -> None:
    assert mapping.parse_command("/status") == ("status", "")
    assert mapping.parse_command("/greet  to Bob ") == ("greet", "to Bob")
    assert mapping.parse_command("hello /status") is None
    assert mapping.parse_command("/") is None
    assert mapping.parse_command("/etc/hosts") is None


def _write_skill(name: str, description: str = "Say hello") -> None:
    skill = Path(os.environ["LECODE_SKILLS_DIR"]) / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\ndescription: {description}\n---\nDo {name}.\n")


async def test_new_skills_are_announced_before_the_next_prompt(env: Path) -> None:
    provider = AcpProvider([{"text": "a"}, {"text": "b"}])
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await _settle()
        await conn.prompt(session_id=session.session_id, prompt=_prompt("hi"))
        _write_skill("review-pr")
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/review-pr 12"))
        await _settle()
    updates = client.of(AvailableCommandsUpdate)
    assert len(updates) == 2
    assert "review-pr" in {c.name for c in updates[-1].available_commands}
    assert provider.requests[-1]["messages"][-1]["content"] == "Do review-pr.\n\n12"


async def test_mode_command_switches_and_reports(env: Path) -> None:
    provider = AcpProvider([])
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/mode readonly"))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/mode"))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/mode root"))
        await _settle()
    assert [u.current_mode_id for u in client.of(CurrentModeUpdate)] == ["readonly"]
    text = client.text()
    assert "mode: readonly (available: readonly, yolo)" in text
    assert "mode not available: root" in text
    assert provider.requests == []


async def test_mode_command_cannot_widen_a_readonly_start(env: Path) -> None:
    client = RecordingClient()
    async with _connect(_agent(AcpProvider([]), mode="readonly"), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/mode yolo"))
        await _settle()
    assert "mode not available: yolo" in client.text()
    assert client.of(CurrentModeUpdate) == []


async def test_compact_command_with_history_reports_a_compaction_card(env: Path) -> None:
    script = [{"text": f"answer {i}"} for i in range(3)] + [{"text": "summary of the work"}]
    provider = AcpProvider(script)
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        for i in range(3):
            await conn.prompt(session_id=session.session_id, prompt=_prompt(f"question {i}"))
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/compact"))
        await _settle()
    start = next(u for u in client.of(ToolCallStart) if u.title == "Compacting context")
    done = [u for u in client.of(ToolCallProgress) if u.tool_call_id == start.tool_call_id]
    assert start.field_meta["contextCompaction"]["trigger"] == "manual"
    assert done[-1].status == "completed"
    assert done[-1].field_meta["contextCompaction"]["version"] == 1
    assert "compacted 2 messages" in client.text()
    events = [r for r in SessionStore().read_records(SessionStore().open(session.session_id))]
    assert any(getattr(r, "kind", None) == "compact" for r in events)


async def test_auto_compaction_events_become_a_card(env: Path) -> None:
    agent = _agent(AcpProvider([]))
    client = RecordingClient()
    async with _connect(agent, client) as conn:
        session = await conn.new_session(cwd=str(env))
        live = agent._sessions[session.session_id]
        await agent._on_event(live, CompactionStarted(context_tokens=900, threshold=800))
        await agent._on_event(live, CompactionFinished(summary_chars=40))
        await _settle()
    start = client.of(ToolCallStart)[-1]
    assert start.field_meta["contextCompaction"] == {
        "version": 1,
        "trigger": "auto",
        "preTokens": 900,
    }
    assert client.of(ToolCallProgress)[-1].status == "completed"


async def test_delete_session_removes_it(env: Path) -> None:
    async with _connect(_agent(AcpProvider([])), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.delete_session(session_id=session.session_id)
        listed = await conn.list_sessions()
        with pytest.raises(RequestError):
            await conn.delete_session(session_id=session.session_id)
    assert session.session_id not in {s.session_id for s in listed.sessions}


async def test_delete_session_refuses_a_session_held_elsewhere(env: Path) -> None:
    store = SessionStore()
    held = store.create("held", str(env))
    lock = store.acquire_lock(held)
    try:
        async with _connect(_agent(AcpProvider([])), RecordingClient()) as conn:
            with pytest.raises(RequestError):
                await conn.delete_session(session_id=held.id)
    finally:
        if lock is not None:
            lock.release()
    assert SessionStore().open(held.id).id == held.id


async def test_worker_progress_becomes_a_card_and_counts_usage(env: Path) -> None:
    agent = _agent(AcpProvider([]))
    client = RecordingClient()
    async with _connect(agent, client) as conn:
        session = await conn.new_session(cwd=str(env))
        live = agent._sessions[session.session_id]
        progress = live.runtime.ctx.extras[WORKER_EXTRA].progress
        worker = SimpleNamespace(
            id="w1",
            agent="explore",
            description="find the bug",
            state="running",
            usage_totals=UsageTotals(input_tokens=100, output_tokens=10, cost_usd=0.5),
            usage_incomplete=False,
            result=None,
            error=None,
        )
        await progress(worker)
        worker.state = "done"
        worker.usage_totals = UsageTotals(input_tokens=300, output_tokens=30, cost_usd=1.5)
        worker.result = SimpleNamespace(final_text="found it")
        await progress(worker)
        await _settle()
    start = client.of(ToolCallStart)[-1]
    assert start.tool_call_id == "worker-w1"
    assert start.title == "@explore: find the bug" and start.status == "in_progress"
    done = client.of(ToolCallProgress)[-1]
    assert done.status == "completed" and done.content[0].content.text == "found it"
    assert live.usage.input == 300 and live.usage.cost == 1.5


async def test_model_pick_survives_a_reload(env: Path) -> None:
    async with _connect(_agent(AcpProvider([])), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.set_config_option(
            config_id="model", session_id=session.session_id, value="openai/gpt-4o"
        )
        await conn.close_session(session_id=session.session_id)
        loaded = await conn.load_session(cwd=str(env), session_id=session.session_id)
    model = {o.id: o.current_value for o in loaded.config_options or []}["model"]
    assert model == "openai/gpt-4o"


async def test_pinned_model_wins_over_a_saved_pick(env: Path) -> None:
    store = SessionStore()
    saved = store.create("saved", str(env))
    store.set_model(saved, "openai/gpt-4o")
    async with _connect(_agent(AcpProvider([]), model_pinned=True), RecordingClient()) as conn:
        loaded = await conn.load_session(cwd=str(env), session_id=saved.id)
    model = {o.id: o.current_value for o in loaded.config_options or []}["model"]
    assert model == "deepseek/deepseek-v4-flash"


async def test_usage_updates_do_not_reread_the_session(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    real = acp_agent.session_stats

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(acp_agent, "session_stats", counting)
    script = [{"text": "ok", "usage": {"input_tokens": 70, "output_tokens": 7}}] * 3
    client = RecordingClient()
    async with _connect(_agent(AcpProvider(script)), client) as conn:
        session = await conn.new_session(cwd=str(env))
        opened = calls
        for _ in range(3):
            await conn.prompt(session_id=session.session_id, prompt=_prompt("hi"))
        await _settle()
    assert calls == opened == 1
    usage = client.of(UsageUpdate)[-1]
    assert usage.used == 70 and usage.cost is not None and usage.cost.amount > 0


def _option(options: list[Any] | None, option_id: str) -> Any:
    return {o.id: o for o in options or []}[option_id]


async def test_mode_is_a_config_option(env: Path) -> None:
    async with _connect(_agent(AcpProvider([])), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
    mode = _option(session.config_options, "mode")
    assert mode.category == "mode" and mode.current_value == "yolo"
    assert [o.value for o in mode.options] == ["yolo", "readonly"]
    assert session.modes is not None and session.modes.current_mode_id == "yolo"


async def test_mode_config_option_applies_the_mode(env: Path) -> None:
    write = {"path": "a.txt", "content": "x"}
    provider = AcpProvider(
        [
            {"tool_calls": [{"id": "c1", "name": "write", "arguments": json.dumps(write)}]},
            {"text": "ok"},
        ]
    )
    client = RecordingClient()
    async with _connect(_agent(provider), client) as conn:
        session = await conn.new_session(cwd=str(env))
        response = await conn.set_config_option(
            config_id="mode", session_id=session.session_id, value="readonly"
        )
        with pytest.raises(RequestError):
            await conn.set_config_option(
                config_id="mode", session_id=session.session_id, value="root"
            )
        await conn.prompt(session_id=session.session_id, prompt=_prompt("write"))
        await _settle()
    assert _option(response.config_options, "mode").current_value == "readonly"
    assert not (env / "a.txt").exists()


async def test_readonly_start_offers_only_readonly_in_the_option(env: Path) -> None:
    async with _connect(_agent(AcpProvider([]), mode="readonly"), RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        with pytest.raises(RequestError):
            await conn.set_config_option(
                config_id="mode", session_id=session.session_id, value="yolo"
            )
    mode = _option(session.config_options, "mode")
    assert [o.value for o in mode.options] == ["readonly"]


async def test_mode_changes_keep_the_option_in_step(env: Path) -> None:
    client = RecordingClient()
    async with _connect(_agent(AcpProvider([])), client) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.set_session_mode(session_id=session.session_id, mode_id="readonly")
        await conn.prompt(session_id=session.session_id, prompt=_prompt("/mode yolo"))
        await _settle()
    updates = [
        _option(u.config_options, "mode").current_value for u in client.of(ConfigOptionUpdate)
    ]
    assert updates == ["readonly", "yolo"]


async def test_thinking_options_follow_the_model(env: Path) -> None:
    from lecode.providers.catalog import Catalog, ReasoningInfo

    first, second = sample_catalog().all()[:2]
    flash = first.model_copy(
        update={
            "reasoning": ReasoningInfo(
                efforts=["max", "high", "low"], default_effort="high", mandatory=True
            )
        }
    )
    provider = AcpProvider([{"text": "ok"}])
    config = Config()
    config.llm.model = second.id
    agent = _agent(provider, config)

    async def catalog(_: Config) -> Catalog:
        return Catalog([flash, second])

    agent._catalog_loader = catalog
    async with _connect(agent, RecordingClient()) as conn:
        session = await conn.new_session(cwd=str(env))
        await conn.set_config_option(
            config_id="thinking", session_id=session.session_id, value="medium"
        )
        response = await conn.set_config_option(
            config_id="model", session_id=session.session_id, value=flash.id
        )
        thinking = _option(response.config_options, "thinking")
        assert thinking.current_value == "auto"
        assert [o.value for o in thinking.options] == ["auto", "low", "high", "max"]
        # Clients may resend a saved level the model does not list; it stays visible.
        response = await conn.set_config_option(
            config_id="thinking", session_id=session.session_id, value="medium"
        )
        thinking = _option(response.config_options, "thinking")
        assert thinking.current_value == "medium"
        assert "medium" in [o.value for o in thinking.options]
        await conn.prompt(session_id=session.session_id, prompt=_prompt("hi"))
    assert provider.requests[0]["kwargs"]["reasoning_effort"] == "medium"
