"""Tests for settings slash commands (model/permissions/…) and prefixes."""

from __future__ import annotations

import json
import re

import pytest
from tests.tui_helpers import make_app, make_blocking_app, wait_for

from lecode.config.models import Config
from lecode.permission import Decision
from lecode.slash.catalog import BUILTIN_COMMANDS

# -- /model /models ------------------------------------------------------------------


async def test_model_shows_current(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/model")
    assert f"model: {app.config.llm.model}" in out.getvalue()


async def test_model_switch_updates_everywhere(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/model anthropic/claude-sonnet-4")
    assert app.config.llm.model == "anthropic/claude-sonnet-4"
    assert app.runner.model == "anthropic/claude-sonnet-4"
    assert app.status.model == "anthropic/claude-sonnet-4"
    assert "model: anthropic/claude-sonnet-4" in out.getvalue()


async def test_model_switch_is_saved_on_the_session(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/model openai/gpt-4o")
    assert app.store.open(app.session.id).switched_model == "openai/gpt-4o"


async def test_model_switch_updates_context_window(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    # default model: deepseek/deepseek-v4-flash (1.0M window in the catalog)
    assert app.status.context_window == 1048576
    await app.handle_command("/model openai/gpt-5")
    assert app.status.context_window == 400_000


async def test_model_unique_prefix_resolves(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/model moonshotai")
    assert app.config.llm.model == "moonshotai/kimi-k2.6"


async def test_model_unknown_and_ambiguous_error(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/model nope/not-a-model")
    assert "unknown model: nope/not-a-model" in out.getvalue()
    await app.handle_command("/model openai/gpt-5-")
    assert "ambiguous model" in out.getvalue()
    assert app.config.llm.model == "deepseek/deepseek-v4-flash"  # unchanged


async def test_models_lists_catalog_and_marks_current(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/models")
    rendered = out.getvalue()
    assert "deepseek/deepseek-v4-flash (current)" in rendered
    assert "anthropic/claude-sonnet-4" in rendered
    # context size and per-million pricing shown as table columns per model
    assert re.search(r"Model\s+Context\s+In \$/M\s+Out \$/M", rendered)
    row = r"deepseek/deepseek-v4-flash \(current\)\s+1\.0M\s+\$0\.09\s+\$0\.18"
    assert re.search(row, rendered)


async def test_models_respects_hidden_models(tmp_path, monkeypatch):
    config = Config()
    config.ui.hidden_models = ["x-ai/"]
    app, _, out = make_app(tmp_path, monkeypatch, [], config=config)
    await app.handle_command("/models")
    rendered = out.getvalue()
    assert "x-ai/grok-4" not in rendered
    assert "openai/gpt-5" in rendered


# -- /thinking /reasoning -------------------------------------------------------------


async def test_thinking_show_and_set(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/thinking")
    assert "thinking: medium" in out.getvalue()
    await app.handle_command("/thinking high")
    assert app.config.llm.thinking == "high"
    await app.handle_command("/reasoning")
    assert "thinking: high" in out.getvalue()


async def test_thinking_invalid_level(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/thinking bogus")
    assert "unknown thinking level: bogus" in out.getvalue()
    assert app.config.llm.thinking == "medium"


async def test_thinking_passed_as_reasoning_effort(tmp_path, monkeypatch):
    app, provider, _ = make_app(tmp_path, monkeypatch, [{"text": "a"}, {"text": "b"}])
    await app.handle_command("/thinking high")
    await app._submit("hi")
    await app._turn_task
    assert provider.requests[-1]["kwargs"]["reasoning_effort"] == "high"
    await app.handle_command("/thinking none")
    await app._submit("again")
    await app._turn_task
    assert provider.requests[-1]["kwargs"]["reasoning_effort"] is None


async def test_thinking_updates_statusline_reasoning(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    assert app.status.reasoning is None  # at startup baseline (medium)
    await app.handle_command("/thinking high")
    assert app.status.reasoning == "High"
    await app.handle_command("/thinking none")
    assert app.status.reasoning == "None"
    await app.handle_command("/thinking medium")  # back to baseline hides it
    assert app.status.reasoning is None


async def test_thinking_baseline_comes_from_startup_config(tmp_path, monkeypatch):
    config = Config()
    config.llm.thinking = "high"
    app, _, _ = make_app(tmp_path, monkeypatch, [], config=config)
    assert app.status.reasoning is None  # starting at its own baseline
    await app.handle_command("/thinking medium")
    assert app.status.reasoning == "Medium"
    await app.handle_command("/thinking high")  # return to baseline
    assert app.status.reasoning is None


# -- /permissions /mode /toggle ---------------------------------------------------------


async def test_permissions_shows_mode_and_rules(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/permissions")
    rendered = out.getvalue()
    assert "permission mode: yolo" in rendered
    assert "rules: 0 allow · 0 ask · 0 deny" in rendered


async def test_permissions_switch_affects_checker(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    checker = app.runtime.ctx.permission_checker
    assert checker.check("bash", {"command": "ls"}).decision == Decision.ALLOW
    await app.handle_command("/permissions readonly")
    assert "permission mode: readonly" in out.getvalue()
    assert app.config.permissions.mode == "readonly"
    assert checker.check("bash", {"command": "ls"}).decision == Decision.DENY


async def test_permissions_unknown_mode_errors(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/permissions bogus")
    assert "unknown mode: bogus" in out.getvalue()
    assert app.runtime.ctx.permission_checker.mode == "yolo"


async def test_mode_alias_switches(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/mode readonly")
    assert app.runtime.ctx.permission_checker.mode == "readonly"
    assert (
        app.runtime.ctx.permission_checker.check("write", {"path": "x"}).decision == Decision.DENY
    )


async def test_toggle_cycles_readonly_yolo(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/toggle")
    assert app.runtime.ctx.permission_checker.mode == "readonly"
    await app.handle_command("/toggle")
    assert app.runtime.ctx.permission_checker.mode == "yolo"
    assert out.getvalue().count("permission mode:") >= 2


async def test_safe_session_stays_readonly_and_says_so(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [], read_only=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for command in ("/permissions yolo", "/toggle", "/mode yolo"):
        await app.handle_command(command)
        checker = app.runtime.ctx.permission_checker
        assert checker.mode == "readonly"
        assert checker.check("bash", {"command": "ls"}).decision == Decision.DENY
        app.set_cwd(elsewhere)
    rendered = out.getvalue()
    assert "permission mode: yolo" not in rendered
    assert rendered.count("permission mode: readonly (kept read-only by --safe") == 3


async def test_safe_session_workers_stay_in_the_shared_checkout(tmp_path, monkeypatch):
    from tests.fakes import FakeProvider
    from tests.test_worker_controls import commit, git

    app, _, _ = make_app(tmp_path, monkeypatch, [], read_only=True)
    git(tmp_path, "init", "-b", "main")
    commit(tmp_path, "base\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    app.set_cwd(elsewhere)
    await app.handle_command("/permissions yolo")
    ctx = app.runtime.ctx
    ctx.auto_approve = True
    write = {"path": "new.txt", "content": "written"}
    ctx.extras["provider"] = FakeProvider(
        [
            {"tool_calls": [{"id": "w", "name": "write", "arguments": json.dumps(write)}]},
            {"text": "done"},
        ]
    )
    manager = ctx.extras["workers"]
    try:
        _, result = await ctx.extras["registry"].dispatch_result(
            "create",
            "task",
            '{"agent":"general","prompt":"Implement","run_in_background":true}',
            ctx,
        )
        assert not result.is_error, result.content
        worker = manager.get(result.metadata["worker_id"])
        await manager.wait(worker.id)
        assert worker.worktree is None
        assert worker.cwd == elsewhere
        assert not list(tmp_path.rglob("new.txt"))
    finally:
        await manager.shutdown()


async def test_read_only_agent_switch_reports_both_modes(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    assert app.cycle_agent() == "plan"
    await app.handle_command("/permissions yolo")
    assert app.runtime.ctx.permission_checker.mode == "readonly"
    rendered = out.getvalue()
    assert "permission mode: yolo (the plan agent stays read-only)" in rendered
    assert "--safe" not in rendered


@pytest.mark.parametrize(
    ("command", "why"),
    [
        ("/worktree feat", "git worktree add"),
        ("/wt-merge", "git merge"),
        ("/init", "writes AGENTS.md"),
    ],
)
async def test_safe_session_refuses_commands_that_write(tmp_path, monkeypatch, command, why):
    from tests.test_worktree import git_sync, make_repo

    await make_repo(tmp_path)
    worktrees = git_sync(tmp_path, "worktree", "list")
    app, _, out = make_app(tmp_path, monkeypatch, [], read_only=True)
    await app.handle_command(command)
    rendered = out.getvalue()
    assert f"{command.split()[0]}: refused under --safe" in rendered
    assert why in rendered
    assert app.runtime.ctx.cwd == tmp_path
    assert git_sync(tmp_path, "worktree", "list") == worktrees
    assert not (tmp_path / "AGENTS.md").exists()


# -- /memory /hooks /agents /queue /btw /copy ----------------------------------------------


async def test_memory_routes_to_memory_command(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/memory")
    assert "long-term memory is empty" in out.getvalue()
    await app.handle_command("/memory search nope")
    assert "(no matches)" in out.getvalue()


async def test_memory_disabled(tmp_path, monkeypatch):
    config = Config()
    config.memory.enabled = False
    app, _, out = make_app(tmp_path, monkeypatch, [], config=config)
    await app.handle_command("/memory")
    assert "memory is disabled" in out.getvalue()


async def test_hooks_none_configured(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/hooks")
    assert "no hooks configured" in out.getvalue()


async def test_hooks_lists_handlers(tmp_path, monkeypatch):
    config = Config()
    config.hooks = {"PreToolUse": ["./check.sh"], "Stop": ["./notify.sh"]}
    app, _, out = make_app(tmp_path, monkeypatch, [], config=config)
    await app.handle_command("/hooks")
    rendered = out.getvalue()
    assert "PreToolUse: ./check.sh" in rendered
    assert "Stop: ./notify.sh" in rendered


async def test_agents_lists_primaries_and_subagents(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/agents")
    rendered = out.getvalue()
    assert "primaries:" in rendered
    assert "build (current)" in rendered
    assert "plan — Read-only planning agent." in rendered
    assert "subagents:" in rendered
    assert "explore" in rendered


async def test_queue_empty_and_pending(tmp_path, monkeypatch):
    app, provider, out = make_blocking_app(tmp_path, monkeypatch)
    await app.handle_command("/queue")
    assert "(queues empty)" in out.getvalue()
    await app._submit("go")
    await wait_for(lambda: len(provider.requests) == 1)
    await app._submit("later-msg")
    await app._submit("steer-msg", steer=True)
    out.truncate(0)
    out.seek(0)
    await app.handle_command("/queue")
    rendered = out.getvalue()
    assert "steered:" in rendered and "steer-msg" in rendered
    assert "queued:" in rendered and "later-msg" in rendered
    provider.blocked = False
    provider.release.set()
    await wait_for(lambda: not app._turn_running())


async def test_btw_note_prepended_to_next_submission(tmp_path, monkeypatch):
    app, provider, out = make_app(tmp_path, monkeypatch, [{"text": "ok"}])
    await app.handle_command("/btw use python 3.12 syntax")
    assert "noted — included with your next message" in out.getvalue()
    await app._submit("write the script")
    await app._turn_task
    content = provider.requests[-1]["messages"][-1]["content"]
    assert "use python 3.12 syntax" in content
    assert "write the script" in content
    # consumed: the following submission is clean
    app2_script = [{"text": "ok"}]
    app._runner.provider.script = app2_script
    await app._submit("another")
    await app._turn_task
    assert provider.requests[-1]["messages"][-1]["content"] == "another"


async def test_btw_usage_error(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/btw")
    assert "usage: /btw <note>" in out.getvalue()


async def test_copy_nothing_and_copy_response(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [{"text": "the answer"}])
    await app.handle_command("/copy")
    assert "nothing to copy" in out.getvalue()
    monkeypatch.setattr("lecode.tui.app.copy_to_clipboard", _copy_ok)
    await app._submit("hi")
    await app._turn_task
    await app.handle_command("/copy")
    assert "copied 10 chars" in out.getvalue()


async def _copy_ok(text) -> bool:
    return True


# -- /help /welcome /quit / stubs / dispatch ----------------------------------------------


async def test_help_lists_grouped_commands(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/help")
    rendered = out.getvalue()
    assert "Sessions:" in rendered
    assert "/new — Start a new session" in rendered
    assert "Permissions:" in rendered
    assert "Power features:" in rendered


async def test_help_one_command_shows_hint(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/help rewind")
    assert "/rewind [seq] — Rewind to an earlier point" in out.getvalue()


async def test_help_unknown_command(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/help bogus")
    assert "unknown command: /bogus" in out.getvalue()


async def test_welcome_cheat_sheet(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/welcome")
    rendered = out.getvalue()
    assert "cheat sheet" in rendered
    assert "Alt-Enter" in rendered


async def test_quit_and_exit_via_registry(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/quit")
    assert app._quit is True
    app._quit = False
    await app.handle_command("/exit")
    assert app._quit is True


async def test_every_catalog_command_dispatches(tmp_path, monkeypatch):
    """No stub handlers remain: every catalog name resolves to a real handler."""
    from lecode.slash.handlers import _HANDLERS, _make_stub

    app, _, out = make_app(tmp_path, monkeypatch, [])
    for name, _ in BUILTIN_COMMANDS:
        command = app.commands.get(name)
        assert command is not None
        assert name in _HANDLERS, f"/{name} is still a stub"
    stub = _make_stub("demo")
    await stub(app, [])
    assert "/demo is not yet available" in out.getvalue()


async def test_unique_prefix_dispatch(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/sess")
    assert "session: test-session" in out.getvalue()


async def test_ambiguous_prefix_message(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/mod")
    rendered = out.getvalue()
    assert "ambiguous command: /mod" in rendered
    assert "/model" in rendered and "/mode" in rendered


async def test_unknown_command_message(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app.handle_command("/bogus arg")
    assert "unknown command: /bogus" in out.getvalue()


# -- prefixes (.persona, @agent) --------------------------------------------------------------


async def test_persona_prefix_adds_system_overlay(tmp_path, monkeypatch):
    app, provider, _ = make_app(tmp_path, monkeypatch, [{"text": "reviewed"}])
    await app._submit(".reviewer check this code")
    await app._turn_task
    messages = provider.requests[-1]["messages"]
    assert messages[0]["role"] == "system"  # base system prompt
    overlay = messages[1]
    assert overlay["role"] == "system"
    assert len(overlay["content"]) > 0  # the reviewer persona body
    assert messages[-1] == {"role": "user", "content": "check this code"}
    # overlay is not persisted to the session file
    stored = app.store.load_for_model(app.session)
    assert all(m.get("role") != "system" for m in stored)


async def test_persona_unknown_falls_through_as_text(tmp_path, monkeypatch):
    app, provider, _ = make_app(tmp_path, monkeypatch, [{"text": "ok"}])
    await app._submit(".notapersona hello")
    await app._turn_task
    assert provider.requests[-1]["messages"][-1] == {
        "role": "user",
        "content": ".notapersona hello",
    }


async def test_persona_without_text_is_usage_error(tmp_path, monkeypatch):
    app, _, out = make_app(tmp_path, monkeypatch, [])
    await app._submit(".reviewer")
    assert "usage: .reviewer <text>" in out.getvalue()


async def test_agent_mention_prepends_routing_note(tmp_path, monkeypatch):
    app, provider, _ = make_app(tmp_path, monkeypatch, [{"text": "ok"}])
    await app._submit("@plan design the schema")
    await app._turn_task
    content = provider.requests[-1]["messages"][-1]["content"]
    assert "@plan" in content
    assert "design the schema" in content
