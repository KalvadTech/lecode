"""Tests for ``/status``: context split and session cost."""

from __future__ import annotations

from tests.tui_helpers import make_app

from lecode.agent.builder import refresh_system_prompt, runtime_prompt_sections
from lecode.slash.commands.status import context_breakdown, render_status


def _spec(name: str, description: str = "d") -> dict:
    return {"type": "function", "function": {"name": name, "description": description}}


def _parts(groups) -> dict[str, dict[str, int]]:
    return {g.label: dict(g.part_tokens) for g in groups}


def test_breakdown_groups_by_source():
    sections = [("base", "b" * 400), ("AGENTS.md", "a" * 400)]
    specs = [_spec("read"), _spec("mcp:docs:search"), _spec("mcp:docs:fetch"), _spec("mcp:git:log")]
    history = [
        {"role": "system", "content": "ignored, counted through sections"},
        {"role": "user", "content": "u" * 40},
        {"role": "assistant", "content": "x" * 40, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "t" * 400},
    ]
    groups, total, attachments = context_breakdown(sections, specs, history, 0)
    parts = _parts(groups)
    assert [g.label for g in groups] == ["system prompt", "tool schemas", "messages"]
    assert set(parts["system prompt"]) == {"base", "AGENTS.md"}
    assert set(parts["tool schemas"]) == {"built-in", "mcp docs", "mcp git"}
    assert parts["tool schemas"]["mcp docs"] > parts["tool schemas"]["mcp git"]
    assert set(parts["messages"]) == {"user", "assistant", "tool results"}
    assert parts["messages"]["assistant"] > parts["messages"]["user"]
    assert attachments == 0
    assert total == sum(g.chars for g in groups) // 4


def test_breakdown_scales_to_the_measured_total():
    sections = [("base", "b" * 300), ("memory", "m" * 100)]
    groups, total, _ = context_breakdown(sections, [], [], 1000)
    assert total == 1000
    assert _parts(groups)["system prompt"] == {"base": 750, "memory": 250}
    assert sum(g.tokens for g in groups) == 1000


def test_breakdown_counts_attachments_apart():
    history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:" + "A" * 10_000}},
            ],
        }
    ]
    groups, _, attachments = context_breakdown([], [], history, 0)
    assert attachments == 1
    assert groups[0].parts == [("user", 4)]


def test_render_lists_groups_free_space_and_cost():
    groups, total, _ = context_breakdown([("base", "b" * 4000)], [_spec("read")], [], 2000)
    text = render_status(
        groups,
        total,
        10_000,
        measured=True,
        attachments=0,
        pending=2,
        usage=(1500, 300, 0.0123, False),
    )
    assert text.startswith("context: 2.0k / 10.0k (20%)")
    assert "system prompt" in text and "tool schemas" in text and "built-in" in text
    assert "free" in text and "80%" in text
    assert "2 pending /add file(s)" in text
    assert "cost: $0.0123 (session, workers included) · 1.5k in / 0.3k out" in text
    assert "estimated, no model call yet" not in text


def test_runtime_sections_join_to_the_system_prompt(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    (tmp_path / "AGENTS.md").write_text("project rules\n")
    prompt = refresh_system_prompt(app.runtime)
    sections = runtime_prompt_sections(app.runtime)
    assert "\n\n".join(text for _, text in sections) == prompt
    assert "AGENTS.md" in dict(sections)


async def test_status_command_shows_context_and_cost(tmp_path, monkeypatch):
    script = [{"text": "hi", "usage": {"input_tokens": 1200, "output_tokens": 5}}]
    app, _, out = make_app(tmp_path, monkeypatch, script)
    await app._submit("hello")
    await app._turn_task
    await app.handle_command("/status")
    rendered = out.getvalue()
    assert "context: " in rendered
    assert "system prompt" in rendered
    assert "tool schemas" in rendered
    assert "messages" in rendered
    assert "1.2k in / 5 out" in rendered
    assert "cost: $" in rendered
