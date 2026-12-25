"""The model's reasoning survives tool loops, sessions and refusals, byte for byte."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx
from tests.fakes import FakeProvider, sample_catalog
from tests.test_agent_runner import EchoTool, collect_events
from tests.test_provider_client import BASE, CHAT_URL, _chunk, _sse, _sse_route

from lecode.agent.runner import AgentRunner, Error, LlmResponse, Retrying
from lecode.agent.tools.base import ToolRegistry
from lecode.extras.export import _shareable_jsonl, export_html, export_markdown, share_gist
from lecode.providers.budget import BudgetedProvider, CostLimitError
from lecode.providers.openai_compat import ChatClient, ProviderError
from lecode.providers.reasoning import merge_reasoning_details, outgoing_messages
from lecode.providers.types import ReasoningDetails, TokenDelta
from lecode.session.compaction import compact_session, estimate_request
from lecode.session.storage import SessionStore

CLAUDE = "anthropic/claude-opus-5.6"
SIBLING = "anthropic/claude-sonnet-5.6"
DEEPSEEK = "deepseek/deepseek-v4-flash"
CLAUDE_FORMAT = "anthropic-claude-v1"

SIGNED = {
    "type": "reasoning.text",
    "text": "I should echo.",
    "signature": "sig-ONE==",
    "format": CLAUDE_FORMAT,
    "index": 0,
}
CALL = [{"id": "c1", "name": "echo", "arguments": '{"text": "one"}'}]
USER = {"role": "user", "content": "go"}


def signed(text: str, signature: str) -> dict:
    return {**SIGNED, "text": text, "signature": signature}


def refusal(status: int = 400) -> ProviderError:
    return ProviderError("Invalid `signature` in `thinking` block", status=status)


@pytest.fixture
def store(tmp_path, monkeypatch) -> SessionStore:
    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "config"))
    return SessionStore()


def make_runner(tool_ctx, script, *, model=CLAUDE, store=None, session=None, **kwargs):
    provider = FakeProvider(script)
    runner = AgentRunner(
        provider,
        ToolRegistry([EchoTool()]),
        tool_ctx,
        store=store,
        session=session,
        catalog=sample_catalog(),
        **kwargs,
    )
    runner.model = model
    return runner, provider


def sent_details(request: dict) -> list:
    return [
        block for message in request["messages"] for block in message.get("reasoning_details", [])
    ]


def start(store, tmp_path):
    session = store.create("s", cwd=tmp_path)
    store.append_message(session, USER)
    return session


# -- reassembly ---------------------------------------------------------------


def test_streamed_claude_fragments_rebuild_the_exact_block():
    fragments = [
        {"type": "reasoning.text", "text": "I sho", "format": CLAUDE_FORMAT, "index": 0},
        {"type": "reasoning.text", "text": "uld echo.", "signature": None, "index": 0},
        {"type": "reasoning.text", "signature": "sig-ONE==", "index": 0},
    ]
    assert merge_reasoning_details(fragments) == [SIGNED]


def test_text_after_a_signature_starts_a_new_block():
    first, second = signed("a", "s1"), signed("b", "s2")
    assert merge_reasoning_details([first, second]) == [first, second]


def test_interleaved_and_mixed_blocks_keep_order_and_identity():
    fragments = [
        {"type": "reasoning.summary", "summary": "Pla", "index": 0, "id": "rs_1"},
        {"type": "reasoning.summary", "summary": "Che", "index": 1, "id": "rs_1"},
        {"type": "reasoning.summary", "summary": "n", "index": 0},
        {"type": "reasoning.encrypted", "data": "AAA=", "index": 0, "id": "rs_1"},
        {"type": "reasoning.encrypted", "data": "BBB=", "index": 0, "id": "rs_2"},
    ]
    assert merge_reasoning_details(fragments) == [
        {"type": "reasoning.summary", "summary": "Plan", "index": 0, "id": "rs_1"},
        {"type": "reasoning.summary", "summary": "Che", "index": 1, "id": "rs_1"},
        {"type": "reasoning.encrypted", "data": "AAA=", "index": 0, "id": "rs_1"},
        {"type": "reasoning.encrypted", "data": "BBB=", "index": 0, "id": "rs_2"},
    ]


@pytest.mark.parametrize("position", [{}, {"index": 0}])
def test_opaque_blocks_are_never_joined(position):
    blocks = [
        {"type": "reasoning.encrypted", "data": "AAA=", **position},
        {"type": "reasoning.encrypted", "data": "BBB=", **position},
        {"type": "reasoning.text", "text": "", "signature": "s1", **position},
        {"type": "reasoning.text", "text": "", "signature": "s2", **position},
    ]
    assert merge_reasoning_details(blocks) == blocks


@respx.mock
async def test_client_parses_details_and_ignores_unknown_shapes():
    _sse_route(
        _sse(
            _chunk({"reasoning": "I sho", "reasoning_details": [{**SIGNED, "signature": None}]}),
            _chunk({"reasoning_details": [{**SIGNED, "text": ""}, "junk"]}),
            _chunk({"reasoning_details": "junk", "content": "ok"}, "stop"),
            "data: [DONE]",
        )
    )
    async with ChatClient(BASE) as client:
        events = [event async for event in client.stream_chat([USER], model=CLAUDE)]
    fragments = [f for e in events if isinstance(e, ReasoningDetails) for f in e.fragments]
    assert merge_reasoning_details(fragments) == [SIGNED]
    assert TokenDelta("ok") in events


# -- the tool loop --------------------------------------------------------------


async def test_signed_reasoning_returns_unmodified_after_a_tool_call(tool_ctx):
    script = [{"reasoning_details": [SIGNED], "tool_calls": CALL}, {"text": "done"}]
    runner, provider = make_runner(tool_ctx, script)

    result = await runner.run([USER])

    assert result.stop_reason == "done"
    assistant = provider.requests[1]["messages"][1]
    assert assistant["reasoning_details"] == [SIGNED]
    assert "reasoning_model" not in assistant


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_plain_reasoning_returns_under_the_field_it_came_in(tool_ctx, field):
    script = [
        {"reasoning": ["think ", "more"], "reasoning_field": field, "tool_calls": CALL},
        {"reasoning": "wrap up", "reasoning_field": field, "text": "done"},
        {"text": "again"},
    ]
    runner, provider = make_runner(tool_ctx, script, model=DEEPSEEK)

    await runner.run([USER])
    history = [*tool_ctx.extras["conversation"], USER]
    await runner.run(history)

    carried = [m[field] for m in provider.requests[2]["messages"] if field in m]
    assert carried == ["think more", "wrap up"]


@respx.mock
async def test_deepseek_wire_format_round_trips(tool_ctx):
    bodies = []
    call = {"index": 0, "id": "c1", "function": {"name": "echo", "arguments": '{"text": "x"}'}}
    replies = [
        _sse(
            _chunk({"reasoning_content": "First "}),
            _chunk({"reasoning_content": "echo."}),
            _chunk({"tool_calls": [call]}, "tool_calls"),
            "data: [DONE]",
        ),
        _sse(_chunk({"content": "done"}, "stop"), "data: [DONE]"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=replies.pop(0))

    respx.post(CHAT_URL).mock(side_effect=handler)
    async with ChatClient(BASE) as client:
        runner = AgentRunner(client, ToolRegistry([EchoTool()]), tool_ctx, catalog=sample_catalog())
        runner.model = DEEPSEEK
        await runner.run([USER])
    assistant = bodies[1]["messages"][1]
    assert assistant["reasoning_content"] == "First echo."
    assert set(assistant) == {"role", "content", "tool_calls", "reasoning_content"}


# -- models ---------------------------------------------------------------------


def test_reasoning_goes_to_its_vendor_only():
    history = [
        USER,
        {"role": "assistant", "reasoning_details": [SIGNED], "reasoning_model": CLAUDE},
    ]
    for model, expected in ((CLAUDE, 1), (SIBLING, 1), (DEEPSEEK, 0), ("claude-opus-5-6", 0)):
        messages, sent = outgoing_messages(history, model)
        assert len(sent) == expected
        assert ("reasoning_details" in messages[1]) == bool(expected)
        assert "reasoning_model" not in messages[1]


def test_models_without_a_vendor_prefix_share_reasoning():
    history = [{"role": "assistant", "reasoning_content": "hm", "reasoning_model": "deepseek-chat"}]
    messages, _ = outgoing_messages(history, "deepseek-reasoner")
    assert messages[0]["reasoning_content"] == "hm"


# -- sessions ---------------------------------------------------------------------


async def test_resume_and_undo_replay_what_was_persisted(tool_ctx, store, tmp_path):
    session = start(store, tmp_path)
    script = [
        {"reasoning_details": [SIGNED], "tool_calls": CALL},
        {"reasoning_details": [signed("wrap", "s2")], "text": "done"},
    ]
    runner, _ = make_runner(tool_ctx, script, store=store, session=session)
    await runner.run(store.load_for_model(session))
    store.append_message(session, {"role": "user", "content": "second"})
    store.append_message(
        session,
        {
            "role": "assistant",
            "content": "x",
            "reasoning_details": [signed("undone", "s3")],
            "reasoning_model": CLAUDE,
        },
    )
    store.undo(session)

    resumed = SessionStore().open(session.id)
    store.append_message(resumed, {"role": "user", "content": "third"})
    runner, provider = make_runner(tool_ctx, [{"text": "ok"}], store=store, session=resumed)
    await runner.run(store.load_for_model(resumed))

    assert sent_details(provider.requests[0]) == [SIGNED, signed("wrap", "s2")]


async def test_interrupted_thinking_is_not_replayed(tool_ctx, store, tmp_path):
    session = start(store, tmp_path)
    cut_off = {**SIGNED, "text": "half a tho", "signature": None, "index": 1}
    script = [
        {
            "reasoning": "half a tho",
            "reasoning_details": [SIGNED, cut_off],
            "text": "partial",
            "interrupt": asyncio.CancelledError(),
        }
    ]
    runner, _ = make_runner(tool_ctx, script, store=store, session=session)
    with pytest.raises(asyncio.CancelledError):
        await runner.run(store.load_for_model(session))

    partial = store.load_for_model(session)[-1]
    assert partial["content"] == "partial"
    assert partial["reasoning_details"] == [SIGNED]
    assert "reasoning" not in partial


async def test_thinking_cut_off_by_the_output_limit_is_not_replayed(tool_ctx):
    cut_off = {**SIGNED, "signature": None}
    script = [
        {
            "reasoning": "I should echo.",
            "reasoning_details": [cut_off],
            "text": "part",
            "finish_reason": "length",
        },
        {"text": " two"},
    ]
    runner, provider = make_runner(tool_ctx, script)
    await runner.run([USER])
    assert provider.requests[1]["messages"][1] == {"role": "assistant", "content": "part"}


# -- refusals ---------------------------------------------------------------------


async def test_refused_reasoning_is_dropped_for_good_and_new_reasoning_still_replays(
    tool_ctx, store, tmp_path
):
    session = start(store, tmp_path)
    fresh = signed("fresh", "s2")
    script = [
        {"reasoning_details": [SIGNED], "tool_calls": CALL},
        {"error": refusal()},
        {"reasoning_details": [fresh], "tool_calls": CALL, "usage": {"cost_usd": 0.1}},
        {"text": "done"},
    ]
    runner, provider = make_runner(tool_ctx, script, store=store, session=session)
    events, on_event = collect_events()

    result = await runner.run(store.load_for_model(session), on_event)

    assert result.stop_reason == "done"
    assert [sent_details(r) for r in provider.requests] == [[], [SIGNED], [], [fresh]]
    assert [e for e in events if isinstance(e, Retrying)]
    assert not [e for e in events if isinstance(e, Error)]
    assert all(e.completed for e in events if isinstance(e, LlmResponse))

    store.append_message(session, USER)
    runner, provider = make_runner(tool_ctx, [{"text": "ok"}], store=store, session=session)
    await runner.run(store.load_for_model(session))
    assert sent_details(provider.requests[0]) == [fresh]


async def test_a_refusal_unrelated_to_reasoning_still_fails(tool_ctx):
    script = [
        {"reasoning_details": [SIGNED], "tool_calls": CALL},
        {"error": ProviderError("bad tool schema", status=400)},
        {"error": ProviderError("reasoning_content is missing", status=400)},
    ]
    runner, _ = make_runner(tool_ctx, script)
    with pytest.raises(ProviderError, match="bad tool schema"):
        await runner.run([USER])
    assert not runner._rejected_reasoning


async def test_a_refusal_does_not_use_up_a_cost_limit(tool_ctx):
    model = "anthropic/claude-sonnet-4"
    paid = {"usage": {"cost_usd": 0.1, "input_tokens": 1, "output_tokens": 1}}
    provider = FakeProvider(
        [
            {"reasoning_details": [SIGNED], "tool_calls": CALL, **paid},
            {"error": refusal()},
            {"text": "done", **paid},
        ]
    )
    budget = BudgetedProvider(provider, sample_catalog(), 1)
    runner = AgentRunner(budget, ToolRegistry([EchoTool()]), tool_ctx, catalog=sample_catalog())
    runner.model = model
    result = await runner.run([USER])
    assert result.stop_reason == "done"
    assert budget.cost_usd == pytest.approx(0.2)


async def test_a_refusal_after_output_still_counts_as_unknown_spend():
    provider = FakeProvider([{"text": "paid for", "interrupt": refusal()}])
    budget = BudgetedProvider(provider, sample_catalog(), 1)
    with pytest.raises(CostLimitError):
        await budget.complete([USER], "anthropic/claude-sonnet-4")


async def test_the_empty_reply_nudge_leaves_the_system_prompt_alone(tool_ctx):
    script = [{"reasoning_details": [SIGNED]}, {"text": "done"}]
    runner, provider = make_runner(tool_ctx, script)
    await runner.run([USER])
    assert [m["role"] for m in provider.requests[1]["messages"]] == ["user", "assistant", "user"]


# -- compaction, estimates, exports ---------------------------------------------------


def fill(store, session, pairs: int = 5) -> None:
    for index in range(pairs):
        store.append_message(session, {"role": "user", "content": f"q{index}"})
        store.append_message(
            session,
            {
                "role": "assistant",
                "content": f"a{index}",
                "reasoning_details": [signed(f"thought {index}", f"OPAQUE{index}")],
                "reasoning_model": CLAUDE,
            },
        )


async def test_summarizer_never_sees_reasoning_and_the_tail_keeps_it(store, tmp_path):
    session = store.create("s", cwd=tmp_path)
    fill(store, session)
    provider = FakeProvider([{"text": "SUMMARY"}])

    assert await compact_session(provider, store, session, CLAUDE) == "SUMMARY"

    prompt = json.dumps(provider.requests[0]["messages"])
    assert "a0" in prompt
    assert "OPAQUE" not in prompt
    assert "thought" not in prompt
    replay = store.load_for_model(session)
    assert replay[0]["content"] == "SUMMARY"
    assert sent_details({"messages": replay}) == [
        signed("thought 3", "OPAQUE3"),
        signed("thought 4", "OPAQUE4"),
    ]


async def test_context_estimate_counts_only_reasoning_that_is_sent(tool_ctx):
    big = signed("x" * 3000, "y" * 3000)
    history = [USER, {"role": "assistant", "reasoning_details": [big], "reasoning_model": CLAUDE}]
    runner, _ = make_runner(tool_ctx, [])
    assert estimate_request(runner._outgoing(history)) > 2000
    runner.model = DEEPSEEK
    assert estimate_request(runner._outgoing(history)) < 200


@respx.mock
async def test_exports_show_thinking_but_never_signatures(store, tmp_path):
    session = store.create("s", cwd=tmp_path)
    fill(store, session)
    page = export_html(session, store, tmp_path / "out.html").read_text()
    assert "thought 0" in page
    assert "OPAQUE" not in page
    assert "OPAQUE" not in export_markdown(session, store)

    await compact_session(FakeProvider([{"text": "SUMMARY"}]), store, session, CLAUDE)
    route = respx.post("https://api.github.com/gists").mock(
        return_value=httpx.Response(201, json={"html_url": "https://gist.test/1"})
    )
    await share_gist(session, store, gh_token="tok")
    shared = json.loads(route.calls.last.request.content)["files"]["s.jsonl"]["content"]
    assert "OPAQUE" not in shared
    assert "thought" not in shared

    source = tmp_path / "shared.jsonl"
    source.write_text(shared)
    session.path.unlink()
    imported = store.import_session(source)
    assert store.load_for_model(imported)[0]["content"] == "SUMMARY"


def test_unicode_line_separators_do_not_hide_reasoning_from_share(store, tmp_path):
    session = store.create("s", cwd=tmp_path)
    store.append_message(
        session,
        {
            "role": "assistant",
            "content": "one\u2028two\x85three",
            "reasoning_details": [signed("thought", "OPAQUE")],
        },
    )
    shared = _shareable_jsonl(session.path)
    assert "OPAQUE" not in shared
    assert "three" in shared
