"""Prompt caching for Claude: when it is requested, and how cached tokens are priced."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from tests.fakes import FakeProvider, sample_catalog
from tests.test_agent_runner import EchoTool

from lecode.agent.runner import AgentRunner
from lecode.agent.tools.base import ToolRegistry
from lecode.config.models import LlmConfig
from lecode.providers.budget import BudgetedProvider
from lecode.providers.catalog import Catalog, Pricing, cached_input_tokens
from lecode.providers.openrouter import map_remote_model, openrouter_client, prompt_cache_body
from lecode.providers.types import collect
from lecode.session import SessionStore
from lecode.session.compaction import priced_usage
from lecode.session.stats import session_stats
from lecode.slash.commands.status import render_status

CLAUDE = "anthropic/claude-opus-5.5"
MARKER = {"cache_control": {"type": "ephemeral"}}
OPENROUTER_USAGE = {
    "prompt_tokens": 10_000,
    "completion_tokens": 100,
    "prompt_tokens_details": {"cached_tokens": 8_000, "cache_write_tokens": 1_500},
}
#: 500 fresh at $4, 8000 read at $0.2, 1500 written at $5, 100 out at $20, per million.
OPENROUTER_USAGE_COST = 0.0131


def priced_catalog(model: str = CLAUDE, **cache_prices: str) -> Catalog:
    prices = cache_prices or {
        "input_cache_read": "0.0000002",
        "input_cache_write": "0.000005",
    }
    entry = map_remote_model(
        {"id": model, "pricing": {"prompt": "0.000004", "completion": "0.00002", **prices}}
    )
    assert entry is not None
    return Catalog([entry])


@pytest.mark.parametrize(
    ("model", "llm", "catalog", "expected"),
    [
        (CLAUDE, LlmConfig(), None, MARKER),
        (CLAUDE, LlmConfig(base_url="https://openrouter.ai/api/v1/"), None, MARKER),
        ("openai/gpt-5", LlmConfig(), sample_catalog(), None),
        ("openai/gpt-6", LlmConfig(), priced_catalog("openai/gpt-6"), None),
        (CLAUDE, LlmConfig(base_url="http://localhost:11434/v1"), None, None),
        (CLAUDE, LlmConfig(base_url="http://proxy/v1"), Catalog.default(), None),
        (
            CLAUDE,
            LlmConfig(base_url="http://proxy/v1"),
            priced_catalog(input_cache_read="0.0000002"),
            None,
        ),
        (CLAUDE, LlmConfig(base_url="http://proxy/v1"), priced_catalog(), MARKER),
        (CLAUDE, LlmConfig(provider="corporate"), Catalog.default(), None),
        (CLAUDE, LlmConfig(provider="corporate"), priced_catalog(), MARKER),
    ],
)
def test_marker_goes_only_to_claude_on_endpoints_that_take_it(model, llm, catalog, expected):
    assert prompt_cache_body(model, llm, catalog) == expected


async def test_every_round_asks_for_caching_and_extends_the_same_prefix(tool_ctx):
    tool_ctx.config.llm.model = CLAUDE
    call = {"id": "c", "name": "echo", "arguments": '{"text": "hi"}'}
    provider = FakeProvider(
        [
            {"tool_calls": [call], "usage": OPENROUTER_USAGE},
            {"tool_calls": [{**call, "id": "d"}], "usage": OPENROUTER_USAGE},
            {"text": "done", "usage": OPENROUTER_USAGE},
        ]
    )
    runner = AgentRunner(
        provider,
        ToolRegistry([EchoTool()]),
        tool_ctx,
        catalog=priced_catalog(),
        refresh_prompt=lambda: "system",
    )
    result = await runner.run([{"role": "user", "content": "go"}])

    assert [r["kwargs"]["extra_body"] for r in provider.requests] == [MARKER] * 3
    for earlier, later in zip(provider.requests, provider.requests[1:], strict=False):
        assert later["messages"][: len(earlier["messages"])] == earlier["messages"]
        assert later["tools"] == earlier["tools"]
    assert result.usage_totals.cached_tokens == 24_000
    assert result.usage_totals.cost_usd == pytest.approx(3 * OPENROUTER_USAGE_COST)
    assert not result.usage_totals.usage_incomplete


async def test_subagent_runner_uses_the_context_catalog(tool_ctx):
    tool_ctx.config.llm.model = CLAUDE
    tool_ctx.config.llm.base_url = "http://proxy/v1"
    tool_ctx.catalog = priced_catalog()
    provider = FakeProvider([{"text": "done"}])
    await AgentRunner(provider, ToolRegistry([]), tool_ctx).run([{"role": "user", "content": "go"}])
    assert provider.requests[0]["kwargs"]["extra_body"] == MARKER


@respx.mock
async def test_marker_is_a_top_level_field_on_the_wire():
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=b"data: [DONE]\n\n")
    )
    async with openrouter_client(api_key="k") as client:
        await collect(
            client.stream_chat([{"role": "user", "content": "hi"}], CLAUDE, extra_body=MARKER)
        )
    body = json.loads(route.calls.last.request.content)
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["usage"] == {"include": True}
    assert body["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (OPENROUTER_USAGE, (8_000, 1_500)),
        ({"input_tokens": 10, "cached_tokens": 4}, (4, 0)),
        ({"prompt_tokens_details": None}, (0, 0)),
        ({"prompt_tokens_details": {"cached_tokens": "8", "cache_write_tokens": -1}}, (0, 0)),
        (None, (0, 0)),
    ],
)
def test_cached_input_tokens_tolerates_missing_and_malformed_details(usage, expected):
    assert cached_input_tokens(usage) == expected


def test_unlisted_cache_prices_charge_the_prompt_price():
    assert Pricing(prompt=4, completion=20).cost(10_000, 100, OPENROUTER_USAGE) == pytest.approx(
        0.042
    )


def test_cached_tokens_reported_apart_from_the_input_are_added_to_it():
    pricing = Pricing(prompt=4, completion=20, cache_read=0.2, cache_write=5)
    cost = pricing.cost(50, 0, {"cached_tokens": 10_000})
    assert cost == pytest.approx((50 * 4 + 10_000 * 0.2) / 1e6)


def test_marker_skips_gateways_that_price_models_in_their_own_format():
    entry = map_remote_model(
        {
            "id": CLAUDE,
            "pricing": {"input": "0.000004", "output": "0.00002", "input_cache_write": "0.000005"},
        }
    )
    assert entry is not None
    gateway = LlmConfig(base_url="https://ai-gateway.vercel.sh/v1")
    assert prompt_cache_body(CLAUDE, gateway, Catalog([entry])) is None


async def test_cost_limit_counts_cached_tokens_at_their_own_price():
    provider = FakeProvider([{"text": "ok", "usage": OPENROUTER_USAGE}])
    budget = BudgetedProvider(provider, priced_catalog(), max_cost=0.02)
    await budget.complete([{"role": "user", "content": "hi"}], CLAUDE)
    assert budget.cost_usd == pytest.approx(OPENROUTER_USAGE_COST)
    assert budget.cached_tokens == 8_000
    assert budget.error is None


def test_compaction_usage_counts_cached_tokens_at_their_own_price():
    usage = priced_usage(OPENROUTER_USAGE, CLAUDE, priced_catalog())
    assert usage is not None
    assert usage["cost_usd"] == pytest.approx(OPENROUTER_USAGE_COST)


def test_session_stats_price_and_count_cached_tokens(tmp_path):
    store = SessionStore(config_dir=tmp_path / "cfg")
    session = store.create("cached", tmp_path, model=CLAUDE)
    store.append_message(
        session, {"role": "assistant", "content": "ok"}, usage=dict(OPENROUTER_USAGE)
    )
    store.append_event(session, "compact", {"model": CLAUDE, "usage": OPENROUTER_USAGE})
    stats = session_stats(store, session, priced_catalog())
    assert stats.cost_usd == pytest.approx(2 * OPENROUTER_USAGE_COST)
    assert stats.conversation_input_tokens == 10_000
    assert stats.conversation_cached_tokens == 8_000


def test_status_shows_cached_share_and_unknown_cost():
    def render(usage, cached):
        return render_status(
            [], 0, 0, measured=True, attachments=0, pending=0, usage=usage, cached=cached
        )

    text = render((10_000, 100, 0.0131, False), (8_000, 10_000))
    assert "cache: 80% of this conversation's input was read from cache" in text
    text = render((10_000, 100, 0.0, True), (0, 10_000))
    assert "cost: unknown" in text
    assert "cache:" not in text
