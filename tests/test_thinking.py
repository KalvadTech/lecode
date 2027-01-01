"""Thinking levels and defaults taken from the live model catalog."""

from __future__ import annotations

from typing import Any

import pytest
from tests.fakes import FakeProvider
from tests.tui_helpers import make_app

from lecode.agent.runner import AgentRunner
from lecode.agent.tools.base import ToolRegistry
from lecode.config.models import Config
from lecode.providers.catalog import Catalog
from lecode.providers.openrouter import map_remote_model
from lecode.providers.thinking import describe_thinking, reasoning_effort, thinking_levels


def _catalog(**models: dict[str, Any]) -> Catalog:
    entries = [map_remote_model({"id": name, **item}) for name, item in models.items()]
    return Catalog([entry for entry in entries if entry is not None])


#: The shapes OpenRouter's /models returns (2027-01-01).
CATALOG = _catalog(
    flash5={
        "supported_parameters": ["tools", "reasoning"],
        "reasoning": {
            "mandatory": True,
            "default_enabled": True,
            "supported_efforts": ["max", "high", "low"],
            "default_effort": "high",
        },
    },
    optional={
        "reasoning": {
            "mandatory": False,
            "supported_efforts": ["xhigh", "high", "none"],
            "default_effort": "high",
        }
    },
    off={
        "reasoning": {
            "mandatory": False,
            "default_enabled": False,
            "supported_efforts": ["medium", "low"],
            "default_effort": "medium",
        }
    },
    unlisted={"reasoning": {"mandatory": True}},
    plain={"supported_parameters": ["tools"]},
    unknown={},
    odd={"reasoning": {"supported_efforts": "high", "default_effort": 3, "mandatory": None}},
)


@pytest.mark.parametrize(
    ("model", "levels"),
    [
        ("flash5", ["auto", "low", "high", "max"]),
        ("optional", ["auto", "none", "high", "xhigh"]),
        ("off", ["auto", "none", "low", "medium"]),
        ("unlisted", ["auto", "low", "medium", "high"]),
        ("plain", ["auto"]),
        ("unknown", ["auto", "none", "low", "medium", "high"]),
        ("odd", ["auto", "none", "low", "medium", "high"]),
        ("missing", ["auto", "none", "low", "medium", "high"]),
    ],
)
def test_levels_come_from_the_model(model, levels):
    assert list(thinking_levels(model, CATALOG)) == levels


@pytest.mark.parametrize(
    ("level", "model", "effort"),
    [
        ("auto", "flash5", "high"),
        ("none", "flash5", None),
        ("medium", "flash5", "medium"),
        ("auto", "optional", "high"),
        ("none", "optional", "none"),
        ("auto", "off", None),
        ("medium", "off", "medium"),
        ("auto", "unlisted", None),
        ("high", "plain", None),
        ("auto", "unknown", None),
        ("none", "unknown", None),
        ("high", "missing", "high"),
        ("auto", "odd", None),
    ],
)
def test_effort_sent_for_a_level(level, model, effort):
    assert reasoning_effort(level, model, CATALOG) == effort


def test_no_catalog_leaves_auto_to_the_provider():
    assert reasoning_effort("auto", "flash5", None) is None
    assert describe_thinking("auto", "flash5", None) == "auto"
    assert describe_thinking("auto", "flash5", CATALOG) == "auto (high)"


async def test_tui_uses_the_model_default_and_drops_unsupported_levels(tmp_path, monkeypatch):
    app, provider, out = make_app(tmp_path, monkeypatch, [{"text": "a"}])
    app.set_catalog(CATALOG, origin="live", count=7)
    assert isinstance(provider, FakeProvider)
    await app.handle_command("/model off")
    await app.handle_command("/thinking medium")
    await app.handle_command("/model flash5")
    assert app.config.llm.thinking == "auto"
    assert "thinking: auto (high) (medium is not available for this model)" in out.getvalue()
    await app.handle_command("/thinking medium")
    assert "unknown thinking level: medium (one of: auto, low, high, max)" in out.getvalue()
    await app._submit("hi")
    await app._turn_task
    assert provider.requests[-1]["kwargs"]["reasoning_effort"] == "high"


async def test_child_runner_uses_the_context_catalog(tool_ctx):
    config = Config()
    config.llm.model = "flash5"
    tool_ctx.catalog = CATALOG
    provider = FakeProvider([{"text": "ok"}])
    runner = AgentRunner(provider, ToolRegistry(), tool_ctx, config=config)
    await runner.run([{"role": "user", "content": "hi"}])
    assert provider.requests[0]["kwargs"]["reasoning_effort"] == "high"
