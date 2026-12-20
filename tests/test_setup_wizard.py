"""Tests for the --setup onboarding wizard and the first-run offer."""

from __future__ import annotations

import json
import re
import stat
import tomllib

import pytest
from typer.testing import CliRunner

from lecode import setup_wizard
from lecode.cli import app as cli_app
from lecode.setup_wizard import (
    build_config,
    detect_import_sources,
    gather_answers,
    import_from_opencode,
    import_from_pi,
    run_wizard,
)

runner = CliRunner()


class FakeSession:
    """A PromptSession stand-in yielding scripted answers."""

    def __init__(self, answers):
        self._answers = iter(answers)
        self.messages: list[str] = []

    async def prompt_async(self, message=""):
        self.messages.append(message)
        try:
            return next(self._answers)
        except StopIteration:
            raise EOFError from None


@pytest.fixture(autouse=True)
def fake_model_list(monkeypatch):
    """A deterministic provider model list for the wizard's model step.

    The real implementation fetches the provider's ``/models``; tests pin
    three entries (sorted: deepseek…, openai…, z-ai…) instead of going live.
    """
    from tests.fakes import sample_catalog

    keep = ("deepseek/deepseek-v4-flash-0731", "openai/gpt-5-mini", "z-ai/glm-5.2")
    entries = {e.id: e for e in sample_catalog().all() if e.id in keep}

    async def fake(provider: str, base_url: str, api_key: str):
        return entries

    monkeypatch.setattr(setup_wizard, "_live_model_details", fake)


@pytest.fixture
def cfg_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "cfg"))
    return tmp_path / "cfg"


@pytest.fixture
def clean_home(tmp_path):
    """An empty home dir so the wizard's import step finds nothing."""
    return tmp_path / "home"


# -- the question flow -----------------------------------------------------------


async def test_wizard_happy_path_writes_config(cfg_dir, clean_home):
    session = FakeSession(["1", "sk-or-test-key", "1", ""])  # provider, key, model, notif
    path = await run_wizard(session, home=clean_home)
    assert path == cfg_dir / "config.toml"
    raw = tomllib.loads(path.read_text())
    assert raw["llm"]["provider"] == "openrouter"
    assert raw["llm"]["model"] == "deepseek/deepseek-v4-flash-0731"  # sorted first
    assert raw["llm"]["api_key"] == "sk-or-test-key"
    assert "ui" not in raw
    assert raw["notifications"]["enabled"] is True  # empty answer → default yes


async def test_wizard_config_file_is_owner_only(cfg_dir, clean_home):
    await run_wizard(FakeSession(["1", "sk-or-key", "1", "y"]), home=clean_home)
    mode = stat.S_IMODE((cfg_dir / "config.toml").stat().st_mode)
    assert mode == 0o600


async def test_wizard_custom_provider_writes_named_entry(cfg_dir, clean_home):
    session = FakeSession(["custom", "local", "https://llm.local/v1", "local-key", "2", "n"])
    await run_wizard(session, home=clean_home)
    raw = tomllib.loads((cfg_dir / "config.toml").read_text())
    assert raw["llm"]["provider"] == "local"
    assert raw["llm"]["model"] == "openai/gpt-5-mini"  # pick 2
    assert "api_key" not in raw["llm"]
    assert raw["custom_providers"]["local"] == {
        "base_url": "https://llm.local/v1",
        "api_key": "local-key",
    }


async def test_wizard_custom_provider_base_url_validated(cfg_dir, clean_home):
    session = FakeSession(["2", "local", "ftp://nope", "https://ok.example/v1", "", "1", ""])
    await run_wizard(session, home=clean_home)
    raw = tomllib.loads((cfg_dir / "config.toml").read_text())
    assert raw["custom_providers"]["local"]["base_url"] == "https://ok.example/v1"
    assert "api_key" not in raw["custom_providers"]["local"]


async def test_wizard_custom_provider_name_validated(cfg_dir, clean_home):
    session = FakeSession(
        ["custom", "openrouter", "gemini", "https://gemini.example/v1", "k", "1", ""]
    )
    await run_wizard(session, home=clean_home)
    raw = tomllib.loads((cfg_dir / "config.toml").read_text())
    assert raw["llm"]["provider"] == "gemini"
    assert "openrouter" not in raw["custom_providers"]


async def test_wizard_key_required_loops_until_nonempty(cfg_dir, clean_home):
    session = FakeSession(["openrouter", "", "", "sk-live", "1", ""])
    await run_wizard(session, home=clean_home)
    raw = tomllib.loads((cfg_dir / "config.toml").read_text())
    assert raw["llm"]["api_key"] == "sk-live"


async def test_wizard_notifications_off(cfg_dir, clean_home):
    await run_wizard(FakeSession(["1", "sk-or-key", "1", "n"]), home=clean_home)
    raw = tomllib.loads((cfg_dir / "config.toml").read_text())
    assert raw["notifications"]["enabled"] is False


def test_build_config_minimal_shape():
    raw = build_config(
        {
            "provider": "openai",
            "base_url": "",
            "api_key": "k",
            "model": "openai/gpt-5-mini",
            "notifications": True,
        }
    )
    assert raw == {
        "schema_version": 1,
        "llm": {"provider": "openai", "model": "openai/gpt-5-mini", "api_key": "k"},
        "notifications": {"enabled": True},
    }


def test_build_config_named_custom_provider():
    raw = build_config(
        {
            "provider": "custom",
            "provider_name": "gemini",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key": "gk",
            "model": "gemini-2.5-flash",
            "notifications": False,
        }
    )
    assert raw["llm"]["provider"] == "gemini"
    assert raw["llm"]["model"] == "gemini-2.5-flash"
    assert "api_key" not in raw["llm"]
    assert "base_url" not in raw["llm"]
    assert raw["custom_providers"]["gemini"] == {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": "gk",
    }


async def test_model_menu_shows_context_and_price(cfg_dir, clean_home, capsys):
    session = FakeSession(["1", "sk-or-key", "2", "", "n"])
    answers = await gather_answers(session, home=clean_home)
    menu = capsys.readouterr().out
    # a numbered table with context and per-million price columns
    assert re.search(r"#\s+Model\s+Context\s+In \$/M\s+Out \$/M", menu)
    assert re.search(r"1\s+deepseek/deepseek-v4-flash-0731\s+1\.3M\s+\$0\.065\s+\$0\.18", menu)
    assert re.search(r"3\s+z-ai/glm-5\.2\s+1\.0M\s+\$0\.966\s+\$3\.036", menu)
    assert answers["model"] == "openai/gpt-5-mini"  # pick 2, bare id returned


async def test_model_menu_accepts_a_unique_substring(cfg_dir, clean_home):
    session = FakeSession(["1", "sk-or-key", "glm-5.2", "", "n"])
    answers = await gather_answers(session, home=clean_home)
    assert answers["model"] == "z-ai/glm-5.2"


async def test_model_menu_filters_to_recent_models(cfg_dir, clean_home, monkeypatch, capsys):
    """Only models from the last 3 months are listed, with a pointer to the rest."""
    import time

    from lecode.providers.catalog import Modalities, ModelInfo, Pricing

    now = int(time.time())

    def entry(model_id, created):
        return ModelInfo(
            id=model_id,
            name=model_id,
            context_window=128_000,
            pricing=Pricing(prompt=0.0, completion=0.0),
            modalities=Modalities(input=["text"], output=["text"]),
            created=created,
        )

    entries = {
        "a-new/model": entry("a-new/model", now - 10 * 24 * 3600),
        "old/model": entry("old/model", now - 200 * 24 * 3600),
        "nodate/model": entry("nodate/model", None),
    }

    async def fake(provider: str, base_url: str, api_key: str):
        return entries

    monkeypatch.setattr(setup_wizard, "_live_model_details", fake)
    session = FakeSession(["1", "sk-or-key", "1", "n"])
    answers = await gather_answers(session, home=clean_home)
    menu = capsys.readouterr().out
    assert "a-new/model" in menu
    assert "nodate/model" in menu  # unknown release date: kept
    assert "old/model" not in menu
    assert "https://openrouter.ai/models" in menu
    assert answers["model"] == "a-new/model"  # sorted first among the recent


async def test_model_menu_keeps_full_list_when_nothing_is_recent(
    cfg_dir, clean_home, monkeypatch, capsys
):
    """A catalog of only old models must not dead-end the menu."""
    import time

    from lecode.providers.catalog import Modalities, ModelInfo, Pricing

    old = int(time.time()) - 200 * 24 * 3600
    entries = {
        "old/model": ModelInfo(
            id="old/model",
            name="old/model",
            context_window=128_000,
            pricing=Pricing(prompt=0.0, completion=0.0),
            modalities=Modalities(input=["text"], output=["text"]),
            created=old,
        )
    }

    async def fake(provider: str, base_url: str, api_key: str):
        return entries

    monkeypatch.setattr(setup_wizard, "_live_model_details", fake)
    session = FakeSession(["1", "sk-or-key", "1", "n"])
    answers = await gather_answers(session, home=clean_home)
    menu = capsys.readouterr().out
    assert "old/model" in menu
    assert "openrouter.ai/models" not in menu
    assert answers["model"] == "old/model"


async def test_model_step_falls_back_to_free_text(cfg_dir, clean_home, monkeypatch):
    """When the provider list can't be fetched, the model id is typed."""

    async def no_list(provider: str, base_url: str, api_key: str):
        return {}

    monkeypatch.setattr(setup_wizard, "_live_model_details", no_list)
    session = FakeSession(["1", "sk-or-key", "", "my/corp-model", "", "n"])
    answers = await gather_answers(session, home=clean_home)
    assert answers["model"] == "my/corp-model"


# -- --setup CLI flag --------------------------------------------------------------


class _FakeTty:
    def isatty(self):
        return True


def test_setup_non_tty_exits_2(cfg_dir):
    result = runner.invoke(cli_app, ["--setup"])  # CliRunner stdin is not a tty
    assert result.exit_code == 2
    assert "interactive terminal" in result.output


def test_setup_runs_wizard_and_exits(cfg_dir, monkeypatch):
    from lecode.cli import run_setup
    from lecode.config.loader import config_dir

    monkeypatch.setattr("sys.stdin", _FakeTty())
    called = []

    async def fake_wizard():
        called.append(True)
        return config_dir() / "config.toml"

    monkeypatch.setattr("lecode.setup_wizard.run_wizard", fake_wizard)
    assert run_setup() == 0
    assert called == [True]


def test_setup_cancelled_exits_1(cfg_dir, monkeypatch):
    from lecode.cli import run_setup

    monkeypatch.setattr("sys.stdin", _FakeTty())

    async def cancelled():
        raise KeyboardInterrupt

    monkeypatch.setattr("lecode.setup_wizard.run_wizard", cancelled)
    assert run_setup() == 1


# -- the first-run offer --------------------------------------------------------------


async def test_offer_no_runs_nothing(monkeypatch):
    monkeypatch.setattr(setup_wizard, "PromptSession", lambda: FakeSession(["n"]))
    ran = []

    async def fake_wizard(session=None):
        ran.append(True)

    monkeypatch.setattr(setup_wizard, "run_wizard", fake_wizard)
    assert await setup_wizard.offer_first_run_setup() is False
    assert ran == []


async def test_offer_yes_runs_wizard(monkeypatch):
    monkeypatch.setattr(setup_wizard, "PromptSession", lambda: FakeSession(["y"]))
    ran = []

    async def fake_wizard(session=None):
        ran.append(True)

    monkeypatch.setattr(setup_wizard, "run_wizard", fake_wizard)
    assert await setup_wizard.offer_first_run_setup() is True
    assert ran == [True]


async def test_offer_eof_means_no(monkeypatch):
    monkeypatch.setattr(setup_wizard, "PromptSession", lambda: FakeSession([]))
    assert await setup_wizard.offer_first_run_setup() is False


def _patch_past_offer(monkeypatch, offered):
    """Fake the setup offer and stop run_interactive right before the TUI."""

    async def fake_offer():
        offered.append(True)
        return False

    class FakeTui:
        def __init__(self, *args, **kwargs):
            pass

    async def fake_run_tui(tui, client, background=None):
        return 0

    monkeypatch.setattr("lecode.setup_wizard.offer_first_run_setup", fake_offer)
    monkeypatch.setattr("lecode.tui.app.TuiApp", FakeTui)
    monkeypatch.setattr("lecode.cli._run_tui", fake_run_tui)
    monkeypatch.setattr("lecode.cli.build_provider", lambda config, api_key=None: object())


def test_interactive_first_run_offers_setup(tmp_path, monkeypatch):
    """No config + tty → the offer runs before the TUI starts."""
    from lecode.cli import run_interactive

    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", _FakeTty())
    offered: list[bool] = []
    _patch_past_offer(monkeypatch, offered)
    assert run_interactive() == 0
    assert offered == [True]


def test_interactive_existing_config_skips_offer(tmp_path, monkeypatch):
    from lecode.cli import run_interactive

    monkeypatch.setenv("LECODE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", _FakeTty())
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "config.toml").write_text("schema_version = 1\n")
    offered: list[bool] = []
    _patch_past_offer(monkeypatch, offered)
    assert run_interactive() == 0
    assert offered == []


# -- import from pi / opencode -----------------------------------------------------


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_detect_import_sources_empty(tmp_path):
    assert detect_import_sources(tmp_path) == []


def test_detect_import_sources_finds_both(tmp_path):
    _write(tmp_path / ".pi" / "agent" / "settings.json", {})
    _write(tmp_path / ".config" / "opencode" / "opencode.json", {})
    assert detect_import_sources(tmp_path) == ["pi", "opencode"]


def test_import_from_pi_openrouter(tmp_path):
    _write(
        tmp_path / ".pi" / "agent" / "settings.json",
        {"defaultProvider": "openrouter", "defaultModel": "deepseek/deepseek-v4-pro"},
    )
    _write(
        tmp_path / ".pi" / "agent" / "auth.json",
        {"openrouter": {"type": "api_key", "key": "sk-or-pi"}},
    )
    assert import_from_pi(tmp_path) == {
        "provider": "openrouter",
        "api_key": "sk-or-pi",
        "model": "deepseek/deepseek-v4-pro",
    }


def test_import_from_pi_custom_provider(tmp_path):
    _write(
        tmp_path / ".pi" / "agent" / "settings.json",
        {"defaultProvider": "local", "defaultModel": "qwen3"},
    )
    _write(tmp_path / ".pi" / "agent" / "auth.json", {"local": {"key": "local-key"}})
    _write(
        tmp_path / ".pi" / "agent" / "models.json",
        {"providers": {"local": {"baseUrl": "http://localhost:1234/v1"}}},
    )
    assert import_from_pi(tmp_path) == {
        "provider": "custom",
        "provider_name": "local",
        "base_url": "http://localhost:1234/v1",
        "api_key": "local-key",
        "model": "qwen3",
    }


def test_import_from_pi_unsupported_provider(tmp_path):
    _write(
        tmp_path / ".pi" / "agent" / "settings.json",
        {"defaultProvider": "anthropic", "defaultModel": "claude-opus-4-8"},
    )
    assert import_from_pi(tmp_path) == {}


def test_import_from_pi_missing_files(tmp_path):
    assert import_from_pi(tmp_path) == {}


def test_import_from_opencode_openrouter(tmp_path):
    _write(
        tmp_path / ".config" / "opencode" / "opencode.json",
        {"model": "openrouter/moonshotai/kimi-k2.6"},
    )
    _write(
        tmp_path / ".local" / "share" / "opencode" / "auth.json",
        {"openrouter": {"type": "api", "key": "sk-or-oc"}},
    )
    assert import_from_opencode(tmp_path) == {
        "provider": "openrouter",
        "model": "moonshotai/kimi-k2.6",
        "api_key": "sk-or-oc",
    }


def test_import_from_opencode_custom_base_url(tmp_path):
    (tmp_path / ".config" / "opencode").mkdir(parents=True)
    (tmp_path / ".config" / "opencode" / "opencode.jsonc").write_text(
        '{\n  // comment\n  "model": "corp/qwen3",\n'
        '  "provider": {"corp": {"options": {"baseURL": "https://corp.example/v1"}}}\n}'
    )
    assert import_from_opencode(tmp_path) == {
        "provider": "custom",
        "provider_name": "corp",
        "base_url": "https://corp.example/v1",
        "model": "qwen3",
    }


def test_import_from_opencode_no_model(tmp_path):
    _write(tmp_path / ".config" / "opencode" / "opencode.json", {"$schema": "x"})
    assert import_from_opencode(tmp_path) == {}


def test_import_from_opencode_mcp_servers(tmp_path):
    _write(
        tmp_path / ".config" / "opencode" / "opencode.json",
        {
            "model": "openrouter/moonshotai/kimi-k2.6",
            "mcp": {
                "filesystem": {
                    "type": "local",
                    "command": ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                    "environment": {"FOO": "bar"},
                    "timeout": 5000,
                },
                "internal": {
                    "type": "remote",
                    "url": "https://mcp.internal.example/mcp",
                    "headers": {"Authorization": "Bearer tok"},
                },
                "legacy": {
                    "type": "remote",
                    "url": "https://mcp.remote.example/sse",
                    "enabled": False,
                },
                "broken": {"type": "local"},  # no command → skipped
            },
        },
    )
    answers = import_from_opencode(tmp_path)
    assert answers["provider"] == "openrouter"
    assert answers["mcp_servers"] == {
        "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
            "env": {"FOO": "bar"},
            "timeout_s": 5.0,
        },
        "internal": {
            "transport": "http",
            "url": "https://mcp.internal.example/mcp",
            "headers": {"Authorization": "Bearer tok"},
        },
        "legacy": {
            "transport": "sse",
            "url": "https://mcp.remote.example/sse",
            "enabled": False,
        },
    }


def test_import_from_opencode_mcp_only(tmp_path):
    """MCP servers import even when the provider/model doesn't map."""
    _write(
        tmp_path / ".config" / "opencode" / "opencode.json",
        {"mcp": {"docs": {"type": "remote", "url": "https://mcp.example.com/mcp"}}},
    )
    assert import_from_opencode(tmp_path) == {
        "mcp_servers": {"docs": {"transport": "http", "url": "https://mcp.example.com/mcp"}}
    }


async def test_wizard_opencode_import_writes_mcp_servers(cfg_dir, tmp_path, capsys):
    home = tmp_path / "home"
    _write(
        home / ".config" / "opencode" / "opencode.json",
        {
            "model": "openrouter/moonshotai/kimi-k2.6",
            "mcp": {
                "filesystem": {
                    "type": "local",
                    "command": ["npx", "-y", "server-filesystem"],
                }
            },
        },
    )
    _write(
        home / ".local" / "share" / "opencode" / "auth.json",
        {"openrouter": {"key": "sk-or-oc"}},
    )
    # import pick, provider (default), key (default), model (default), notif
    session = FakeSession(["1", "", "", "", ""])
    path = await run_wizard(session, home=home)
    out = capsys.readouterr().out
    assert "imported from opencode" in out
    assert "1 mcp server" in out
    raw = tomllib.loads(path.read_text())
    assert raw["llm"]["provider"] == "openrouter"
    assert raw["mcp"]["servers"]["filesystem"] == {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "server-filesystem"],
    }


async def test_wizard_opencode_mcp_only_import_still_asks_provider(cfg_dir, tmp_path, capsys):
    home = tmp_path / "home"
    _write(
        home / ".config" / "opencode" / "opencode.json",
        {"mcp": {"docs": {"type": "remote", "url": "https://mcp.example.com/mcp"}}},
    )
    # import pick, provider, key, model, notif
    session = FakeSession(["1", "1", "sk-manual", "1", ""])
    answers = await gather_answers(session, home=home)
    assert "1 mcp server" in capsys.readouterr().out
    assert answers["provider"] == "openrouter"
    assert answers["mcp_servers"] == {
        "docs": {"transport": "http", "url": "https://mcp.example.com/mcp"}
    }


async def test_wizard_import_step_prefills_answers(cfg_dir, tmp_path, capsys):
    home = tmp_path / "home"
    _write(
        home / ".pi" / "agent" / "settings.json",
        {"defaultProvider": "openrouter", "defaultModel": "z-ai/glm-4.7"},
    )
    _write(home / ".pi" / "agent" / "auth.json", {"openrouter": {"key": "sk-or-imported"}})
    # import pick, provider (default), key (default), model (default), notif
    session = FakeSession(["1", "", "", "", ""])
    answers = await gather_answers(session, home=home)
    out = capsys.readouterr().out
    assert "imported from pi" in out
    assert "api key found" in out  # key redacted from the summary
    assert "sk-or-imported" not in out
    assert answers["provider"] == "openrouter"
    assert answers["api_key"] == "sk-or-imported"
    assert answers["model"] == "z-ai/glm-4.7"


async def test_wizard_import_skip_asks_normally(cfg_dir, tmp_path, capsys):
    home = tmp_path / "home"
    _write(home / ".pi" / "agent" / "settings.json", {"defaultProvider": "openrouter"})
    session = FakeSession(["skip", "1", "sk-manual", "1", "", "n"])
    answers = await gather_answers(session, home=home)
    assert "imported" not in capsys.readouterr().out
    assert answers["api_key"] == "sk-manual"


async def test_wizard_import_unimportable_source_falls_back(cfg_dir, tmp_path, capsys):
    home = tmp_path / "home"
    _write(
        home / ".pi" / "agent" / "settings.json",
        {"defaultProvider": "anthropic", "defaultModel": "claude-opus-4-8"},
    )
    session = FakeSession(["pi", "1", "sk-manual", "1", "", "n"])
    answers = await gather_answers(session, home=home)
    assert "nothing importable" in capsys.readouterr().out
    assert answers["provider"] == "openrouter"
