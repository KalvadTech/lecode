"""The opt-in LECODE_LOG_FILE diagnostic log."""

from __future__ import annotations

import json
import logging
import stat

import httpx
import pytest
import respx
from typer.testing import CliRunner

from lecode import cli
from lecode.logfile import LOG_FILE_ENV_VAR, close_log_file, init_log_file
from lecode.providers.openai_compat import ChatClient, ProviderError
from lecode.providers.types import collect

BASE = "https://api.test/v1"
CHAT_URL = f"{BASE}/chat/completions"
KEY = "custom-key-123"


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "lecode.log"
    monkeypatch.setenv(LOG_FILE_ENV_VAR, str(path))
    yield path
    close_log_file()


async def _chat() -> None:
    tools = [
        {"type": "function", "function": {"name": "mcp:s:ask", "description": "", "parameters": {}}}
    ]
    async with ChatClient(BASE, api_key=KEY) as client:
        await collect(
            client.stream_chat(
                [{"role": "user", "content": "private prompt"}],
                model="m",
                tools=tools,
                max_tokens=7,
                reasoning_effort="high",
            )
        )


@respx.mock
async def test_logs_request_shape_and_full_error_body(log_file):
    assert init_log_file() is None
    raw = "bad tool name " + "x" * 600
    error = {"message": f"refused {KEY}", "code": 400, "metadata": {"raw": raw}}
    respx.post(CHAT_URL).respond(400, json={"error": error})
    with pytest.raises(ProviderError):
        await _chat()
    request, failure = log_file.read_text().splitlines()
    for part in ("model=m", "messages=1", "max_tokens=7", "thinking=high", '["mcp__s__ask"]'):
        assert part in request
    assert "status=400" in failure and raw in failure
    assert KEY not in failure and "private prompt" not in request + failure


@respx.mock
async def test_logs_stream_and_transport_failures(log_file):
    init_log_file()
    event = "data: " + json.dumps({"error": {"code": 400, "message": "in stream"}}) + "\n\n"
    respx.post(CHAT_URL).mock(side_effect=[httpx.Response(200, text=event), httpx.ReadTimeout("")])
    for _ in range(2):
        with pytest.raises(ProviderError):
            await _chat()
    lines = log_file.read_text().splitlines()
    assert "status=400" in lines[1] and "in stream" in lines[1]
    assert "cause=ReadTimeout" in lines[3]


@respx.mock
async def test_logs_success_without_the_answer(log_file):
    init_log_file()
    chunk = {"choices": [{"delta": {"content": "private answer"}, "finish_reason": "stop"}]}
    respx.post(CHAT_URL).respond(200, text=f"data: {json.dumps(chunk)}\n\n")
    await _chat()
    text = log_file.read_text()
    assert "finish=stop" in text and "private" not in text


def test_redacts_secrets_and_skips_other_modules(log_file):
    log_file.write_text("old\n")
    log_file.chmod(0o644)
    init_log_file()
    logging.getLogger("lecode.extras.mcp_client").debug(
        "failed\nhttps://u:pw@mcp.test/x?exaApiKey=abc Authorization: Bearer tok sk-or-v1-zzz"
    )
    logging.getLogger("lecode.extras.mcp_auth").warning("token leaked")
    old, line = log_file.read_text().splitlines()
    assert old == "old"
    assert "failed\\nhttps://" in line and "mcp.test/x?" in line
    assert not any(secret in line for secret in ("pw@", "abc", "tok", "zzz"))
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(LOG_FILE_ENV_VAR, raising=False)
    assert init_log_file() is None
    assert not logging.getLogger("lecode.providers").handlers


def test_cli_warns_but_continues_when_the_file_cannot_open(tmp_path, monkeypatch):
    monkeypatch.setenv(LOG_FILE_ENV_VAR, str(tmp_path / "missing" / "x.log"))
    monkeypatch.setattr(cli, "run_setup", lambda: 0)
    result = CliRunner().invoke(cli.app, ["--setup"])
    assert result.exit_code == 0
    assert "LECODE_LOG_FILE: cannot open" in result.stderr
