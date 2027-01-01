"""Contract tests for the OpenAI-compatible streaming client (SSE, errors)."""

from __future__ import annotations

import json
import re

import httpx
import pytest
import respx

from lecode.providers.openai_compat import ChatClient, ProviderError, _wire_tool_name
from lecode.providers.retry import retry_async
from lecode.providers.types import Done, TokenDelta, ToolCallDelta, Usage, collect

BASE = "https://api.test/v1"
CHAT_URL = f"{BASE}/chat/completions"


def _sse(*events: str) -> bytes:
    """Encode SSE events, blank-line separated."""
    return ("\n\n".join(events) + "\n\n").encode()


def _chunk(delta: dict | None = None, finish: str | None = None, usage: dict | None = None) -> str:
    chunk: dict = {"id": "chatcmpl-1", "choices": []}
    if delta is not None or finish is not None:
        chunk["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    if usage is not None:
        chunk["usage"] = usage
    return "data: " + json.dumps(chunk)


async def _aiter(body: bytes):
    yield body


def _sse_route(body: bytes) -> respx.Route:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_aiter(body), headers={"content-type": "text/event-stream"}
        )

    return respx.post(CHAT_URL).mock(side_effect=handler)


async def _stream_events(client: ChatClient) -> list:
    """One full pass over a simple prompt stream."""
    messages = [{"role": "user", "content": "hi"}]
    return [e async for e in client.stream_chat(messages, model="m")]


async def _collect_once(client: ChatClient):
    """One collected turn over a simple prompt stream."""
    messages = [{"role": "user", "content": "hi"}]
    return await collect(client.stream_chat(messages, model="m"))


@respx.mock
async def test_token_stream_and_done():
    _sse_route(
        _sse(_chunk({"content": "Hello"}), _chunk({"content": " world"}, "stop"), "data: [DONE]")
    )
    async with ChatClient(BASE, api_key="sk-test") as client:
        events = await _stream_events(client)
    assert events == [
        TokenDelta(text="Hello"),
        TokenDelta(text=" world"),
        Done(finish_reason="stop"),
    ]


@respx.mock
async def test_request_shape_and_auth_header():
    route = _sse_route(_sse(_chunk({"content": "ok"}, "stop"), "data: [DONE]"))
    async with ChatClient(BASE, api_key="sk-test") as client:
        await collect(client.stream_chat([{"role": "user", "content": "hi"}], model="m"))
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer sk-test"
    payload = json.loads(request.content)
    assert payload["model"] == "m"
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}


@respx.mock
async def test_keyless_client_sends_no_authorization():
    route = _sse_route(_sse(_chunk({"content": "ok"}, "stop"), "data: [DONE]"))
    async with ChatClient(BASE) as client:
        await collect(client.stream_chat([{"role": "user", "content": "hi"}], model="m"))
    assert "authorization" not in route.calls.last.request.headers


@respx.mock
async def test_multiline_data_and_comments_ignored():
    # One JSON payload split across two data: lines, plus a keep-alive comment.
    body = (
        b": keep-alive\n"
        b"\n"
        b'data: {"choices": [{"delta": {"content":\n'
        b'data:  "Hi"}, "finish_reason": "stop"}]}\n'
        b"\n"
        b"data: [DONE]\n"
        b"\n"
    )
    _sse_route(body)
    async with ChatClient(BASE) as client:
        events = await _stream_events(client)
    assert events == [TokenDelta(text="Hi"), Done(finish_reason="stop")]


@respx.mock
async def test_reasoning_deltas_both_keys():
    body = _sse(
        _chunk({"reasoning_content": "let me "}),
        _chunk({"reasoning": "think"}),
        _chunk({"content": "answer"}, "stop"),
        "data: [DONE]",
    )
    _sse_route(body)
    async with ChatClient(BASE) as client:
        message = await _collect_once(client)
    assert message.reasoning == "let me think"
    assert message.content == "answer"


@respx.mock
async def test_interleaved_tool_calls_accumulate_by_index():
    body = _sse(
        _chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "read", "arguments": '{"path":'},
                    }
                ]
            }
        ),
        _chunk(
            {
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "call_2",
                        "function": {"name": "grep", "arguments": '{"pat":'},
                    }
                ]
            }
        ),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "a.py"}'}}]}),
        _chunk({"tool_calls": [{"index": 1, "function": {"arguments": ' "x"}'}}]}, "tool_calls"),
        "data: [DONE]",
    )
    _sse_route(body)
    async with ChatClient(BASE) as client:
        events = await _stream_events(client)
        message = await _collect_once(client)
    assert any(isinstance(e, ToolCallDelta) and e.index == 1 for e in events)
    assert message.finish_reason == "tool_calls"
    assert message.tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read", "arguments": '{"path": "a.py"}'},
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "grep", "arguments": '{"pat": "x"}'},
        },
    ]


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        {"input_tokens": "10", "output_tokens": "5", "cost_usd": "0.25"},
    ],
)
@respx.mock
async def test_usage_captured_from_final_chunk(usage):
    body = _sse(_chunk({"content": "ok"}, "stop"), _chunk(usage=usage), "data: [DONE]")
    _sse_route(body)
    async with ChatClient(BASE) as client:
        events = await _stream_events(client)
    assert Usage(usage=usage) in events


@respx.mock
async def test_multimodal_content_parts_serialized_verbatim():
    route = _sse_route(_sse(_chunk({"content": "ok"}, "stop"), "data: [DONE]"))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {
                    "type": "file",
                    "file": {"file_data": "data:application/pdf;base64,BBB", "filename": "x.pdf"},
                },
            ],
        }
    ]
    async with ChatClient(BASE) as client:
        await collect(client.stream_chat(messages, model="m"))
    payload = json.loads(route.calls.last.request.content)
    assert payload["messages"][0]["content"] == messages[0]["content"]


@respx.mock
async def test_cache_control_passes_through_verbatim():
    route = _sse_route(_sse(_chunk({"content": "ok"}, "stop"), "data: [DONE]"))
    messages = [
        {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}},
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}],
        },
    ]
    async with ChatClient(BASE) as client:
        await collect(client.stream_chat(messages, model="m"))
    payload = json.loads(route.calls.last.request.content)
    assert payload["messages"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (408, True),
        (409, True),
        (429, True),
        (500, True),
        (502, True),
        (503, True),
        (504, True),
    ],
)
@respx.mock
async def test_error_mapping_per_status(status: int, retryable: bool):
    body = json.dumps({"error": {"message": f"boom {status}", "code": status}})
    respx.post(CHAT_URL).mock(return_value=httpx.Response(status, text=body))
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError) as excinfo:
            await collect(client.stream_chat([{"role": "user", "content": "hi"}], model="m"))
    error = excinfo.value
    assert error.status == status
    assert error.retryable is retryable
    assert f"boom {status}" in str(error)


@respx.mock
async def test_midstream_error_event_raises():
    body = _sse(
        _chunk({"content": "partial"}),
        "data: " + json.dumps({"error": {"message": "upstream exploded", "code": 502}}),
        "data: [DONE]",
    )
    _sse_route(body)
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError) as excinfo:
            await collect(client.stream_chat([{"role": "user", "content": "hi"}], model="m"))
    assert excinfo.value.status == 502
    assert excinfo.value.retryable is True
    assert "upstream exploded" in str(excinfo.value)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("code", "metadata", "status", "category", "retryable"),
    [
        ("401", None, 401, "authentication", False),
        ("402", None, 402, "budget", False),
        ("404", None, 404, "model_not_found", False),
        ("429", None, 429, "rate_limit", True),
        ("502", None, 502, "upstream", True),
        ("server_error", None, 500, "upstream", True),
        ("invalid_api_key", None, 401, "authentication", False),
        ("model_not_found", None, 400, "model_not_found", False),
        ("insufficient_quota", None, 429, "budget", False),
        ("credit_balance_exhausted", None, 429, "budget", False),
        (500, {"error_type": "authentication"}, 500, "authentication", True),
        ("server_error", {"error_type": "payment_required"}, 500, "budget", False),
        (429, {"error_type": "not_found"}, 429, "model_not_found", True),
        (429, {"error_type": "payment_required"}, 429, "budget", False),
        (502, {"error_type": "provider_overloaded"}, 502, "upstream", True),
        ("429", [], 429, "rate_limit", True),
    ],
)
@respx.mock
async def test_http_and_stream_errors_share_classification(
    stream, code, metadata, status, category, retryable
):
    error = {"code": code, "message": "provider failed", "metadata": metadata}
    if stream:
        _sse_route(_sse("data: " + json.dumps({"error": error})))
    else:
        respx.post(CHAT_URL).respond(status, json={"error": error})
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError, match="provider failed") as excinfo:
            await _collect_once(client)
    assert excinfo.value.category == category
    assert excinfo.value.retryable is retryable
    if not stream:
        assert excinfo.value.status == status


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [400, 501])
@respx.mock
async def test_semantic_codes_do_not_expand_numeric_retry_policy(stream, status):
    error = (
        {"code": status, "metadata": {"error_type": "server"}}
        if stream
        else {"code": "server_error"}
    )
    if stream:
        _sse_route(_sse("data: " + json.dumps({"error": error})))
    else:
        respx.post(CHAT_URL).respond(status, json={"error": error})
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError) as excinfo:
            await _collect_once(client)
    assert excinfo.value.status == status
    assert excinfo.value.category == "upstream"
    assert excinfo.value.retryable is False


@pytest.mark.parametrize(
    "payload",
    [
        '{"error": {"code": "unknown"}}',
        '{"error": {"code": []}}',
        '{"error": {"code": true}}',
        '{"error": {"code": 429.0}}',
        '{"error": {"code": "\uff14\uff12\uff19"}}',
        '{"error": []}',
        '{"error": null}',
        "{invalid json",
        "[]",
        "null",
        '{"choices": [null]}',
        '{"choices": {}}',
        '{"usage": [1]}',
        '{"usage": {"prompt_tokens": "invalid"}}',
        '{"usage": {"cost_usd": "invalid"}}',
        '{"choices": [{"delta": {"content": 1}}]}',
        '{"choices": [{"delta": {"reasoning": [1]}}]}',
        '{"choices": [{"delta": {"reasoning_content": []}}]}',
        '{"choices": [{"delta": {"reasoning_content": false}}]}',
        '{"choices": [{"delta": {"tool_calls": [{"index": []}]}}]}',
        '{"choices": [{"finish_reason": "error"}]}',
    ],
)
@respx.mock
async def test_unknown_or_malformed_stream_errors_are_not_retried(payload):
    _sse_route(_sse("data: " + payload))
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError) as excinfo:
            await _collect_once(client)
    assert excinfo.value.category == "stream"
    assert excinfo.value.retryable is False


@pytest.mark.parametrize("code", ["429", "server_error"])
@respx.mock
async def test_string_coded_stream_error_retries_and_recovers(monkeypatch, code):
    async def no_sleep(delay):
        pass

    monkeypatch.setattr("lecode.providers.retry.sleep", no_sleep)
    first = _sse(
        _chunk({"content": "discard this partial answer"}),
        "data: " + json.dumps({"error": {"code": code}}),
    )
    second = _sse(_chunk({"content": "recovered"}, "stop"), "data: [DONE]")
    route = respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(200, content=_aiter(first)),
            httpx.Response(200, content=_aiter(second)),
        ]
    )
    async with ChatClient(BASE) as client:
        result = await retry_async(lambda: _collect_once(client))
    assert result.content == "recovered"
    assert route.call_count == 2


@respx.mock
async def test_malformed_compressed_stream_is_not_retried():
    def handler(request):
        return httpx.Response(
            200,
            content=_aiter(b"not-a-gzip-stream"),
            headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
        )

    route = respx.post(CHAT_URL).mock(side_effect=handler)
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError) as excinfo:
            await retry_async(lambda: _collect_once(client))
    assert excinfo.value.category == "stream"
    assert excinfo.value.retryable is False
    assert route.call_count == 1


@respx.mock
async def test_transport_error_is_retryable():
    respx.post(CHAT_URL).mock(side_effect=httpx.ConnectError("connection refused"))
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError) as excinfo:
            await collect(client.stream_chat([{"role": "user", "content": "hi"}], model="m"))
    assert excinfo.value.retryable is True


@respx.mock
async def test_list_models():
    respx.get(f"{BASE}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "a"}, {"id": "b"}]})
    )
    async with ChatClient(BASE) as client:
        models = await client.list_models()
    assert models == [{"id": "a"}, {"id": "b"}]


@respx.mock
async def test_complete_helper_collects():
    _sse_route(_sse(_chunk({"content": "full answer"}, "stop"), "data: [DONE]"))
    async with ChatClient(BASE) as client:
        message = await client.complete([{"role": "user", "content": "hi"}], model="m")
    assert message.content == "full answer"
    assert message.finish_reason == "stop"


def _spec(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": "", "parameters": {}}}


def _call_chunk(name: str | None = None, arguments: str | None = None, index: int = 0) -> str:
    function = {"name": name, "arguments": arguments}
    return _chunk({"tool_calls": [{"index": index, "id": None, "function": function}]})


def test_wire_tool_names_are_valid_and_unique():
    assert _wire_tool_name("read") == "read"
    assert _wire_tool_name("mcp:codeg-mcp:ask_user") == "mcp__codeg-mcp__ask_user"
    names = [
        "mcp:a:b__c",
        "mcp:a__b:c",
        "mcp:a_:b",
        "mcp:a:_b",
        "mcp:a:b.c",
        "mcp:a:b/c",
        "mcp:a:b:c",
        "mcp:s:" + "x" * 80,
        "mcp:s:" + "x" * 81,
    ]
    wired = [_wire_tool_name(name) for name in names]
    assert len(set(wired)) == len(names)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) for name in wired)


@respx.mock
async def test_mcp_tool_names_round_trip_without_touching_history():
    name = "mcp:codeg-mcp:ask"
    wire = "mcp__codeg-mcp__ask"
    route = _sse_route(_sse(_call_chunk(wire, "{}"), _chunk({}, "tool_calls"), "data: [DONE]"))
    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "name": name, "content": "ok"},
    ]
    tools = [_spec("read"), _spec(name)]
    before = json.dumps([messages, tools])
    async with ChatClient(BASE) as client:
        completed = await collect(client.stream_chat(messages, model="m", tools=tools))
    payload = json.loads(route.calls.last.request.content)
    assert [t["function"]["name"] for t in payload["tools"]] == ["read", wire]
    assert payload["messages"][1]["tool_calls"][0]["function"]["name"] == wire
    assert payload["messages"][2]["name"] == wire
    assert completed.tool_calls[0]["function"] == {"name": name, "arguments": "{}"}
    assert json.dumps([messages, tools]) == before


@pytest.mark.parametrize(
    ("fragments", "expected"),
    [
        (["mcp__s__", "ask"], "mcp:s:ask"),
        (["mcp__s__ask", "_user"], "mcp:s:ask_user"),
        (["mcp:s:ask"], "mcp:s:ask"),
        (["unknown"], "unknown"),
    ],
)
@pytest.mark.parametrize("arguments", [None, "{}"])
@respx.mock
async def test_split_tool_names_are_mapped_back(fragments, expected, arguments):
    chunks = [_call_chunk(fragment) for fragment in fragments]
    _sse_route(_sse(*chunks, _call_chunk(None, arguments), _chunk({}, "tool_calls")))
    tools = [_spec("mcp:s:ask"), _spec("mcp:s:ask_user")]
    async with ChatClient(BASE) as client:
        completed = await collect(
            client.stream_chat([{"role": "user", "content": "hi"}], model="m", tools=tools)
        )
    assert completed.tool_calls[0]["function"] == {"name": expected, "arguments": arguments or ""}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (
            {"provider_name": "Mistral", "raw": '{"message":\n "bad tool name"}'},
            'Provider returned error (Mistral: {"message": "bad tool name"})',
        ),
        ({"raw": {"message": "bad"}}, 'Provider returned error ({"message": "bad"})'),
        ({"provider_name": "Mistral"}, "Provider returned error (Mistral)"),
        ({"raw": "x" * 600}, f"Provider returned error ({'x' * 500}...)"),
        ({"provider_name": 1, "raw": None}, "Provider returned error"),
    ],
)
@respx.mock
async def test_errors_show_the_upstream_reason(stream, metadata, expected):
    error = {"code": 400, "message": "Provider returned error", "metadata": metadata}
    if stream:
        _sse_route(_sse("data: " + json.dumps({"error": error})))
    else:
        respx.post(CHAT_URL).respond(400, json={"error": error})
    async with ChatClient(BASE) as client:
        with pytest.raises(ProviderError) as excinfo:
            await _collect_once(client)
    assert str(excinfo.value) == expected
