"""OpenRouter preset over the generic OpenAI-compatible client.

Adds the app-identity headers, maps the live ``/models`` catalog into
:class:`~lecode.providers.catalog.ModelInfo` entries, and builds ``provider``
routing hints for ``extra_body`` pass-through. Prompt caching needs no code
here: message ``cache_control`` fields are serialized untouched by the client.
"""

from __future__ import annotations

import math
from typing import Any

from lecode.providers.catalog import Modalities, ModelInfo, Pricing, ReasoningInfo
from lecode.providers.openai_compat import ChatClient

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

#: App-identity headers sent on every OpenRouter request.
APP_HEADERS: dict[str, str] = {
    "HTTP-Referer": "https://github.com/KalvadTech/lecode",
    "X-Title": "lecode",
}

#: Ask OpenRouter to return the real billed cost (``usage.cost``) per request.
USAGE_INCLUDE_BODY: dict[str, Any] = {"usage": {"include": True}}


def openrouter_client(
    api_key: str | None = None,
    *,
    extra_headers: dict[str, str] | None = None,
    timeout: Any = None,
    tls_verify: bool = True,
) -> ChatClient:
    """A :class:`ChatClient` preconfigured for OpenRouter.

    ``usage.include`` makes OpenRouter return the real billed cost per
    request (``usage.cost``), so spend is provider-reported, not estimated.
    """
    headers = dict(APP_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    return ChatClient(
        OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers=headers,
        timeout=timeout,
        tls_verify=tls_verify,
        default_extra_body=dict(USAGE_INCLUDE_BODY),
    )


def _per_million(pricing: dict[str, Any], key: str) -> float | None:
    """Convert OpenRouter per-token pricing (string) to per-million-token float."""
    try:
        if isinstance(pricing[key], bool):
            return None
        value = float(pricing[key]) * 1_000_000
        return value if math.isfinite(value) and value >= 0 else None
    except KeyError, TypeError, ValueError, OverflowError:
        return None


def _reasoning(item: dict[str, Any], supported: list[str]) -> ReasoningInfo | None:
    data = item.get("reasoning")
    if not isinstance(data, dict):
        if supported and "reasoning" not in supported:
            return ReasoningInfo(supported=False)
        return None
    efforts = data.get("supported_efforts")
    default = data.get("default_effort")
    return ReasoningInfo(
        efforts=[e for e in efforts if isinstance(e, str)] if isinstance(efforts, list) else None,
        default_effort=default if isinstance(default, str) else None,
        default_enabled=data.get("default_enabled") is not False,
        mandatory=data.get("mandatory") is True,
    )


def map_remote_model(item: dict[str, Any]) -> ModelInfo | None:
    """Map one ``/models`` entry to :class:`ModelInfo`.

    Tolerates missing fields; returns ``None`` only for entries without an
    id. Entries from a plain OpenAI-shaped endpoint carry just an id — those
    get a default 128k context window and unknown pricing.
    """
    model_id = item.get("id")
    if not model_id:
        return None
    context_length = item.get("context_length") or 128_000
    architecture = item.get("architecture") or {}
    supported = item.get("supported_parameters") or []
    top_provider = item.get("top_provider") or {}
    try:
        created = int(item["created"]) if item.get("created") else None
    except TypeError, ValueError:
        created = None
    pricing = item.get("pricing")
    pricing = pricing if isinstance(pricing, dict) else {}
    prompt_price = _per_million(pricing, "prompt")
    completion_price = _per_million(pricing, "completion")
    return ModelInfo(
        id=model_id,
        name=item.get("name") or model_id,
        context_window=int(context_length),
        max_output=top_provider.get("max_completion_tokens") or None,
        pricing=Pricing(
            prompt=prompt_price or 0.0,
            completion=completion_price or 0.0,
            known=prompt_price is not None and completion_price is not None,
        ),
        modalities=Modalities(
            input=list(architecture.get("input_modalities") or ["text"]),
            output=list(architecture.get("output_modalities") or ["text"]),
        ),
        supports_tools="tools" in supported if supported else True,
        supports_reasoning="reasoning" in supported,
        reasoning=_reasoning(item, supported),
        created=created,
    )


async def fetch_remote_catalog(client: ChatClient) -> list[ModelInfo]:
    """Fetch the live OpenRouter catalog as :class:`ModelInfo` entries."""
    entries = []
    for item in await client.list_models():
        mapped = map_remote_model(item)
        if mapped is not None:
            entries.append(mapped)
    return entries


def routing_extra_body(
    order: list[str] | None = None,
    *,
    allow_fallbacks: bool | None = None,
    sort: str | None = None,
) -> dict[str, Any]:
    """OpenRouter ``provider`` routing hints, for ``extra_body`` pass-through."""
    provider: dict[str, Any] = {}
    if order:
        provider["order"] = list(order)
    if allow_fallbacks is not None:
        provider["allow_fallbacks"] = allow_fallbacks
    if sort is not None:
        provider["sort"] = sort
    return {"provider": provider}
