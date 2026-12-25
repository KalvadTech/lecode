"""Carrying a model's own reasoning across requests, unmodified.

Reasoning is stored on the assistant message under the field name the endpoint
used, stamped with the model that wrote it, and sent back as it came. Signed
and encrypted blocks are opaque: they are never edited, only sent or left out.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from lecode.providers.types import ChatMessage

#: Where endpoints put reasoning, most specific first.
REASONING_PAYLOADS = ("reasoning_details", "reasoning_content", "reasoning")

#: Local bookkeeping: which model wrote the reasoning. Never sent.
REASONING_MODEL = "reasoning_model"

_STREAMED_TEXT = ("text", "summary", "data")


def _continues(block: Mapping[str, Any], fragment: Mapping[str, Any]) -> bool:
    if block.get("type") != fragment.get("type"):
        return False
    if block.get("index") != fragment.get("index"):
        return False
    if block.get("id") and fragment.get("id") and block["id"] != fragment["id"]:
        return False
    if block.get("type") == "reasoning.encrypted" and fragment.get("index") is None:
        return False
    return not (block.get("signature") and any(fragment.get(key) for key in _STREAMED_TEXT))


def merge_reasoning_details(fragments: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reassemble streamed ``reasoning_details`` fragments into whole blocks, in order.

    Text already closed by a signature is never extended: what follows is a new block.
    """
    blocks: list[dict[str, Any]] = []
    for fragment in fragments:
        candidates = blocks if fragment.get("index") is not None else blocks[-1:]
        block = next((b for b in reversed(candidates) if _continues(b, fragment)), None)
        if block is None:
            blocks.append(dict(fragment))
            continue
        for key, value in fragment.items():
            if value is None:
                continue
            if key in _STREAMED_TEXT:
                block[key] = (block.get(key) or "") + value
            elif key == "signature":
                if value != block.get(key):
                    block[key] = (block.get(key) or "") + value
            elif block.get(key) is None:
                block[key] = value
    return blocks


def _is_unsigned_claude_text(block: Mapping[str, Any], model: str) -> bool:
    return (
        block.get("type") == "reasoning.text"
        and not block.get("signature")
        and "claude" in f"{block.get('format')} {model}"
    )


def complete_blocks(blocks: Iterable[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    """Drop Claude thinking cut off before its signature; it can never be accepted."""
    return [block for block in blocks if not _is_unsigned_claude_text(block, model)]


def without_reasoning(message: Mapping[str, Any]) -> dict[str, Any]:
    """The message as it was before reasoning was kept: text and tool calls only."""
    return {
        key: value
        for key, value in message.items()
        if key != REASONING_MODEL and key not in REASONING_PAYLOADS
    }


def reasoning_text(message: Mapping[str, Any]) -> str:
    """Human-readable reasoning, without signatures or encrypted data."""
    details = message.get("reasoning_details")
    if isinstance(details, list):
        parts = [d.get("text") or d.get("summary") for d in details if isinstance(d, dict)]
        return "\n\n".join(str(part) for part in parts if part)
    return str(message.get("reasoning_content") or message.get("reasoning") or "")


def reasoning_chars(message: Mapping[str, Any]) -> int:
    """Characters the reasoning adds to a request, opaque data included."""
    payload = {key: message[key] for key in REASONING_PAYLOADS if message.get(key)}
    return len(json.dumps(payload, ensure_ascii=False)) if payload else 0


def reasoning_key(message: Mapping[str, Any]) -> str | None:
    """Stable identity of a message's reasoning, or ``None`` when it has none."""
    payload = {key: message[key] for key in REASONING_PAYLOADS if message.get(key)}
    if not payload:
        return None
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _vendor(model: str) -> str:
    vendor, slash, _ = model.lstrip("~").partition("/")
    return vendor if slash else model


def outgoing_messages(
    history: Sequence[Mapping[str, Any]], model: str, rejected: Collection[str] = ()
) -> tuple[list[ChatMessage], list[str]]:
    """The messages to send to ``model``, and the keys of the reasoning they carry.

    Reasoning goes back to any model of the vendor that wrote it (the API ignores
    blocks a sibling model cannot read) unless its key was already ``rejected``.
    """
    messages: list[ChatMessage] = []
    sent: list[str] = []
    for message in history:
        key = reasoning_key(message)
        author = str(message.get(REASONING_MODEL) or "")
        if key is None:
            outgoing = dict(message)
        elif key in rejected or _vendor(author) != _vendor(model):
            outgoing = without_reasoning(message)
        else:
            outgoing = {k: v for k, v in message.items() if k != REASONING_MODEL}
            sent.append(key)
        messages.append(cast("ChatMessage", outgoing))
    return messages, sent
