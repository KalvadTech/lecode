"""Model catalog.

The catalog is fetched live from the provider's ``/models`` endpoint at
startup (see :mod:`lecode.providers.live`); there is **no bundled snapshot**.
:meth:`Catalog.default` returns an empty catalog. Unbudgeted runs allow
unknown models (incomplete cost, provider-defined modalities, configured
context window); headless cost limits reject unknown prices before a call.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel


def _token_count(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


def cached_input_tokens(usage: Mapping[str, Any] | None) -> tuple[int, int]:
    """Prompt tokens read from and written to the provider's prompt cache.

    Both are part of the reported prompt tokens, not on top of them. Accepts our
    stored keys and OpenRouter's ``prompt_tokens_details``; malformed counts are 0.
    """
    usage = usage or {}
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, Mapping) else usage
    return _token_count(details.get("cached_tokens")), _token_count(
        details.get("cache_write_tokens")
    )


class Pricing(BaseModel):
    """USD per million tokens."""

    prompt: float
    completion: float
    #: False when the endpoint omitted or returned invalid prices; zero can be free.
    known: bool = True
    #: Cached prompt tokens; ``None`` (not listed) charges them at the prompt price.
    cache_read: float | None = None
    cache_write: float | None = None

    def cost(
        self, input_tokens: int, output_tokens: int, usage: Mapping[str, Any] | None = None
    ) -> float:
        """USD for one call; ``usage`` says how much of the input went through the cache."""
        read, written = cached_input_tokens(usage)
        cache_counted_in_input = read + written <= input_tokens
        fresh = input_tokens - read - written if cache_counted_in_input else input_tokens
        read_price = self.prompt if self.cache_read is None else self.cache_read
        write_price = self.prompt if self.cache_write is None else self.cache_write
        return (
            fresh * self.prompt
            + read * read_price
            + written * write_price
            + output_tokens * self.completion
        ) / 1e6


class Modalities(BaseModel):
    input: list[str]
    output: list[str]


class ReasoningInfo(BaseModel):
    """What the endpoint says about a model's thinking."""

    supported: bool = True
    #: Accepted effort levels; None when the endpoint does not list them.
    efforts: list[str] | None = None
    default_effort: str | None = None
    #: False when the model only thinks on request.
    default_enabled: bool = True
    #: True when thinking cannot be turned off.
    mandatory: bool = False


class ModelInfo(BaseModel):
    id: str
    name: str
    context_window: int
    max_output: int | None = None
    pricing: Pricing
    modalities: Modalities
    supports_tools: bool = True
    supports_reasoning: bool = False
    #: None when the endpoint says nothing about thinking.
    reasoning: ReasoningInfo | None = None
    #: Release date as a unix timestamp (OpenRouter's ``created``); None if unknown.
    created: int | None = None


class ModelNotFoundError(KeyError):
    """No catalog entry matched the query."""


class AmbiguousModelError(KeyError):
    """A prefix query matched more than one catalog entry."""

    def __init__(self, query: str, matches: list[str]) -> None:
        self.query = query
        self.matches = matches
        super().__init__(f"ambiguous model '{query}', matches: {', '.join(matches)}")


class Catalog:
    """Lookup over a set of :class:`ModelInfo` entries, keyed by id."""

    def __init__(self, entries: list[ModelInfo]) -> None:
        self._entries: dict[str, ModelInfo] = {e.id: e for e in entries}

    @classmethod
    def default(cls) -> Catalog:
        """An empty catalog — model data comes from the live ``/models`` fetch."""
        return cls([])

    def get(self, query: str) -> ModelInfo:
        """Resolve ``query`` by exact id, unique id prefix, or name (any case)."""
        if query in self._entries:
            return self._entries[query]

        prefix_matches = [e for e in self._entries.values() if e.id.startswith(query)]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
        if len(prefix_matches) > 1:
            raise AmbiguousModelError(query, sorted(e.id for e in prefix_matches))

        lowered = query.lower()
        name_matches = [e for e in self._entries.values() if e.name.lower() == lowered]
        if len(name_matches) == 1:
            return name_matches[0]
        if len(name_matches) > 1:
            raise AmbiguousModelError(query, sorted(e.id for e in name_matches))

        raise ModelNotFoundError(f"unknown model: {query}")

    def all(self) -> list[ModelInfo]:
        """All entries, sorted by id."""
        return [self._entries[k] for k in sorted(self._entries)]

    def modalities_for(self, model_id: str) -> Modalities:
        """Input/output modalities for a model (accepts any lookup form)."""
        return self.get(model_id).modalities

    def merge(self, entries: list[ModelInfo]) -> Catalog:
        """Return a new catalog with ``entries`` merged in by id.

        Incoming entries replace same-id entries and are appended otherwise;
        this is the hook for the Phase 3 remote catalog refresh.
        """
        merged = dict(self._entries)
        for entry in entries:
            merged[entry.id] = entry
        return Catalog(list(merged.values()))
