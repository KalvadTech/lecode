"""Model catalog.

The catalog is fetched live from the provider's ``/models`` endpoint at
startup (see :mod:`lecode.providers.live`); there is **no bundled snapshot**.
:meth:`Catalog.default` returns an empty catalog. Unbudgeted runs allow
unknown models (incomplete cost, provider-defined modalities, configured
context window); headless cost limits reject unknown prices before a call.
"""

from __future__ import annotations

from pydantic import BaseModel


class Pricing(BaseModel):
    """USD per million tokens."""

    prompt: float
    completion: float
    #: False when the endpoint omitted or returned invalid prices; zero can be free.
    known: bool = True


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
