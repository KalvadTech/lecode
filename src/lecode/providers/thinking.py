"""Thinking levels per model, from the live catalog."""

from __future__ import annotations

from typing import get_args

from lecode.config.models import ThinkingLevel
from lecode.providers.catalog import AmbiguousModelError, Catalog, ModelInfo, ModelNotFoundError

ALL_LEVELS: tuple[ThinkingLevel, ...] = get_args(ThinkingLevel)
#: Offered when the catalog does not say which levels a model takes.
_COMMON_LEVELS = frozenset({"none", "low", "medium", "high"})


def _lookup(model: str, catalog: Catalog | None) -> ModelInfo | None:
    if catalog is None:
        return None
    try:
        return catalog.get(model)
    except ModelNotFoundError, AmbiguousModelError:
        return None


def thinking_levels(model: str, catalog: Catalog | None) -> tuple[ThinkingLevel, ...]:
    """The levels to offer for ``model``, always starting with ``auto``."""
    info = _lookup(model, catalog)
    reasoning = info.reasoning if info is not None else None
    if reasoning is None:
        offered = _COMMON_LEVELS
    elif not reasoning.supported:
        offered = frozenset()
    else:
        offered = (
            _COMMON_LEVELS if reasoning.efforts is None else frozenset(reasoning.efforts)
        ) - {"none"}
        if not reasoning.mandatory:
            offered |= {"none"}
    return tuple(level for level in ALL_LEVELS if level == "auto" or level in offered)


def reasoning_effort(level: ThinkingLevel, model: str, catalog: Catalog | None) -> str | None:
    """The effort to send for ``level``; ``None`` leaves the choice to the provider."""
    info = _lookup(model, catalog)
    reasoning = info.reasoning if info is not None else None
    if reasoning is None:
        return None if level in ("auto", "none") else level
    if not reasoning.supported:
        return None
    if level == "auto":
        return reasoning.default_effort if reasoning.default_enabled else None
    if level == "none" and reasoning.mandatory:
        return None
    return level


def describe_thinking(level: ThinkingLevel, model: str, catalog: Catalog | None) -> str:
    """``level`` for display; ``auto`` names the model's default when known."""
    effort = reasoning_effort(level, model, catalog) if level == "auto" else None
    return f"{level} ({effort})" if effort else level
