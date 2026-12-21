"""System prompt assembly.

The base prompt is the embedded ``prompts/minimal.md`` (default) or
``prompts/rich.md`` (``llm.system_prompt.style = "rich"``), optionally layered
with a named persona snippet. ``llm.system_prompt.custom`` replaces the base
entirely. An environment note (the working directory — commands already run
there) follows the base, then project context (the AGENTS.md walk), then the
memory and skills seams (Phases 7 and 6).
"""

from __future__ import annotations

from pathlib import Path

from lecode.config.models import Config
from lecode.context import agents_md, resources


def base_prompt(config: Config, cwd: Path) -> str:
    """Editable base only; dynamic context and memory must never be frozen into custom text."""
    prompt_cfg = config.llm.system_prompt
    if prompt_cfg.custom is not None:
        return prompt_cfg.custom
    base = resources.load_text("prompts", f"{prompt_cfg.style}.md", cwd)
    if prompt_cfg.style == "rich" and prompt_cfg.persona:
        persona = resources.load_text("prompts", f"personas/{prompt_cfg.persona}.md", cwd)
        base = base.rstrip() + "\n\n" + persona.strip()
    return base


def system_prompt_sections(
    config: Config,
    cwd: Path,
    *,
    memory_text: str | None = None,
    extra: str | None = None,
) -> list[tuple[str, str]]:
    """Labeled system prompt parts: base, environment, AGENTS.md walk, memory, extras."""
    sections = [("base", base_prompt(config, cwd).strip())]

    # Anchors the working directory so models don't defensively `cd` first.
    sections.append(
        (
            "environment",
            f"## Environment\n\n"
            f"- Working directory: {cwd} — commands already run there; do not `cd` first.",
        )
    )

    context = agents_md.render(agents_md.collect(cwd))
    if context:
        sections.append(("AGENTS.md", context))

    if memory_text:  # Phase 7 seam: persistent memory injection
        sections.append(("memory", memory_text.strip()))
    if extra:  # Phase 6 seam: skills listing
        sections.append(("agent/skills", extra.strip()))

    return sections


def build_system_prompt(
    config: Config,
    cwd: Path,
    *,
    memory_text: str | None = None,
    extra: str | None = None,
) -> str:
    """Assemble the system prompt: base + environment + AGENTS.md walk + memory + extras."""
    sections = system_prompt_sections(config, cwd, memory_text=memory_text, extra=extra)
    return "\n\n".join(text for _, text in sections)
