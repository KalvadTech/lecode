"""Startup loading screen.

The ASCII banner prints the instant startup begins. Subsystem steps
(config, session, provider, prompt, AGENTS.md context, skills, agents,
memory, tools, permissions, hooks, pierre, LSP) are collected quietly:
a warning prints at once, in full, and :meth:`LoadingProgress.finish`
closes with one ``ready`` line. The slow background steps (model fetch,
MCP connect) report into the feed when they land. Headless mode never
shows it. The panel renderer is kept for snapshot-style rendering.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from lecode.config.loader import lsp_off_reason
from lecode.context.agents_md import collect as collect_agents_md

if TYPE_CHECKING:
    from lecode.agent.builder import Runtime
    from lecode.config.loader import LoadedConfig
    from lecode.config.models import Config
    from lecode.extras.mcp_client import ServerStatus
    from lecode.providers import ProviderSpec
    from lecode.session.storage import Session, SessionStore
    from lecode.tui.themes import Theme

#: Step statuses.
OK = "ok"
WARN = "warn"
SKIP = "skip"
PENDING = "pending"

_MARKS = {OK: "✓", WARN: "!", SKIP: "–", PENDING: "…"}  # noqa: RUF001

#: Label column width for progressive lines (the longest label).
LABEL_WIDTH = len("permissions")

#: ASCII-art banner (pyfiglet "ansi_shadow") printed above the loading panel.
_BANNER = """\
██╗     ███████╗ ██████╗ ██████╗ ██████╗ ███████╗
██║     ██╔════╝██╔════╝██╔═══██╗██╔══██╗██╔════╝
██║     █████╗  ██║     ██║   ██║██║  ██║█████╗
██║     ██╔══╝  ██║     ██║   ██║██║  ██║██╔══╝
███████╗███████╗╚██████╗╚██████╔╝██████╔╝███████╗
╚══════╝╚══════╝ ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝"""

_BYLINE = "by Kalvad"


def _gradient_stops(theme: Theme) -> tuple[str, ...]:
    """Deep purple → brand violet → fuchsia, following the theme."""
    return ("#7c3aed", theme.accent, theme.permission)


def _lerp_color(a: str, b: str, t: float) -> str:
    """Linear interpolation between two ``#rrggbb`` colors."""
    ar, ag, ab = (int(a[i : i + 2], 16) for i in (1, 3, 5))
    br, bg, bb = (int(b[i : i + 2], 16) for i in (1, 3, 5))
    r = round(ar + (br - ar) * t)
    g = round(ag + (bg - ag) * t)
    blue = round(ab + (bb - ab) * t)
    return f"#{r:02x}{g:02x}{blue:02x}"


def _gradient_color(t: float, stops: tuple[str, ...]) -> str:
    """Piecewise-linear color at position ``t`` (0..1) across ``stops``."""
    span = (len(stops) - 1) * min(max(t, 0.0), 1.0)
    i = min(int(span), len(stops) - 2)
    return _lerp_color(stops[i], stops[i + 1], span - i)


def _gradient_text(text: str, stops: tuple[str, ...]) -> Text:
    """``text`` as Rich text with a horizontal gradient across ``stops``."""
    lines = text.splitlines()
    width = max(len(line) for line in lines)
    out = Text()
    for row, line in enumerate(lines):
        if row:
            out.append("\n")
        for col, char in enumerate(line):
            if char == " ":
                out.append(char)
            else:
                out.append(char, style=_gradient_color(col / (width - 1), stops))
    return out


@dataclass(frozen=True)
class LoadStep:
    """One line of the loading screen: what loaded, with what detail."""

    label: str
    detail: str
    status: str = OK


def _rel(path: Path, cwd: Path) -> str:
    """Display ``path`` relative to ``cwd`` when possible."""
    try:
        return str(path.relative_to(cwd))
    except ValueError:
        return str(path)


def _join_names(names: list[str], cap: int = 6) -> str:
    if len(names) <= cap:
        return ", ".join(names)
    return ", ".join(names[:cap]) + f" +{len(names) - cap} more"


def session_step(session: Session, store: SessionStore, *, resumed: bool) -> LoadStep:
    """The session line: name, and for resumes the message count."""
    if resumed:
        from lecode.session.stats import session_stats

        stats = session_stats(store, session)
        return LoadStep("session", f"{session.meta.name} · resumed, {stats.message_count} messages")
    return LoadStep("session", f"{session.meta.name} · new session")


def config_step(loaded: LoadedConfig, cwd: Path) -> LoadStep:
    """Which config files were merged, plus a warning count."""
    if loaded.sources:
        detail = " + ".join(_rel(Path(s), cwd) for s in loaded.sources)
    else:
        detail = "defaults (no config file)"
    status = WARN if loaded.warnings else OK
    if loaded.warnings:
        detail += f" · {len(loaded.warnings)} warning(s)"
    return LoadStep("config", detail, status)


def provider_step(config: Config, provider_spec: ProviderSpec, key_source: str) -> LoadStep:
    """Provider, model, and where the key came from (never the key itself)."""
    auth = {"none": "no API key", "cli": "key from --api-key"}.get(
        key_source, f"key from {key_source}"
    )
    return LoadStep(
        "provider",
        f"{provider_spec.name} · {provider_spec.base_url}\nmodel {config.llm.model} · {auth}",
    )


def models_step(models_origin: str | None, models_count: int) -> LoadStep | None:
    """Model-catalog provenance; ``None`` when no fetch was attempted."""
    if models_origin == "live":
        return LoadStep("models", f"{models_count} fetched live from the provider")
    if models_origin is not None:
        return LoadStep("models", "unavailable (fetch failed)", WARN)
    return None


def mcp_step(config: Config, mcp_servers: list[ServerStatus] | None = None) -> LoadStep:
    """The MCP line: live per-server status when probed, else configuration."""
    # with live statuses (the caller connected the servers first)
    if mcp_servers is not None:
        lines: list[str] = []
        for s in mcp_servers:
            if s.state == "connected":
                lines.append(f"{s.name}: connected · {s.tools} tools")
            elif s.state == "failed":
                lines.append(f"{s.name}: failed · {s.error or 'connect error'}")
            elif s.state == "auth_required":
                lines.append(s.auth_hint)
            else:
                lines.append(f"{s.name}: disabled")
        if not lines:
            return LoadStep("mcp", "no servers", SKIP)
        degraded = any(s.state in ("failed", "auth_required") for s in mcp_servers)
        return LoadStep("mcp", "\n".join(lines), WARN if degraded else OK)

    # no live statuses (tests, headless): report the configuration only
    configured = sorted(n for n, s in config.mcp.servers.items() if s.enabled)
    if configured:
        return LoadStep("mcp", _join_names(configured, cap=3), OK)
    return LoadStep("mcp", "no servers", SKIP)


def prompt_step(config: Config) -> LoadStep:
    """Which system prompt is in use."""
    sp = config.llm.system_prompt
    if sp.custom:
        detail = "custom override (llm.system_prompt.custom)"
    elif sp.style == "rich":
        detail = "rich" + (f" + persona {sp.persona}" if sp.persona else "")
    else:
        detail = "minimal"
    return LoadStep("prompt", detail)


def context_step(cwd: Path) -> LoadStep:
    """The project context files (AGENTS.md, CLAUDE.md) injected."""
    entries = collect_agents_md(cwd)
    if entries:
        return LoadStep("context", _join_names([_rel(p, cwd) for p, _ in entries], cap=4))
    return LoadStep("context", "no AGENTS.md/CLAUDE.md found", SKIP)


def skills_step(runtime: Runtime) -> LoadStep:
    """The loaded skills, by name."""
    names = [s.name for s in runtime.skills.list()]
    return LoadStep("skills", _join_names(names)) if names else LoadStep("skills", "none", SKIP)


def pierre_step(config: Config) -> LoadStep:
    """The post-task reviewer, when on."""
    if config.pierre.enabled:
        return LoadStep("pierre", f"reviewing with {config.pierre.model or config.llm.model}")
    return LoadStep("pierre", "off", SKIP)


def build_load_report(
    *,
    config: Config,
    loaded: LoadedConfig,
    runtime: Runtime,
    session: Session,
    store: SessionStore,
    cwd: Path,
    resumed: bool,
    provider_spec: ProviderSpec,
    key_source: str,
    read_only: bool = False,
    models_origin: str | None = None,
    models_count: int = 0,
    mcp_servers: list[ServerStatus] | None = None,
) -> list[LoadStep]:
    """Collect the per-subsystem lines describing what this session loaded."""
    from lecode.memory import memory_root  # deferred: pulls in the store layer
    from lecode.memory.store import resolve_project_root

    steps: list[LoadStep] = []

    steps.append(session_step(session, store, resumed=resumed))
    steps.append(config_step(loaded, cwd))
    steps.append(provider_step(config, provider_spec, key_source))
    models = models_step(models_origin, models_count)
    if models is not None:
        steps.append(models)

    steps.append(prompt_step(config))
    steps.append(context_step(cwd))
    steps.append(skills_step(runtime))

    # agents (built-ins are always present; highlight user-defined ones)
    builtin = ("build", "plan", "explore")
    user_agents = [a.name for a in runtime.agents.visible() if a.name not in builtin]
    primaries = ", ".join(a.name for a in runtime.agents.primaries())
    detail = f"primaries: {primaries}"
    if user_agents:
        detail += f" · custom: {_join_names(user_agents)}"
    steps.append(LoadStep("agents", detail))

    # memory
    if config.memory.enabled:
        memory_file = (
            memory_root(runtime.ctx.project_root or resolve_project_root(cwd)) / "MEMORY.md"
        )
        if memory_file.is_file():
            size = memory_file.stat().st_size
            steps.append(LoadStep("memory", f"long-term {size / 1024:.1f} KB injected"))
        else:
            steps.append(LoadStep("memory", "enabled, empty", SKIP))
    else:
        steps.append(LoadStep("memory", "disabled", SKIP))

    # tools
    names = runtime.registry.names()
    detail = f"{len(names)} tools"
    if runtime.ctx.auto_approve:
        detail += " · auto-approved"
    steps.append(LoadStep("tools", detail))

    # permissions
    mode = runtime.ctx.permission_checker.mode
    detail = f"mode {mode}" + (" · --safe" if read_only else "")
    rules = config.permissions.rules
    if rules.allow or rules.ask or rules.deny:
        detail += " · custom rules"
    steps.append(LoadStep("permissions", detail))

    # hooks
    if config.hooks:
        detail = ", ".join(f"{event}({len(cmds)})" for event, cmds in sorted(config.hooks.items()))
        steps.append(LoadStep("hooks", detail))
    else:
        steps.append(LoadStep("hooks", "none configured", SKIP))

    steps.append(pierre_step(config))

    # lsp
    lsp_off = lsp_off_reason(config, read_only=read_only)
    steps.append(
        LoadStep("lsp", "enabled" if lsp_off is None else lsp_off, OK if lsp_off is None else SKIP)
    )

    steps.append(mcp_step(config, mcp_servers))
    return steps


def _byline_text(theme: Theme) -> Text:
    """The ``by Kalvad`` link."""
    line = Text()
    line.append("by ", style=theme.muted)
    line.append("Kalvad", style=f"bold {theme.accent} link https://kalvad.com")
    return line


def print_banner(console: Console, theme: Theme) -> None:
    """The ASCII-art banner + byline, printed immediately at startup."""
    console.print(_gradient_text(_BANNER, _gradient_stops(theme)), justify="center")
    console.print(_byline_text(theme), justify="center")
    console.print()


def format_step(step: LoadStep, theme: Theme, width: int = LABEL_WIDTH) -> Text:
    """One loading line: mark, padded label, detail (multi-line indented)."""
    mark_style = {
        OK: theme.success,
        WARN: theme.warning,
        SKIP: theme.muted,
        PENDING: theme.muted,
    }[step.status]
    body = Text()
    body.append(f" {_MARKS[step.status]} ", style=mark_style)
    body.append(step.label.ljust(width), style=theme.accent)
    body.append("  ")
    lines = step.detail.split("\n")
    body.append(lines[0], style=theme.muted if step.status in (SKIP, PENDING) else theme.text)
    for extra in lines[1:]:
        body.append("\n" + " " * (width + 4))
        body.append(extra, style=theme.text)
    return body


def print_step(console: Console, theme: Theme, step: LoadStep) -> None:
    """Print one progressive loading line."""
    console.print(format_step(step, theme))


class LoadingProgress:
    """Startup screen: banner first, warnings as they happen, then one
    ``ready`` line. Informational only: nothing here may raise into startup."""

    def __init__(self, console: Console, theme: Theme | None = None) -> None:
        from lecode.tui.themes import THEME

        self._console = console
        self._theme = theme or THEME
        self._steps: list[LoadStep] = []

    def banner(self) -> None:
        """Print the ASCII art immediately."""
        try:
            print_banner(self._console, self._theme)
        except Exception:
            logging.getLogger(__name__).debug("loading banner failed", exc_info=True)

    def step(self, step: LoadStep | None) -> None:
        """Record one finished step; a warning prints at once (``None`` = nothing)."""
        if step is None:
            return
        self._steps.append(step)
        if step.status == WARN:
            self._print(step)

    def finish(self) -> None:
        """Print the one ``ready`` line: session, tools, and where the details are."""
        details = [s.detail.split("\n")[0] for s in self._steps if s.label in ("session", "tools")]
        self._print(LoadStep("ready", " · ".join([*details, "/doctor for details"])))

    def _print(self, step: LoadStep) -> None:
        try:
            print_step(self._console, self._theme, step)
        except Exception:
            logging.getLogger(__name__).debug("loading step failed", exc_info=True)


def render_loading_screen(
    console: Console,
    theme: Theme,
    *,
    session_name: str,
    steps: list[LoadStep],
    cwd: Path,
) -> None:
    """Render the banner and the loading panel: one status line per subsystem."""
    print_banner(console, theme)
    body = Text()
    width = max(len(s.label) for s in steps)
    for i, step in enumerate(steps):
        if i:
            body.append("\n")
        body.append_text(format_step(step, theme, width))
    panel = Panel(
        body,
        title=f"[{theme.accent}]lecode[/{theme.accent}] · {session_name}",
        subtitle=f"[{theme.muted}]{cwd}[/{theme.muted}]",
        border_style=theme.muted,
        padding=(0, 1),
    )
    console.print(panel)


def show_loading_screen(
    *,
    config: Config,
    loaded: LoadedConfig,
    runtime: Runtime,
    session: Session,
    store: SessionStore,
    cwd: Path,
    resumed: bool,
    provider_spec: ProviderSpec,
    key_source: str,
    console: Console,
    read_only: bool = False,
    models_origin: str | None = None,
    models_count: int = 0,
    mcp_servers: list[ServerStatus] | None = None,
) -> None:
    """Build the report and print it. Never raises into startup."""
    from lecode.tui.themes import THEME

    try:
        steps = build_load_report(
            config=config,
            loaded=loaded,
            runtime=runtime,
            session=session,
            store=store,
            cwd=cwd,
            resumed=resumed,
            provider_spec=provider_spec,
            key_source=key_source,
            read_only=read_only,
            models_origin=models_origin,
            models_count=models_count,
            mcp_servers=mcp_servers,
        )
        render_loading_screen(console, THEME, session_name=session.meta.name, steps=steps, cwd=cwd)
    except Exception:
        # The loading screen is informational; it must never break startup.
        import logging

        logging.getLogger(__name__).debug("loading screen failed", exc_info=True)
