"""Assembly of the agent runtime: permission checker, tool registry, prompt.

Pure wiring — no network here; the CLI builds the provider client itself.
Agents and skills (Phase 6) are discovered here too: the selected agent's
permission overlay is layered onto the checker and its prompt body is prepended
to the system prompt, ahead of the skills listing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from lecode.agent.prompts import system_prompt_sections
from lecode.agent.tools import ToolContext, ToolRegistry, core_tools
from lecode.config.loader import lsp_off_reason
from lecode.config.models import Config
from lecode.context.agents import AgentRegistry, load_agents
from lecode.context.skills import SkillRegistry, load_skills
from lecode.extras.background import BACKGROUND_EXTRA, BackgroundTaskManager
from lecode.hooks import HookDispatcher, apply_hooks, dispatcher_from_config
from lecode.memory import MemoryStore, memory_injection, memory_root, memory_tools
from lecode.memory.facts import FactStore
from lecode.memory.recall import RecallContext
from lecode.memory.store import migrate_legacy_memory, resolve_project_root
from lecode.permission import PermissionChecker, SessionPermissions

if TYPE_CHECKING:
    from lecode.providers.catalog import Catalog
    from lecode.session.storage import Session, SessionStore


@dataclass
class Runtime:
    """Everything the agent loop needs, minus the provider."""

    registry: ToolRegistry
    ctx: ToolContext
    system_prompt: str
    agents: AgentRegistry = field(default_factory=AgentRegistry)
    skills: SkillRegistry = field(default_factory=SkillRegistry)
    hooks: HookDispatcher | None = None
    warnings: list[str] = field(default_factory=list)
    #: Selected agent, kept so a refresh can re-render its prompt body.
    agent_name: str | None = None

    def close(self) -> None:
        """Close memory connections after callers have stopped in-flight work."""
        if self.ctx.session_store is not None:
            self.ctx.session_store.close()
        facts = self.ctx.extras.get("facts")
        if facts is not None:
            facts.close()


def refresh_system_prompt(runtime: Runtime) -> str:
    """Recompute the system prompt from live runtime context.

    Re-reads the AGENTS.md walk and the memory store (so writes from a previous
    turn become visible), re-renders the agent body and skills listing, then
    assigns the result to ``runtime.system_prompt`` and returns it.
    """
    runtime.system_prompt = "\n\n".join(text for _, text in runtime_prompt_sections(runtime))
    return runtime.system_prompt


def runtime_prompt_sections(runtime: Runtime) -> list[tuple[str, str]]:
    """The labeled parts :func:`refresh_system_prompt` joins, read fresh from disk."""
    extra_parts: list[str] = []
    agent = runtime.agents.get(runtime.agent_name) if runtime.agent_name else None
    if agent is not None and agent.body:
        extra_parts.append(agent.body)
    if runtime.ctx.config.llm.system_prompt.custom is None and "task" in runtime.registry.names():
        extra_parts.append(
            "Available subagents for task(agent=..., prompt=...):\n"
            + "\n".join(f"- {a.name}: {a.description}" for a in runtime.agents.subagents())
        )
    listing = runtime.skills.render_listing()
    if listing:
        extra_parts.append(listing)
    return system_prompt_sections(
        runtime.ctx.config,
        runtime.ctx.cwd,
        memory_text=memory_injection(
            runtime.ctx.config,
            runtime.ctx.project_root or resolve_project_root(runtime.ctx.cwd),
            recall=runtime.ctx.recall_context
            or (
                RecallContext(
                    runtime.ctx.session_store,
                    runtime.ctx.extras.get("facts"),
                    runtime.ctx.project_root or resolve_project_root(runtime.ctx.cwd),
                )
                if runtime.ctx.session_store is not None
                else None
            ),
        ),
        extra="\n\n".join(extra_parts) or None,
    )


def build_runtime(
    config: Config,
    cwd: Path,
    *,
    session: Session | None = None,
    store: SessionStore | None = None,
    auto_approve: bool = False,
    read_only: bool = False,
    allowed_tools: list[str] | None = None,
    agent_name: str | None = "build",
    agent_registry: AgentRegistry | None = None,
    skill_registry: SkillRegistry | None = None,
    catalog: Catalog | None = None,
    project_root: Path | None = None,
    scope: str | None = None,
    worker_manager: object | None = None,
) -> Runtime:
    """Build the permission checker, tool context, registry, and system prompt.

    ``read_only`` (``--safe``) makes the checker hard read-only: no allow
    rule, session grant, agent overlay or mode switch can widen it, and no
    language server starts, since one can run repository code.
    ``allowed_tools`` (``--allowed-tools``) limits the registry for its whole
    life, so tools registered later (MCP) are filtered too. ``[tools]`` limits
    it the same way, and a tool needs both to permit it.
    ``agent_name`` selects a custom agent: its overlay narrows the permission
    checker and its prompt body is prepended to the system prompt (before the
    skills listing). Unknown agent names are ignored (fail-open).
    ``catalog`` is the live model catalog (modality checks in tools); ``None``
    leaves tools with an empty, fail-open catalog.
    ``project_root`` overrides the resolved durable root; ``scope`` labels the
    transient checkout (defaults to its resolved cwd).
    """
    grants = store.load_grants(session) if session is not None and store is not None else None
    session_perms = SessionPermissions(grants)
    checker = PermissionChecker(
        config,
        session_perms=session_perms,
        mode="readonly" if read_only else None,
        cwd=cwd,
        read_only=read_only,
    )
    warnings: list[str] = []

    agents = agent_registry or load_agents(cwd)
    skills = skill_registry or load_skills(cwd)
    warnings.extend(agents.warnings)
    warnings.extend(skills.warnings)
    agent = agents.get(agent_name) if agent_name else None
    if agent is not None and agent.overlay is not None:
        checker = checker.for_agent(agent.overlay)

    effective_root = (
        Path(project_root).resolve() if project_root is not None else resolve_project_root(cwd)
    )
    ctx = ToolContext(
        cwd=Path(cwd),
        project_root=effective_root,
        scope=scope if scope is not None else str(Path(cwd).resolve()),
        config=config,
        permission_checker=checker,
        session=session,
        session_store=store,
        session_perms=session_perms,
        auto_approve=auto_approve,
        catalog=catalog,
    )

    tools = core_tools()
    # The task tool is always registered; it needs no configuration at all.
    from lecode.agent.tools import task as task_tool

    tools.append(task_tool.make_tool())
    if session is not None and store is not None:
        # Local: workers imports this module to build child runtimes.
        from lecode.agent.tools import workers as workers_tool
        from lecode.extras.workers import WORKER_EXTRA, WorkerManager

        ctx.extras[WORKER_EXTRA] = worker_manager or WorkerManager(
            config, cwd=Path(cwd), root_ctx=ctx, session=session, store=store
        )
        tools.append(workers_tool.make_tool())
    if config.memory.enabled:
        migrate_legacy_memory(cwd, effective_root)
        memory_store = MemoryStore(memory_root(effective_root), max_bytes=config.memory.max_bytes)
        ctx.extras["memory"] = memory_store
        ctx.extras["facts"] = FactStore(memory_store.root / "facts.sqlite3")
        if store is not None:
            store.bind_facts(effective_root, ctx.extras["facts"])
        tools += memory_tools()
    if lsp_off_reason(config, read_only=read_only) is None:
        from lecode.lsp.manager import LspManager
        from lecode.lsp.tool import LSP_EXTRA
        from lecode.lsp.tool import make_tool as lsp_tool

        ctx.extras[LSP_EXTRA] = LspManager(config, Path(cwd))
        tools.append(lsp_tool())
    registry = ToolRegistry(tools, allowed=allowed_tools, limits=config.tools)

    # Lifecycle hooks decorate every tool at build time (they can only narrow).
    hooks, hook_warnings = dispatcher_from_config(config, cwd, session=session)
    warnings.extend(hook_warnings)
    if hooks is not None:
        apply_hooks(registry, hooks)

    # Subagent seams for the task tool and direct @agent dispatch.
    ctx.extras["agents"] = agents
    ctx.extras["registry"] = registry
    ctx.extras["hooks"] = hooks
    # Background-task manager (bash/task run_in_background, tasks_* tools).
    ctx.extras[BACKGROUND_EXTRA] = BackgroundTaskManager(
        generation_reader=ctx.extras["facts"].generation if "facts" in ctx.extras else lambda: 0
    )

    runtime = Runtime(
        registry=registry,
        ctx=ctx,
        system_prompt="",
        agents=agents,
        skills=skills,
        hooks=hooks,
        warnings=warnings,
        agent_name=agent_name,
    )
    refresh_system_prompt(runtime)
    return runtime
