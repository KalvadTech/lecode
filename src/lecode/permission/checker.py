"""The permission checker: pure, synchronous, no I/O.

Root policy evaluates deny rules, explicit read-only enforcement, allow/ask
rules, session grants, then mode fallback. Overlay rules and fallback are
intersected with that result and every ancestor policy: Deny > Ask > Allow.
Path rules match the original target and normalized absolute/relative paths
in the executing checker's cwd, including when evaluating ancestor policy.
Deny rules also see each simple command of a bash command line, and ``read``
denies cover grep, index and plain ``cat``-like commands. Allow and ask rules
match only the whole target, so this can never widen what they grant.

Only the executing checker's doom tracker records the call: the 3rd identical
consecutive call turns Allow into Ask; the 4th+ is Deny. Agent views share a
tracker and grants; children have independent trackers and grant stores.

The seam for lifecycle hooks (Phase 7): hooks receive the returned
:class:`CheckResult` and may only narrow it (Allow → Ask/Deny, Ask → Deny),
never widen it.
"""

from __future__ import annotations

import os.path
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from lecode.config.models import Config, PermissionMode, PermissionRule, PermissionRuleSet
from lecode.permission.patterns import (
    canonical_args,
    is_read_equiv_mcp,
    rule_matches,
    target_of,
)
from lecode.permission.shell import plain_words, printed_files, simple_commands


class Decision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class CheckResult:
    decision: Decision
    reason: str
    matched_rule: PermissionRule | None = None


# -- interactive approval decisions (TUI ask prompt) ----------------------------


@dataclass(frozen=True)
class AllowOnce:
    """Approve this single call."""


@dataclass(frozen=True)
class AllowAlways:
    """Approve and grant ``pattern`` (glob over the target) for the session."""

    pattern: str


@dataclass(frozen=True)
class Deny:
    """Refuse the call."""


#: What an interactive approval callback returns.
ApprovalDecision = AllowOnce | AllowAlways | Deny


#: Tools that never modify anything.
READ_TOOLS = frozenset(
    {
        "read",
        "index",
        "grep",
        "find_files",
        "list_dir",
        "lsp_diagnostics",
        "tool_search",  # only searches/activates deferred MCP tools
        "memory_read",
        "memory_recall",
        "memory_list",
        "memory_search",
        "ask_user",  # only asks; never touches anything itself
        "task",  # dispatches a subagent; its own calls are gated individually
        "tasks_list",
        "tasks_output",
        "tasks_wait",
    }
)

#: Doom-loop thresholds (consecutive identical calls).
DOOM_ASK_AT = 3
DOOM_DENY_AT = 4


@dataclass(frozen=True)
class AgentOverlay:
    """Per-agent permission narrowing layered over the global config.

    ``mode`` replaces the overlay layer's fallback; ``extra_rules`` precede
    global rules within that layer; ``denied_tools`` always Deny. The result
    is capped by the base and ancestor policies, so overlays can only narrow.
    """

    mode: PermissionMode | None = None
    extra_rules: PermissionRuleSet = field(default_factory=PermissionRuleSet)
    denied_tools: tuple[str, ...] = ()


class SessionPermissions:
    """Session-scoped "allow always" grants: (tool, glob-pattern) pairs."""

    def __init__(self, grants: list[tuple[str, str]] | None = None) -> None:
        self.grants: list[tuple[str, str]] = list(grants or [])

    def grant(self, tool: str, pattern: str) -> None:
        self.grants.append((tool, pattern))

    def matching_grant(self, tool: str, target: str) -> str | None:
        """The first grant pattern matching this call, if any."""
        for granted_tool, pattern in self.grants:
            if granted_tool == tool and fnmatch_glob(pattern, target):
                return pattern
        return None


def fnmatch_glob(pattern: str, target: str) -> bool:
    return rule_matches(PermissionRule(pattern=pattern, kind="glob"), target)


@dataclass
class _DoomTracker:
    last_call: tuple[str, str] | None = None
    count: int = 0

    def record(self, tool_name: str, args: dict[str, Any]) -> int:
        call = (tool_name, canonical_args(args))
        if call == self.last_call:
            self.count += 1
        else:
            self.last_call = call
            self.count = 1
        return self.count


class PermissionChecker:
    """Evaluates tool calls against rules, grants, and the mode fallback."""

    def __init__(
        self,
        config: Config,
        session_perms: SessionPermissions | None = None,
        mode: PermissionMode | None = None,
        cwd: Path | None = None,
        _overlay: AgentOverlay | None = None,
        _doom: _DoomTracker | None = None,
        *,
        read_only: bool = False,
    ) -> None:
        self._config = config
        self._rules = config.permissions.rules
        self._mode: PermissionMode = mode or config.permissions.mode
        self._session = session_perms or SessionPermissions()
        self._cwd = Path(cwd) if cwd is not None else Path.cwd()
        self._overlay = _overlay
        self._doom = _doom or _DoomTracker()
        self._read_only = read_only
        self._parent: PermissionChecker | None = None

    @property
    def mode(self) -> PermissionMode:
        """The narrowest fallback mode in this policy's ancestry."""
        if (
            self._read_only
            or (self._overlay is not None and self._overlay.mode == "readonly")
            or (self._parent is not None and self._parent.mode == "readonly")
        ):
            return "readonly"
        return self._mode

    @property
    def read_only(self) -> bool:
        """Whether policy guarantees denial of non read-class tools.

        A readonly fallback with writable rule/grant exceptions is not a safe
        shared-checkout policy. Conservatively treat Ask as writable too.
        Action-dependent tools must be treated as writable without arguments.
        """
        if self._read_only or (self._parent is not None and self._parent.read_only):
            return True
        if self._mode != "readonly" and (self._overlay is None or self._overlay.mode != "readonly"):
            return False
        rules = [self._rules]
        if self._overlay is not None:
            rules.append(self._overlay.extra_rules)
        return not (
            any(
                entries and not self._is_read_class(tool)
                for ruleset in rules
                for table in (ruleset.allow, ruleset.ask)
                for tool, entries in table.items()
            )
            or any(not self._is_read_class(tool) for tool, _ in self._session.grants)
        )

    @property
    def hard_read_only(self) -> bool:
        """Whether this policy was built read-only: no rule, grant or mode switch can widen it.

        True for a ``--safe`` session and for a worker whose agent is read-only.
        """
        return self._read_only

    def set_mode(self, mode: PermissionMode) -> None:
        """Switch the fallback mode (``/permissions``); overlays still win."""
        self._mode = mode

    def allows_memory_learning(self) -> bool:
        """Background-free compaction learning never prompts or consumes tool doom counters."""
        if self.mode == "readonly" or self._read_only:
            return False
        return all(
            self._policy_decision(name, {}, ("",), {name: ("",)}).decision == Decision.ALLOW
            for name in ("memory_write", "memory_correct")
        )

    def for_cwd(self, cwd: Path) -> PermissionChecker:
        """This policy at another cwd (worktree enter/exit), with a fresh doom tracker.

        Grants, mode, overlay, ancestors and hard read-only all carry over.
        """
        moved = PermissionChecker(
            self._config, self._session, self._mode, cwd, self._overlay, read_only=self._read_only
        )
        moved._parent = self._parent
        return moved

    def for_agent(self, overlay: AgentOverlay, *, read_only: bool = False) -> PermissionChecker:
        """Narrow this policy for an agent, sharing session grants and doom tracking."""
        derived = self.for_child(overlay, session_perms=self._session, read_only=read_only)
        derived._doom = self._doom
        return derived

    def for_child(
        self,
        overlay: AgentOverlay | None = None,
        *,
        cwd: Path | None = None,
        session_perms: SessionPermissions | None = None,
        read_only: bool = False,
    ) -> PermissionChecker:
        """Derive an isolated child capped by every ancestor's full policy.

        Uses the supplied child grants (fresh empty grants by default) and a
        fresh doom tracker. Ancestor evaluation never records a parent call.
        """
        derived = PermissionChecker(
            self._config,
            session_perms,
            self._mode,
            self._cwd if cwd is None else cwd,
            overlay,
            read_only=self._read_only or read_only,
        )
        derived._parent = self
        return derived

    def check(
        self,
        tool_name: str,
        args: dict[str, Any],
        agent_overlay: AgentOverlay | None = None,
    ) -> CheckResult:
        """Decide Allow/Ask/Deny for one tool call. Pure; prompting is the TUI's job."""
        if agent_overlay is not None:
            return self.for_agent(agent_overlay).check(tool_name, args)
        target = target_of(tool_name, args)
        targets = (target,)
        if target and (
            tool_name in ("read", "write", "edit", "list_dir")
            or (tool_name in ("grep", "find_files") and args.get("path"))
        ):
            targets = self._path_forms(target)
        deny_targets = self._deny_targets(tool_name, args, targets)
        result = self._policy_decision(tool_name, args, targets, deny_targets)
        return self._apply_doom_loop(tool_name, args, result)

    def _path_forms(self, path: str) -> tuple[str, ...]:
        absolute = os.path.abspath(self._cwd / path)
        return (path, absolute, os.path.relpath(absolute, self._cwd))

    def _deny_targets(
        self, tool_name: str, args: dict[str, Any], targets: tuple[str, ...]
    ) -> dict[str, tuple[str, ...]]:
        """What deny rules match, per rule table.

        Wider than what allow and ask rules match: every simple command inside
        a bash command line, and the files ``grep``, ``index`` and plain
        ``cat``-like commands print, which count as reads.
        """
        if tool_name == "bash":
            commands = simple_commands(targets[0])
            plain = [plain_words(words) for words in commands]
            printed = [
                form
                for words in plain
                for path in printed_files(words)
                for form in (path, os.path.expanduser(path))
            ]
            return {
                "bash": (*targets, *(" ".join(words) for words in [*commands, *plain])),
                "read": tuple(form for path in printed for form in self._path_forms(path)),
            }
        if tool_name in ("grep", "index") and args.get("path"):
            return {tool_name: targets, "read": self._path_forms(str(args["path"]))}
        return {tool_name: targets}

    # -- pipeline steps ------------------------------------------------------

    def _policy_decision(
        self,
        tool_name: str,
        args: dict[str, Any],
        targets: tuple[str, ...],
        deny_targets: dict[str, tuple[str, ...]],
    ) -> CheckResult:
        """Intersect every policy layer without recording an ancestor call."""
        results = [self._base_decision(tool_name, args, targets, deny_targets, None)]
        if self._overlay is not None:
            results.append(
                self._base_decision(tool_name, args, targets, deny_targets, self._overlay)
            )
        if self._parent is not None:
            results.append(self._parent._policy_decision(tool_name, args, targets, deny_targets))
        priority = {Decision.ALLOW: 0, Decision.ASK: 1, Decision.DENY: 2}
        return max(results, key=lambda result: priority[result.decision])

    def _base_decision(
        self,
        tool_name: str,
        args: dict[str, Any],
        targets: tuple[str, ...],
        deny_targets: dict[str, tuple[str, ...]],
        overlay: AgentOverlay | None,
    ) -> CheckResult:
        # Deny rules win over every rule, grant and mode: global table + overlay extras.
        deny = self._deny_match(self._rules.deny, deny_targets)
        if overlay is not None:
            deny = self._deny_match(overlay.extra_rules.deny, deny_targets) or deny
        if deny is not None:
            return CheckResult(Decision.DENY, f"deny rule matched: {deny.pattern}", deny)

        # Overlay denied tools always deny.
        if overlay is not None and tool_name in overlay.denied_tools:
            return CheckResult(Decision.DENY, f"tool denied by agent overlay: {tool_name}")

        # Read-only checkers can never be widened by overlay rules, global
        # rules, session grants, or the mode fallback.
        if self._read_only and not self._is_read_class(tool_name, args):
            return CheckResult(Decision.DENY, f"read-only: {tool_name} is not a read-class tool")

        # Overlay extra allow/ask rules first (last match wins within them).
        if overlay is not None:
            extra = self._last_match_allow_ask(overlay.extra_rules, tool_name, targets)
            if extra is not None:
                return extra

        # Global rules: allow table walked first, then ask table; last match wins.
        matched = self._last_match_allow_ask(self._rules, tool_name, targets)
        if matched is not None:
            return matched

        # Session "allow always" grants (can never reach a deny: handled above).
        for target in targets:
            grant = self._session.matching_grant(tool_name, target)
            if grant is not None:
                return CheckResult(Decision.ALLOW, f"session grant: {grant}")

        # Mode fallback.
        mode = overlay.mode if overlay and overlay.mode else self._mode
        return self._mode_fallback(mode, tool_name, args)

    def _deny_match(
        self, table: dict[str, list[PermissionRule]], deny_targets: dict[str, tuple[str, ...]]
    ) -> PermissionRule | None:
        for tool_name, targets in deny_targets.items():
            match = self._last_match(table, tool_name, targets)
            if match is not None:
                return match
        return None

    def _last_match(
        self, table: dict[str, list[PermissionRule]], tool_name: str, targets: tuple[str, ...]
    ) -> PermissionRule | None:
        match = None
        for rule in table.get(tool_name, []):
            if any(rule_matches(rule, target) for target in targets):
                match = rule
        return match

    def _last_match_allow_ask(
        self, rules: PermissionRuleSet, tool_name: str, targets: tuple[str, ...]
    ) -> CheckResult | None:
        result: CheckResult | None = None
        for rule in rules.allow.get(tool_name, []):
            if any(rule_matches(rule, target) for target in targets):
                result = CheckResult(Decision.ALLOW, f"allow rule matched: {rule.pattern}", rule)
        for rule in rules.ask.get(tool_name, []):
            if any(rule_matches(rule, target) for target in targets):
                result = CheckResult(Decision.ASK, f"ask rule matched: {rule.pattern}", rule)
        return result

    def _apply_doom_loop(
        self, tool_name: str, args: dict[str, Any], result: CheckResult
    ) -> CheckResult:
        count = self._doom.record(tool_name, args)
        if count >= DOOM_DENY_AT:
            return CheckResult(
                Decision.DENY,
                f"doom loop: same call made {count} times with identical arguments",
            )
        if count >= DOOM_ASK_AT and result.decision == Decision.ALLOW:
            return CheckResult(
                Decision.ASK,
                f"doom loop: same call made {count} times with identical arguments",
            )
        return result

    # -- mode fallback ---------------------------------------------------------

    def _is_read_class(self, tool_name: str, args: dict[str, Any] | None = None) -> bool:
        if tool_name == "workers":
            # Control-plane replies cannot widen descendant permissions. Without
            # an action, capability inference must still account for mutations.
            action = args.get("action") if args is not None else None
            return isinstance(action, str) and action in {
                "list",
                "question",
                "send",
                "inspect",
                "review",
            }
        return tool_name in READ_TOOLS or is_read_equiv_mcp(tool_name)

    def _mode_fallback(
        self, mode: PermissionMode, tool_name: str, args: dict[str, Any]
    ) -> CheckResult:
        reason = f"mode: {mode}"
        if mode == "yolo":
            return CheckResult(Decision.ALLOW, reason)
        # readonly: read-class tools are allowed, everything else is denied.
        decision = Decision.ALLOW if self._is_read_class(tool_name, args) else Decision.DENY
        return CheckResult(decision, reason)
