# Configuration reference

lecode reads TOML config only (`config.toml`):

- **Global**: `~/.config/lecode/config.toml` (the directory is overridable
  with the `LECODE_CONFIG_DIR` env var). Auto-created with commented defaults
  on first run.
- **Project**: `.lecode/config.toml`, found by walking from the cwd up to
  the git root. Deep-merged over the global config: dicts merge recursively,
  scalars and lists replace, except [`[tools]`](#tools), which a project can
  only narrow. `--no-project-config` or
  `LECODE_NO_PROJECT_CONFIG=1` skips it, together with project agents,
  skills and prompts (see [Untrusted repositories](cli.md#untrusted-repositories)).
- **CLI flags** apply on top of both (`--model`, `--thinking`, `--header`, `--provider`, `--base-url`,
  `--api-key`, …).

Unknown keys produce startup warnings. `schema_version = 1` is the current
on-disk schema; older files are migrated forward automatically.

The API key resolution chain is: `--api-key` > provider env var
(`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `[custom_providers.*].api_key_env`)
> `[llm].api_key` in the config file. If you store the key in the file, keep
it owner-only (`chmod 600`); `lecode --setup` does that for you.

`--thinking auto|none|minimal|low|medium|high|xhigh|max` overrides reasoning effort for one run in
interactive (including resume), headless, loop, and chain modes. `auto`
uses the model's own default from the live catalog, and sends nothing when the
catalog has none. `none` turns thinking off for models that allow it; for
models that always think, or that the catalog does not describe, the field is
left out. Other levels are sent as given, even if the catalog does not list
them for the model.

Repeat `--header 'Name: value'` to supply HTTP headers for that run's chat and
catalog requests, for example
`lecode -p 'Review this code' --thinking high --header 'X-Team: infra'`.
Names are case-insensitive: CLI headers override
provider headers and the last flag with the same name wins. A resolved API key
still takes precedence over an explicit Authorization header. `--auth-policy none`
suppresses generated API-key auth but permits explicit Authorization;
`required` still requires an API key. Values may contain colons or be empty;
surrounding spaces and tabs are trimmed. Invalid names, control characters
(except tabs in values), and non-ASCII values are rejected without echoing the
header value. Run headers are never written to config or session files.

## `[llm]`

| field | default | meaning |
|---|---|---|
| `provider` | `"openrouter"` | `openrouter` or a `[custom_providers]` name |
| `model` | `"deepseek/deepseek-v4-flash"` | default model id |
| `api_key` | unset | provider key (env vars preferred) |
| `base_url` | unset | override the provider's endpoint |
| `thinking` | `"auto"` | `auto` (the model's default) \| `none` \| `minimal` \| `low` \| `medium` \| `high` \| `xhigh` \| `max` |
| `connect_timeout_s` | `10.0` | HTTP connect timeout |
| `read_timeout_s` | `300.0` | HTTP read (streaming) timeout |
| `auth_policy` | `"auto"` | `auto` \| `required` \| `none` — fail when no key found |
| `tls_verify` | `true` | set `false` for self-signed endpoints |

The model catalog is fetched live from the provider's `/models` endpoint at
startup (context windows, pricing, modalities). When the fetch fails the
catalog is empty — models lose pricing/modality annotations and costs report
as unknown until the provider reports usage — and nothing is cached on disk. Plain
OpenAI-shaped `/models` responses (id only) get a 128k
default context window and unknown pricing. Missing or invalid prices are
distinct from explicit zero prices. Headless `--max-cost` rejects unknown
prices before admitting any request for that model.

### Prompt caching

Most models cache repeated prompts on their own. Claude does so only when the
request asks for it, so lecode sends a top-level
`cache_control: {"type": "ephemeral"}` (5-minute lifetime) with every
conversation request for a Claude model, workers and subagents included.
It goes to OpenRouter, and to any other endpoint whose `/models` prices the
model in OpenRouter's format (`prompt`, `completion` and `input_cache_write`).
Other endpoints never see the field,
because some reject fields they do not know. One-off calls such as compaction
summaries and session titles are not cached.

A cache hit needs the start of the request to be unchanged. Writing to memory,
editing `AGENTS.md` or activating a deferred MCP tool changes it, so the next
request writes the cache again at the higher cache-write price; later requests
hit it as before.

When the provider does not report a cost, cached tokens are priced with the
catalog's cache read and write prices, or at the normal input price when the
catalog lists none. The headless summary and `/status` show the cached share.

### `[llm.system_prompt]`

| field | default | meaning |
|---|---|---|
| `style` | `"minimal"` | `minimal` \| `rich` base prompt |
| `custom` | unset | replaces the base prompt entirely |
| `persona` | unset | persona name (`prompts/personas/<name>.md`) appended in rich style |

## `[compaction]`

| field | default | meaning |
|---|---|---|
| `enabled` | `true` | auto-compact when approaching the context window |
| `buffer_tokens` | `20000` | headroom kept below the window |
| `mid_turn_threshold` | unset | absolute token count that triggers compaction on tool-loop rounds after the first (instead of window − buffer) |

If compaction cannot make a request fit safely, the run pauses. The unused
`on_overflow` option was removed; existing occurrences are ignored.

## `[agent]`

| field | default | meaning |
|---|---|---|
| `max_turns` | `500` | hard turn budget per prompt |
| `context_window` | `200000` | assumed model window for compaction |
| `turn_cooldown_ms` | `0` | sleep between turns |
| `tool_idle_timeout_s` | `300` | abort a turn after this much provider silence |
| `subagent_model` | unset | model for subagents (`/model-subagent`); inherits main |

## `[tools]`

| field | default | meaning |
|---|---|---|
| `enabled` | `{}` | per-tool on/off, e.g. `enabled = { bash = false }` |
| `allowlist` | `[]` | when non-empty, only these tools are registered |

A tool that is off is never registered, so the model does not see it and cannot
call it. This covers every tool, including MCP tools (`mcp:<server>:<tool>`),
subagents and workers. Names must match exactly. `enabled = { x = false }` wins
over `allowlist`, and `--allowed-tools` narrows further. MCP tools hidden behind
`tool_search` need `tool_search` in the `allowlist` too.

A project config can turn more tools off but cannot turn on one that the global
config turned off: lecode warns and keeps it off. When both set an `allowlist`,
only tools in both are registered.

Turning off `write` and `edit` does not make a session read-only while `bash` is
on. Use `--safe` for that.

## `[worktree]`

| field | default | meaning |
|---|---|---|
| `validation` | `[]` | ordered list of validation commands run in the worker checkout before integration |

```toml
[worktree]
validation = ["uv run ruff check", "uv run python -m pytest"]
```

Lists replace inherited lists, so a project can explicitly set `validation = []`.
**Empty means an explicit human gate**, not automatic approval or successful
validation. Integrating without checks requires a human decision for that operation,
passed as `allow_unvalidated=True`. Tool auto-approval never supplies that decision.
Blank commands are rejected. Configuring checks does not grant permission to run them.

### Worker lifecycle integration API

These `WorktreeManager` primitives are for the worker/tool caller to wire at an
idle boundary, after stopping or joining the worker:

- `await reconcile(name, *, recreate=False) -> WorktreeInspection` verifies the
  checkout against its sidecar and its pinned immediate parent. It merges the
  parent's latest committed HEAD into a clean worker for follow-up work. Dirty
  or in-progress work is returned unchanged. A conflicting merge raises
  `WorktreeError` and remains visible in the worker. It never resets or rebases.
  Missing checkouts raise a clean error unless `recreate=True` was explicitly
  requested. Recreation uses the surviving worker branch, or the recorded base
  commit if the branch is gone, then merges current parent progress.
  **Missing uncommitted content cannot be recovered.**
- `await integrate(name, *, reviewed_head, validation, validation_runner,
  allow_unvalidated=False) -> MergeResult` requires the parent model to review
  the actual diff against the pinned destination and approve the exact full
  commit hash. The mechanical gate cannot judge whether that review was honest.
  `ValidationRunner` is `Callable[[str, Path], Awaitable[ProcResult]]`, using
  `lecode.extras.proc.ProcResult`. The caller must dispatch every command through
  `ToolRegistry` and map denials/failures to nonzero results. There is no built-in
  shell runner. If merging destination progress changes the candidate HEAD,
  integration stops with `WorktreeError` requiring a fresh diff review and hash.
  Checks validate that exact candidate. Changed HEADs, dirty checkouts, in-progress
  Git operations, and replaced or switched destinations prevent integration.
  Only a fast-forward of the pinned parent is performed. No push occurs.
- `await cleanup_worker(name, *, discard=False) -> WorktreeInfo` proves that the
  clean worker's **current** HEAD is an ancestor of its current pinned destination,
  then removes the checkout and uses safe branch deletion (`-d`). Extra commits
  after integration prevent cleanup. Only explicit human `discard=True` permits
  deleting dirty or unmerged work and force-deleting its branch. Checkout identity
  checks still apply. Sidecars and session data are retained.

These operations serialize by canonical common Git directory and destination
branch using a cancellable, nonblocking `flock`. Lock sidecars are never unlinked.
The caller must also keep workers idle and prevent concurrent tool writes to the
worker or parent during the operation. Destination path, repository identity and
branch are pinned; the helper never silently switches branches. A nested worker
integrates into its immediate parent, not directly into the repository's main branch.

## `[ui]`

| field | default | meaning |
|---|---|---|
| `collapse_thinking` | `true` | collapse reasoning blocks in the feed |
| `show_welcome` | `true` | show the welcome cheat-sheet on startup |
| `hidden_models` | `[]` | model ids hidden from `/models` |
| `no_color` | `false` | disable colored output |

The theme is fixed: one dark, Kalvad-purple palette ("kalvad"). There is no
theme selection, no theme files, and no color overrides.

## `[permissions]`

`mode` is one of `yolo` (default; everything allowed) or `readonly` (read-class
tools allowed, everything else denied). Legacy mode values (`standard`,
`restrictive`, `planwrite`, `guarded`) still load but are coerced to `yolo`
with a deprecation warning. Rules live under `[permissions.rules]` as
`allow` / `ask` / `deny` tables mapping tool names to pattern lists:

```toml
[permissions]
mode = "yolo"

[[permissions.rules.allow.bash]]
pattern = "git status"

[[permissions.rules.ask.write]]
pattern = "*.py"

[[permissions.rules.deny.bash]]
pattern = "rm -rf*"
kind = "glob"   # "glob" (default) or "regex"
```

Last match wins within a table; deny rules win over every allow rule, session
approval and mode (even `yolo`), and `ask` rules still prompt. Read-class tools (`read`, `index`, `grep`,
`find_files`, `list_dir`, `lsp_diagnostics`, `memory_read`, `memory_search`,
`task`, and Exa/context7/grep.app MCP tools) are the only tools allowed in
`readonly`. A 3rd identical consecutive call escalates Allow → Ask, the 4th
is denied (doom-loop guard).

### What deny rules guarantee

A matching deny always wins, but matching is done on text. It stops a model from
doing the plain thing you ruled out. It is not a sandbox.

- **`bash` rules** are matched against the whole command and against each simple
  command in it. `rm *` catches `cd . && rm -rf x`, `/bin/rm -rf x`,
  `FOO=1 rm x` and `echo $(rm x)`. The command line is parsed as bash, whatever
  your shell is.
- **`read` rules** also cover `grep` and `index` on that path, and files named in
  plain `cat`, `head`, `tail`, `less` and `more` commands.
- **`allow` and `ask` rules** match only the whole command, so
  `allow "git status"` does not approve `git status && rm -rf x`. A wildcard
  still spans separators: `allow "git *"` does approve it.

These get past a deny rule:

- commands run by another command: `sh -c`, `sudo`, `env`, `xargs`,
  `find -exec`, scripts, Python and other interpreters;
- variables, globs and another spelling of the same thing: `$CMD x`, `cat .e*`,
  `rm -r -f` against `rm -rf *`, `git -C . push` against `git push*`;
- any other way to a denied file: `sed`, `cp`, `cat < .env`, a `grep` over the
  directory that holds it, or `cat` after a `cd`, when the pattern needs the
  directory;
- rules that name a redirect, a variable assignment, `export` or `unset`, which
  match only the whole command;
- words written after a redirect (`cat 2>/dev/null .env`), and command lines the
  bash parser cannot read;
- another tool: a `write` rule does not cover `edit` or a `bash` redirect.

A project config replaces a global rule list for the same tool, as with any
other list. In a repository you do not trust, use `--no-project-config`. To keep
the model away from the shell, [turn `bash` off](#tools). For a real boundary,
run lecode in a container or as a user without access.

## `[notifications]`

Sound notifications (afplay/paplay/aplay, terminal bell fallback) and desktop
notifications (osascript on macOS, notify-send on Linux).

| field | default | meaning |
|---|---|---|
| `enabled` | `true` | master switch (`/notifications on\|off` toggles per session) |
| `volume` | `0.5` | 0.0–1.0 (afplay only) |
| `sound` | `true` | sound channel (player or bell) |
| `desktop` | `true` | desktop-notification channel |
| `on_finish` / `on_error` / `on_approval` | `true` | per-event toggles (both channels) |

## `[signals]`

Lifecycle status events as JSON datagrams over a Unix socket — for status
bars and tmux integration.

| field | default | meaning |
|---|---|---|
| `enabled` | `false` | emit `start` / `stop` / `git-conflict` events |
| `socket_path` | `<config_dir>/lecode.sock` | datagram destination |

Payload: `{"event", "session", "ts", …}`; failures are dropped silently.

## `[mcp]`

`[mcp.servers.<name>]` entries:

| field | default | meaning |
|---|---|---|
| `transport` | `"stdio"` | `stdio` \| `http` (streamable HTTP) \| `sse` (legacy) |
| `command` / `args` / `env` | — | stdio: argv and extra environment |
| `url` / `headers` | — | http/sse: endpoint and extra headers (static bearer tokens go here) |
| `auth` | — | http/sse: `"oauth"` enables the interactive OAuth 2.1 flow; credentials in `<config_dir>/mcp-auth/` (0600) |
| `timeout_s` | `30.0` | per-call timeout |
| `enabled` | `true` | disabled servers are skipped |

See [mcp.md](mcp.md).

## `[lsp]`

| field | default | meaning |
|---|---|---|
| `enabled` | `true` | spawn language servers, append diagnostics to write/edit |

Language servers stay off under `--safe` and `--no-project-config`, because a
server can run code from the repository it analyses.

`[lsp.servers.<lang>]` overrides the built-in registry (`command`,
`file_patterns`) or defines a new language. Diagnostics are fail-open: LSP
trouble never blocks the agent.

## `[memory]`

| field | default | meaning |
|---|---|---|
| `enabled` | `true` | persistent markdown memory + the four `memory_*` tools |
| `max_bytes` | `32768` | injection cap for `MEMORY.md` |

See [memory.md](memory.md).

## `[pierre]`

Post-task reviewer: after every completed task, a second model compares the
request with the result and gives feedback in the feed.

| field | default | meaning |
|---|---|---|
| `enabled` | `false` | review every finished task + `/pierre` |
| `model` | unset | reviewer model id; `/pierre on` requires one, different from the main model |

## `[hooks]`

Event name → list of shell commands:

```toml
[hooks]
PreToolUse = ["./ci/check-tool.sh"]
Stop = ["say done"]
```

Events: `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `PermissionRequest`,
`PermissionResult`, `UserPromptSubmit`, `Stop`, `SessionStart`, `SessionEnd`,
`SubagentStart`, `SubagentEnd`, `PreCompact`, `PostCompact`, `Interrupt`,
`Notification`. Hooks can only narrow permission verdicts; only `PreToolUse`
and `UserPromptSubmit` deny-verdicts are enforced. See [hooks.md](hooks.md).

## `[custom_providers]`

- `[custom_providers.<name>]` — extra OpenRouter-compatible providers:

```toml
[custom_providers.local]
base_url = "http://localhost:11434/v1"
api_key = "sk-..."              # optional
api_key_env = "LOCAL_API_KEY"   # optional
auth_policy = "none"            # auto | required | none
# headers = { X-Team = "infra" }
```

## `[telemetry]`

Opt-in Sentry error reporting + OpenTelemetry metrics. Requires the
`telemetry` extra (`uv tool install 'lecode[telemetry]'`); every failure mode
is fail-open (telemetry never breaks the agent).

| field | default | meaning |
|---|---|---|
| `enabled` | `false` | master switch |
| `sentry_dsn` | unset | Sentry (or GlitchTip) DSN for error reports |
| `otlp_endpoint` | unset | OTLP/HTTP base URL for metrics (e.g. `http://localhost:4318`) |
| `export_interval_s` | `60.0` | metric export interval |
| `service_name` | `"lecode"` | OTel `service.name` resource |
| `environment` | `"dev"` | Sentry/OTel environment tag |

Metrics: `lecode.turns`, `lecode.turn.duration_s`, `lecode.tokens.input`,
`lecode.tokens.output`, `lecode.cost_usd`, `lecode.tool_calls`,
`lecode.tool.duration_s` (all tagged by model / tool / stop reason). Sentry
receives provider and tool errors with `send_default_pii = false`.

## Diagnostic log

Set `LECODE_LOG_FILE=<path>` to append provider and MCP client diagnostics to
a file. It works in every mode, including `--acp`. Off by default.

It records each model request (model, tool names, `max_tokens`, thinking
level, message count), each failure (HTTP status and the full error body), and
MCP connections. Messages sent to the model and its answers are not logged.
API keys and URL query strings are redacted, but an error body can still quote
part of a prompt, so the file is set to mode `0600`. It is never rotated.
