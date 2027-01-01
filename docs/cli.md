# CLI reference

Headless, loop, and chain modes: exit codes, error classification, retries,
spend and time limits, and machine-readable output.

```sh
lecode -p "write a haiku about this repo"     # one prompt, then exit
lecode -p "review this repo" --max-cost 1 --timeout 120
git diff | lecode -p "review this diff"       # a bare -p reads stdin
lecode --loop plan.md --loop-cmd "make test"  # iterate until the plan is done
lecode --chain "redesign the parser"          # brainstorm→plan→code→review
lecode -p "review this repo" --output-format json
```

The final answer goes to stdout; a `tokens: <in> in / <out> out · cost:
$X.XXXX` summary goes to stderr, so scripts can pipe the answer cleanly.
Incomplete accounting uses `cost: known $X.XXXX`; this is only the known
portion of spending, not a complete total.

## `--name`

Interactive sessions start with a timestamp name and receive a generated title
from the first message. Use `--name NAME` to choose the name instead. Bare
`/new` follows the same automatic naming flow; `/new NAME` and `/rename NAME`
set an explicit name.

`--name` cannot be combined with `--prompt`, `--loop`, `--chain`, `--acp`,
`--resume`, or `--continue`.

## `--skill`

For single-prompt headless runs, `--skill NAME` injects the full skill body
before the prompt. Repeat it to load multiple skills in order; repeated names
are loaded once. Skills come from the usual project and global directories,
and `register_cmd` is not required. Unknown names fail with exit code `2`
before creating a session or calling the model.

```sh
lecode -p "Extract text from report.pdf" --skill pdf
lecode -p "Review this change" --skill project-conventions --skill review
```

The option requires `--prompt`; it does not apply to interactive, loop, or
chain mode.

## Exit codes

Headless, loop, and chain modes use these exit codes:

| Code | Meaning |
|------|---------|
| `0` | Done |
| `1` | Generic error, including other HTTP failures |
| `2` | Startup error: missing dependencies or required credentials, bad flags, non-tty `--setup` |
| `3` | Max turns or max loop iterations |
| `4` | Provider authentication failure |
| `5` | Provider budget or credit exhaustion |
| `6` | Model/resource not found, including HTTP 404 (which can also mean an incorrect endpoint) |
| `7` | Provider rate limit, after retries are exhausted |
| `8` | Upstream, timeout, conflict, or transport failure |
| `9` | Unknown or malformed in-stream error |
| `10` | Context overflow |
| `11` | Cost limit or unknown spend (single prompt only) |
| `12` | Execution timeout (single prompt only) |

## Error classification and retries

HTTP and in-stream errors share classification. Recognized
`error.metadata.error_type` values take precedence over symbolic `error.code`
and `error.type`, followed by HTTP status (or a numeric in-stream code).
In-stream codes can be integers or three-digit ASCII strings. Recognized
symbolic codes are `authentication`, `invalid_api_key`, `payment_required`,
`insufficient_quota`, `credit_balance_exhausted`, `model_not_found`, `not_found`,
`rate_limit_exceeded`, `provider_overloaded`, `provider_unavailable`, `server`,
`server_error`, and `timeout`. Classification never guesses from message text.

Budget failures are not retried, including quota errors reported as HTTP 429.
Other retries use the numeric HTTP/in-stream status when supplied, retaining
the existing set: 408, 409, 429, 500, 502, 503, 504 and transport failures.
Symbolic-only in-stream errors use their corresponding status.
Unknown or malformed in-stream errors are not
retried. Interactive mode continues to display provider failures and stay open.

## `--max-cost`

For single-prompt headless runs, `--max-cost` accepts a positive USD threshold.
All model calls share it, including workers, subagents, compaction, learning,
reviews, and retries. Once accounted spending reaches it, no further model
requests start. Requests already in flight can exceed it. Unknown or invalid
model prices reject the request before execution, and missing or invalid usage
stops further requests. Explicit zero prices are valid for free models.

## `--timeout`

`--timeout` accepts positive seconds and covers active execution from MCP
connection through model calls, tools, and review. Synchronous startup and
resource cleanup are outside this deadline, so process exit can occur later.
Neither flag applies to interactive, loop, or chain mode.

## Untrusted repositories

A repository can configure lecode: `.lecode/config.toml` (permissions,
hooks, MCP servers, provider and endpoint settings), `.lecode/agents/`,
`.lecode/prompts/`, and `.agents/skills/`. When lecode runs on a repository
you do not control, such as a pull request under review or a CI checkout,
ignore all of it:

```sh
lecode -p "review this change" --no-project-config --safe --allowed-tools read,grep
LECODE_NO_PROJECT_CONFIG=1 lecode -p "review this change"   # same as the flag
```

- `--no-project-config` (or `LECODE_NO_PROJECT_CONFIG=1`) loads only the
  global config, global agents, global skills and the embedded prompts. The
  flag also sets the variable, so nested lecode processes inherit it.
  `AGENTS.md` and `CLAUDE.md` still enter the prompt as project context;
  they can steer the model but cannot change permissions, run hooks, start
  servers or choose the endpoint. No language server starts either, because
  a language server can run repository code (rust-analyzer runs build
  scripts and proc macros, pyright can start a workspace interpreter).
- `--safe` is hard read-only: no allow rule, session grant, agent or
  `/permissions` switch can widen it. It also starts no language server, for
  the same reason. It refuses the commands that write to the repository
  themselves: `--worktree`, `/worktree` (git worktree add), `/wt-merge`
  (git merge) and `/init` (writes `AGENTS.md`). It binds the agent, not
  you: a shell escape (`!cmd`) or `/export <path>` you type still runs.
  `--safe` alone still loads the repository's configuration, so pair it
  with `--no-project-config` on a repository you do not trust.
- `--allowed-tools` limits every tool, including MCP tools
  (`mcp:<server>:<tool>`) registered after their servers connect.

## `--output-format json`

`--output-format json` works with `--prompt`, `--loop`, and `--chain`.
It prints one JSON object on stdout with `final_text`, `stop_reason`, `turns`,
`input_tokens`, `output_tokens`, `cost_usd`, `model`, and `usage_incomplete`.
Progress and diagnostics go to stderr. Text output remains the default.

For loops and chains, `final_text` is the last iteration or phase's answer,
and `turns` counts completed main model calls across the run. Token and cost
totals include recorded worker and subagent usage, compaction, memory learning,
and review. `model` identifies the main configured model. Cost is in USD,
using provider-reported cost when available and catalog pricing otherwise,
including the catalog's prices for cached input. In text output the summary on
stderr says `cost: unknown` when no price is known, and `cost: at least $…`
when only part of the spend is.

Failures also emit JSON. Known partial usage is retained as a lower bound
with `usage_incomplete: true`; unavailable metrics are `null`. Stop reasons
include `startup_error`, `error`, `interrupted`, `blocked`, and the runner or
loop's existing reasons (`done`, `empty`, `max_turns`, `context_overflow`,
`max_iterations`, `cost_limit`, `timeout`). Help, version, and argument-parsing errors use normal CLI
output; JSON is unavailable for interactive, setup, and hooks-test modes.

## `--acp`

`lecode --acp` serves the [Agent Client Protocol](https://agentclientprotocol.com)
on stdio, so editors and web managers (Zed, Codeg, AgentPane, ...) can drive
lecode the same way they drive Claude Code or Codex. It accepts the model,
provider, `--safe`, `--allowed-tools`, and `--max-turns` (per prompt) flags;
it cannot be combined with
`--prompt`, `--loop`, or `--chain`.

Each ACP session is a normal lecode session in the same store, with the same
config, permissions, hooks, and MCP servers. Several sessions can run at once.
A session driven over ACP holds its lock, so `lecode -r` cannot attach to it
while it is open (and the reverse).

Supported: `session/new`, `session/load` (replays the history),
`session/list`, `session/prompt`, `session/cancel`, `session/close`,
`session/delete` (refused while another process holds the session), and
`session/set_mode` with the modes `yolo` and `readonly` (only `readonly` when
started with `--safe` or a read-only config). Text, reasoning, tool
calls (with diffs for `edit` and `write`), and `todo_write` plans stream as
session updates. Permission `ask` rules become `session/request_permission`;
"approve for this session" grants the call's target as the TUI's `a` key does.
`ask_user` questions are asked one by one through the same request, with a
"Skip" option.

Each session offers three config options: `mode` (the same modes as
`session/set_mode`), `model` (the catalog, minus `ui.hidden_models`) and
`thinking` (`auto` plus the levels the model supports; a model switch drops a
level the new model lacks back to `auto`). Clients that get config options
show the mode from the `mode` option, so every mode change (through either
method or `/mode`) sends a `config_option_update`. A pick applies to that
session only. A model pick is saved on the session, so
`session/load` (and `lecode -r`) brings it back, unless lecode was started with
`--model`.

After a session opens, lecode sends its commands: `/compact`, `/mode [yolo |
readonly]`, `/status`, and every installed skill. Skills are read again before
each prompt, so a skill the client installs shows up without a reconnect. A
prompt that starts with one of these names runs it (a skill sends its body plus
any arguments); any other text that starts with `/` goes to the model
unchanged. `/mode` sends a `current_mode_update`.

Image prompts are accepted when the model takes image input, and refused with a
message otherwise. A `usage_update` (context used, window size, session cost)
follows each turn; it comes from running totals, not from re-reading the
session. A new session gets a title from its first prompt, sent as a
`session_info_update`. Compaction, automatic or `/compact`, shows as a tool
call marked with `_meta.contextCompaction` (the convention codex-acp and
claude-agent-acp use), and each worker shows as a tool call (`worker-<id>`)
whose status and result follow the worker.

MCP servers the client sends in `session/new` or `session/load` (stdio, HTTP,
or SSE) are added to that session only, next to the configured ones. A
configured server with the same name wins. Their tools go through the same
permission checks. This is how Codeg's MCP companion reaches lecode.

Not supported yet: client file system and terminal methods, audio prompts,
and two methods the SDK still marks unstable: renaming a session from the
client (`session/set_title`) and forking (`session/fork`).
