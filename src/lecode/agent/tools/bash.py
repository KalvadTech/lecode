"""The ``bash`` tool: shell commands with timeouts and truncation.

Commands are first passed through ``rtk rewrite``, which swaps supported
commands for their token-optimized rtk proxies (``git status`` → ``rtk git
status``); the original command runs unchanged when rtk has no equivalent
(fail-open). Runs via the user's shell (``$SHELL``, falling back to
``/bin/sh``) with ``-c``, stderr merged into stdout. Output
over the cap is truncated head/tail and the full text is saved to
``<config_dir>/overflow/<uuid>.log`` with a pointer line.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from lecode.agent.tools.base import Tool, ToolContext, ToolResult
from lecode.extras.proc import ProcResult
from lecode.extras.rtk import rewrite_command
from lecode.extras.shell import user_shell

DEFAULT_TIMEOUT_S = 120.0
MAX_TIMEOUT_S = 600.0
MAX_OUTPUT_BYTES = 60_000


def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the process *group* — shell children must not survive."""
    import os
    import signal

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError, PermissionError, OSError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()


async def _run_shell(
    command: str,
    cwd: Path,
    timeout: float,
    idle_timeout: float,
    max_bytes: int,
    *,
    shell: str | None = None,
    on_chunk: Callable[[bytes], object] | None = None,
    proc_slot: dict[str, Any] | None = None,
) -> tuple[bytes, int, bool, bool, bool]:
    """Run a shell command; see the return tuple described below.

    ``shell`` overrides the executable; the default is the user's shell
    (:func:`lecode.extras.shell.user_shell`). ``on_chunk`` (background tasks)
    receives each chunk as it arrives; the retained buffer is then capped at
    ``max_bytes`` (the tail), since the caller streams the full output
    elsewhere. ``proc_slot`` receives the spawned process under ``"proc"`` so
    the caller can signal it.

    Returns ``(output, exit_code, timed_out, idle_killed, interrupted)``;
    on cancellation the partial output is returned instead of raising.
    """
    proc = await asyncio.create_subprocess_exec(
        shell or user_shell(),
        "-c",
        command,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,  # own process group so _kill_tree works
    )
    if proc_slot is not None:
        proc_slot["proc"] = proc
    stdout = proc.stdout
    assert stdout is not None
    buffer = bytearray()
    deadline = time.monotonic() + timeout
    idle_deadline = time.monotonic() + idle_timeout
    timed_out = idle_killed = aborted = interrupted = False

    try:
        while True:
            wait = min(deadline, idle_deadline) - time.monotonic()
            if wait <= 0:
                timed_out = time.monotonic() >= deadline
                idle_killed = not timed_out
                break
            try:
                chunk = await asyncio.wait_for(stdout.read(65536), timeout=wait)
            except TimeoutError:
                timed_out = time.monotonic() >= deadline
                idle_killed = not timed_out
                break
            if not chunk:  # EOF: process exited and pipes drained
                break
            buffer += chunk
            if on_chunk is not None:
                on_chunk(chunk)
                if len(buffer) > max_bytes:
                    del buffer[: len(buffer) - max_bytes]
            idle_deadline = time.monotonic() + idle_timeout
    except asyncio.CancelledError:
        # User interrupt: keep whatever was printed so far (partial result).
        interrupted = True
    except BaseException:
        aborted = True
        raise
    finally:
        if aborted or interrupted or timed_out or idle_killed:
            _kill_tree(proc)
            with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                async with asyncio.timeout(5.0):
                    # wait() can wait on pipes held by children missed during a fork.
                    while proc.returncode is None:
                        await asyncio.sleep(0.01)
                    # Catch children spawned while the first signal killed the shell.
                    _kill_tree(proc)
                    while await stdout.read(65536):
                        pass
                    await proc.wait()

    with contextlib.suppress(TimeoutError, asyncio.CancelledError):
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    exit_code = proc.returncode if proc.returncode is not None else -1
    return bytes(buffer), exit_code, timed_out, idle_killed, interrupted


def _save_overflow(output: IO[bytes]) -> tuple[Path, str, str]:
    from lecode.config.loader import config_dir

    overflow_dir = config_dir() / "overflow"
    overflow_dir.mkdir(parents=True, exist_ok=True)
    path = overflow_dir / f"{uuid.uuid4().hex}.log"
    head = tail = ""
    half = MAX_OUTPUT_BYTES // 2
    chunks = iter(lambda: output.read(65536), b"")
    with path.open("w", encoding="utf-8") as destination:
        for text in codecs.iterdecode(chunks, "utf-8", errors="replace"):
            destination.write(text)
            head += text[: half - len(head)]
            tail = (tail + text)[-half:]
    return path, head, tail


class BashTool(Tool):
    def __init__(self, *, shell: str | None = None) -> None:
        self._shell = shell or user_shell()
        super().__init__(
            name="bash",
            description=(
                f"Run a shell command ({self._shell} -c). Supported commands are "
                "rewritten to token-optimized rtk proxies when available; "
                "output is truncated head/tail (full output saved to a file)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {
                        "type": "number",
                        "description": (
                            f"Seconds (default {DEFAULT_TIMEOUT_S}, max {MAX_TIMEOUT_S})"
                        ),
                    },
                    "idle_timeout": {
                        "type": "number",
                        "description": "Kill after this many seconds without output",
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": (
                            "Run detached and return a task id immediately; "
                            "track with the tasks_* tools"
                        ),
                    },
                },
                "required": ["command"],
            },
        )

    async def run(self, args: dict, ctx: ToolContext) -> ToolResult:
        command = str(args["command"])
        timeout = min(MAX_TIMEOUT_S, float(args.get("timeout") or DEFAULT_TIMEOUT_S))
        idle = float(args.get("idle_timeout") or ctx.config.agent.tool_idle_timeout_s)

        command = await rewrite_command(command)
        if args.get("run_in_background"):
            from lecode.extras.background import (
                BACKGROUND_EXTRA,
                BackgroundError,
                start_shell_task,
            )

            manager = ctx.extras.get(BACKGROUND_EXTRA)
            if manager is None:
                return ToolResult(
                    "error: background tasks are unavailable in this context", is_error=True
                )
            try:
                record = start_shell_task(
                    manager,
                    command,
                    ctx.cwd,
                    timeout,
                    idle,
                    memory_generation=ctx.memory_generation,
                )
            except BackgroundError as e:
                return ToolResult(f"error: {e}", is_error=True)
            return ToolResult(f"background task {record.id} started: {command}")
        try:
            with tempfile.SpooledTemporaryFile(max_size=MAX_OUTPUT_BYTES) as output:
                _, exit_code, timed_out, idle_killed, interrupted = await _run_shell(
                    command,
                    ctx.cwd,
                    timeout,
                    idle,
                    MAX_OUTPUT_BYTES,
                    shell=self._shell,
                    on_chunk=output.write,
                )
                truncated = output.tell() > MAX_OUTPUT_BYTES
                output.seek(0)
                if truncated:
                    full_path, head, tail = _save_overflow(output)
                    text = (
                        head
                        + f"\n… [output truncated; full output saved to {full_path}] …\n"
                        + tail
                    )
                else:
                    text = output.read().decode("utf-8", errors="replace")
        except OSError as e:
            return ToolResult(f"error: {e}", is_error=True)

        notes: list[str] = []
        if interrupted:
            notes.append("interrupted, partial output")
        if timed_out:
            notes.append(f"timed out after {timeout}s")
        if idle_killed:
            notes.append(f"killed: no output for {idle}s")
        if exit_code != 0 and not interrupted:
            notes.append(f"exit code {exit_code}")
        suffix = f"\n[{'; '.join(notes)}]" if notes else ""
        return ToolResult(
            (text.rstrip("\n") or "(no output)") + suffix,
            is_error=interrupted or timed_out or idle_killed or exit_code != 0,
            metadata={
                "proc_result": ProcResult(
                    exit_code=exit_code,
                    stdout=text,
                    stderr="",  # The shell merges stderr into stdout.
                    timed_out=timed_out or idle_killed,
                    truncated=truncated,
                )
            },
        )


def make_tool() -> Tool:
    return BashTool()
