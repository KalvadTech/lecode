"""rtk behavior replayed from output recorded with a real rtk binary.

CI only has a pass-through rtk shim, so these tests replay what rtk 1.4.0
printed: rewrite answers (with their exit codes) and compacted command
output. ``test_recording_matches_installed_rtk`` checks the recording
against a real rtk of the same version when one is installed.
"""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from lecode.agent.tools.bash import BashTool
from lecode.extras.rtk import rewrite_command

RECORDING = json.loads((Path(__file__).parent / "fixtures" / "rtk_1.4.0.json").read_text())

_FAKE_RTK = """\
import json, sys
recording = json.load(open({path!r}))
args = sys.argv[1:]
if args[:1] == ["rewrite"]:
    entry = recording["rewrite"].get(args[1], {{"stdout": "", "exit": 1}})
else:
    entry = recording["run"].get(" ".join(args), {{"stdout": "", "exit": 1}})
sys.stdout.write(entry["stdout"])
sys.exit(entry["exit"])
"""


@pytest.fixture
def fake_rtk(tmp_path: Path) -> Path:
    """A replaying ``rtk`` executable in its own directory."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "rtk"
    fixture = Path(__file__).parent / "fixtures" / "rtk_1.4.0.json"
    body = _FAKE_RTK.format(path=str(fixture))
    script.write_text(f"#!{sys.executable}\n{body}")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


@pytest.mark.parametrize("command", sorted(RECORDING["rewrite"]))
async def test_recorded_rewrites(fake_rtk: Path, command: str):
    expected = RECORDING["rewrite"][command]["stdout"] or command
    assert await rewrite_command(command, rtk_path=str(fake_rtk)) == expected


async def test_bash_tool_runs_rewritten_command(fake_rtk: Path, tool_ctx, monkeypatch):
    monkeypatch.setenv("PATH", f"{fake_rtk.parent}:/usr/bin:/bin")
    result = await BashTool(shell="/bin/sh").run({"command": "git status"}, tool_ctx)
    assert not result.is_error
    assert result.content == RECORDING["run"]["git status"]["stdout"].rstrip("\n")


def _installed_rtk_version() -> str | None:
    binary = shutil.which("rtk")
    if binary is None:
        return None
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=5)
    except OSError, subprocess.TimeoutExpired:
        return None
    return out.stdout.strip() or None


@pytest.mark.skipif(
    _installed_rtk_version() != RECORDING["rtk_version"],
    reason=f"needs a real {RECORDING['rtk_version']} on PATH",
)
@pytest.mark.parametrize("command", sorted(RECORDING["rewrite"]))
def test_recording_matches_installed_rtk(command: str):
    entry = RECORDING["rewrite"][command]
    out = subprocess.run(["rtk", "rewrite", command], capture_output=True, text=True, timeout=5)
    assert (out.stdout, out.returncode) == (entry["stdout"], entry["exit"])
