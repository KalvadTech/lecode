"""Opt-in diagnostic log: ``LECODE_LOG_FILE=<path>`` appends debug lines there.

Only the provider client and the MCP client are logged. Other modules stay out
because their errors can quote credentials (e.g. invalid stored OAuth tokens).
"""

from __future__ import annotations

import logging
import os
import re
import stat
from pathlib import Path

LOG_FILE_ENV_VAR = "LECODE_LOG_FILE"
_LOGGERS = ("lecode.providers", "lecode.extras.mcp_client")

_REDACTIONS = (
    (re.compile(r"(?i)\b(bearer|basic)\s+[^\s\"',}]+"), r"\1 [redacted]"),
    (re.compile(r"\bsk-[A-Za-z0-9_*-]+"), "[redacted]"),
    (re.compile(r"(?i)\b(https?://)[^\s/@\"']+@"), r"\1[redacted]@"),
    (re.compile(r"(?i)\b(https?://[^\s?\"']+\?)[^\s\"']+"), r"\1[redacted]"),
)

_handler: logging.Handler | None = None


class _Formatter(logging.Formatter):
    """One redacted line per record."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for pattern, replacement in _REDACTIONS:
            text = pattern.sub(replacement, text)
        return text.replace("\r", "\\r").replace("\n", "\\n")


def init_log_file() -> str | None:
    """Start the log when the env var is set; returns a warning on failure."""
    global _handler
    target = os.environ.get(LOG_FILE_ENV_VAR)
    if not target or _handler is not None:
        return None
    try:
        path = Path(target).expanduser()
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                os.fchmod(fd, 0o600)
            stream = os.fdopen(fd, "a", encoding="utf-8", errors="backslashreplace")
        except BaseException:
            os.close(fd)
            raise
    except (OSError, RuntimeError, ValueError) as e:
        return f"{LOG_FILE_ENV_VAR}: cannot open {target}: {e}"
    _handler = logging.StreamHandler(stream)
    _handler.setFormatter(_Formatter("%(asctime)s [%(process)d] %(name)s: %(message)s"))
    for name in _LOGGERS:
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        logger.addHandler(_handler)
    return None


def close_log_file() -> None:
    """Stop logging and close the file; safe when never started."""
    global _handler
    if _handler is None:
        return
    for name in _LOGGERS:
        logger = logging.getLogger(name)
        logger.removeHandler(_handler)
        logger.setLevel(logging.NOTSET)
    if isinstance(_handler, logging.StreamHandler):
        _handler.stream.close()
    _handler.close()
    _handler = None
