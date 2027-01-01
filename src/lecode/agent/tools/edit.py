"""The ``edit`` tool: fuzzy and CRC-anchored search/replace engines.

``fuzzy``: exact match first, then whitespace-normalized with the same
indentation; exactly one occurrence required (0 or 2+ is an error with
diagnostics). ``crc``: replace the span delimited by ``line_no:crc8`` anchors
from anchored ``read`` output; an anchor mismatch means the file changed —
re-read before editing.

Bytes outside the edited span are never changed: new text takes the file's line
endings, and files that are not UTF-8 are refused.

Editing a file never read (or written) in this session is refused unless
``force: true``.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from itertools import accumulate
from pathlib import Path

from lecode.agent.tools.base import Tool, ToolContext, ToolResult, change_summary
from lecode.agent.tools.read import line_anchor
from lecode.lsp.tool import diagnostics_section

_BYTE_ORDER_MARK = "\ufeff"
_LINE_BREAK = re.compile(r"(?>\r\n|\r|\n)")
_FINAL_LINE_BREAK = re.compile(_LINE_BREAK.pattern + r"\Z")


def _normalize(text: str) -> str:
    """Whitespace-normalized form for fuzzy comparison."""
    return " ".join(text.split())


def _with_file_newlines(new: str, content: str, positions: list[int]) -> list[str]:
    """``new`` for each position, using the line ending that follows it in the file.

    Falls back to the file's last line ending. A ``new`` that spells out ``\\r``
    keeps its own.
    """
    breaks = [] if "\r" in new or "\n" not in new else list(_LINE_BREAK.finditer(content))
    if not breaks:
        return [new] * len(positions)
    starts = [line_break.start() for line_break in breaks]
    nearest = (min(bisect_left(starts, position), len(breaks) - 1) for position in positions)
    return [new.replace("\n", breaks[index].group()) for index in nearest]


def _without_final_break(line: str) -> str:
    return line.splitlines()[0]


def _indentation(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _splice(content: str, spans: list[tuple[int, int]], replacements: list[str]) -> str:
    """``content`` with each span replaced; everything outside the spans is untouched."""
    parts: list[str] = []
    position = 0
    for (start, end), replacement in zip(spans, replacements, strict=True):
        parts += [content[position:start], replacement]
        position = end
    return "".join([*parts, content[position:]])


def _fuzzy_replace(
    content: str, old: str, new: str, replace_all: bool
) -> tuple[str | None, str | None]:
    """Return (new_content, error). Exactly one occurrence required.

    A plain newline in ``old`` matches any line ending. An ``old`` that spells
    out ``\\r`` is taken literally, and so is its replacement.
    """
    literal = "\r" in old
    pattern = (
        re.escape(old) if literal else _LINE_BREAK.pattern.join(map(re.escape, old.split("\n")))
    )
    spans = [match.span() for match in re.finditer(pattern, content)]
    if len(spans) > 1 and not replace_all:
        return None, f"old_string occurs {len(spans)} times; pass replace_all or add more context"
    if spans:
        starts = [start for start, _ in spans]
        replacements = [new] * len(spans) if literal else _with_file_newlines(new, content, starts)
        return _splice(content, spans, replacements), None
    return _whitespace_normalized_replace(content, old, new, replace_all)


def _whitespace_normalized_replace(
    content: str, old: str, new: str, replace_all: bool
) -> tuple[str | None, str | None]:
    """Whole-line match ignoring spacing within lines; indentation must agree."""
    lines = content.splitlines(keepends=True)
    old_lines = old.splitlines()
    norm_old = [_normalize(line) for line in old_lines]
    if not any(norm_old):
        return None, "old_string not found"
    size = len(old_lines)
    norm_lines = [_normalize(line) for line in lines]
    matches: list[int] = []
    for start in range(len(lines) - size + 1):
        overlaps = bool(matches) and start < matches[-1] + size
        if norm_lines[start : start + size] == norm_old and not (replace_all and overlaps):
            matches.append(start)
    if len(matches) > 1 and not replace_all:
        at = ", ".join(str(m + 1) for m in matches)
        return None, f"old_string matches {len(matches)} locations (lines {at}); add more context"
    if not matches:
        return None, "old_string not found (exact or whitespace-normalized)"
    for start in matches:
        window = lines[start : start + size]
        if any(
            line.strip() and _indentation(line) != _indentation(old_line)
            for line, old_line in zip(window, old_lines, strict=True)
        ):
            return None, (
                f"old_string matches at line {start + 1} only with different indentation; "
                f"copy the file's exact text:\n{''.join(window)}"
            )

    replaces_final_break = old_lines[-1] != old.splitlines(keepends=True)[-1]
    deletes_lines = replaces_final_break and not new
    if replaces_final_break:
        new = _FINAL_LINE_BREAK.sub("", new)
    offsets = [0, *accumulate(map(len, lines))]
    spans: list[tuple[int, int]] = []
    for start in matches:
        last = start + size - 1
        last_text = lines[last] if deletes_lines else _without_final_break(lines[last])
        spans.append((offsets[start], offsets[last] + len(last_text)))
    replacements = _with_file_newlines(new, content, [start for start, _ in spans])
    return _splice(content, spans, replacements), None


def _parse_anchor(anchor: str) -> tuple[int, str] | None:
    if ":" not in anchor:
        return None
    line_no, _, crc = anchor.partition(":")
    if not line_no.isdigit() or not crc:
        return None
    return int(line_no), crc


def _crc_replace(
    content: str, start_anchor: str, end_anchor: str | None, new: str
) -> tuple[str | None, str | None]:
    lines = content.splitlines(keepends=True)
    start = _parse_anchor(start_anchor)
    if start is None:
        return None, f"invalid start_anchor (want line_no:crc8): {start_anchor!r}"
    end = _parse_anchor(end_anchor) if end_anchor else start
    if end is None:
        return None, f"invalid end_anchor (want line_no:crc8): {end_anchor!r}"
    for label, (line_no, crc) in (("start", start), ("end", end)):
        if not (1 <= line_no <= len(lines)):
            return None, f"{label} anchor out of range: line {line_no} (file has {len(lines)})"
        if line_anchor(line_no, lines[line_no - 1]) != f"{line_no}:{crc}":
            return None, (
                f"file changed: {label} anchor {line_no}:{crc} does not match "
                f"line {line_no}; re-read the file"
            )
    if end[0] < start[0]:
        return None, "end anchor is before start anchor"
    span_start = sum(map(len, lines[: start[0] - 1]))
    span_end = sum(map(len, lines[: end[0] - 1])) + len(_without_final_break(lines[end[0] - 1]))
    if span_start == 0 and content.startswith(_BYTE_ORDER_MARK):
        span_start = len(_BYTE_ORDER_MARK)
        new = new.removeprefix(_BYTE_ORDER_MARK)
    replacements = _with_file_newlines(new, content, [span_start])
    return _splice(content, [(span_start, span_end)], replacements), None


class EditTool(Tool):
    def __init__(self) -> None:
        super().__init__(
            name="edit",
            description=(
                "Search/replace in a file. Engine 'fuzzy' (default): exact then "
                "whitespace-normalized match of old_string. Engine 'crc': replace the "
                "span between line anchors from `read` with_anchors."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "engine": {"type": "string", "enum": ["fuzzy", "crc"]},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                    "start_anchor": {"type": "string", "description": "line_no:crc8"},
                    "end_anchor": {"type": "string", "description": "line_no:crc8"},
                    "force": {"type": "boolean", "description": "Skip the read-first guard"},
                },
                "required": ["path", "new_string"],
            },
        )

    async def run(self, args: dict, ctx: ToolContext) -> ToolResult:
        path = Path(str(args["path"]))
        if not path.is_absolute():
            path = ctx.cwd / path
        if not path.is_file():
            return ToolResult(f"error: no such file: {args['path']}", is_error=True)

        if str(path) not in ctx.read_paths and not args.get("force"):
            return ToolResult(
                f"error: {args['path']} has not been read in this session; "
                "read it first (or pass force=true)",
                is_error=True,
            )

        try:
            content = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as e:
            return ToolResult(
                f"error: {args['path']} is not valid UTF-8 (byte {e.start}); edit would "
                "corrupt it, so the file was left unchanged",
                is_error=True,
            )
        engine = str(args.get("engine") or "fuzzy")
        new = str(args.get("new_string", ""))
        if engine == "crc":
            start_anchor = args.get("start_anchor")
            if not start_anchor:
                return ToolResult("error: crc engine requires start_anchor", is_error=True)
            new_content, error = _crc_replace(
                content, str(start_anchor), args.get("end_anchor"), new
            )
        else:
            old = args.get("old_string")
            if old is None:
                return ToolResult("error: fuzzy engine requires old_string", is_error=True)
            new_content, error = _fuzzy_replace(
                content, str(old), new, bool(args.get("replace_all"))
            )
        if error is not None:
            return ToolResult(f"error: {error}", is_error=True)
        try:
            encoded = (new_content or "").encode("utf-8")
        except UnicodeEncodeError as e:
            return ToolResult(f"error: new_string cannot be written as UTF-8: {e}", is_error=True)
        path.write_bytes(encoded)
        result = f"edited {path} ({engine} engine)"
        return ToolResult(
            result + await diagnostics_section(ctx, path),
            metadata={"summary": change_summary(path, ctx.cwd, content, new_content or "")},
        )


def make_tool() -> Tool:
    return EditTool()
