"""Tests for write and edit tools."""

from __future__ import annotations

import pytest

from lecode.agent.tools import edit, write
from lecode.agent.tools.read import line_anchor


async def _write(ctx, path, content):
    return await write.make_tool().run({"path": path, "content": content}, ctx)


# -- write ---------------------------------------------------------------------


async def test_write_creates_parents_and_reports_bytes(tool_ctx, tmp_path):
    result = await _write(tool_ctx, "deep/nested/f.txt", "hello")
    assert not result.is_error
    assert "5 bytes" in result.content
    assert (tmp_path / "deep/nested/f.txt").read_text() == "hello"


async def test_write_overwrites_atomically(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.txt", "first")
    await _write(tool_ctx, "f.txt", "second")
    assert (tmp_path / "f.txt").read_text() == "second"
    assert not list(tmp_path.glob("*.tmp"))  # no tmp litter


async def test_write_and_edit_report_a_change_summary(tool_ctx, tmp_path):
    result = await _write(tool_ctx, "src/f.py", "a\nb\n")
    assert result.metadata["summary"] == "src/f.py +2 -0"
    result = await _write(tool_ctx, "src/f.py", "a\nc\nd\n")
    assert result.metadata["summary"] == "src/f.py +2 -1"
    result = await edit.make_tool().run(
        {"path": "src/f.py", "old_string": "c\nd\n", "new_string": ""}, tool_ctx
    )
    assert result.metadata["summary"] == "src/f.py +0 -2"


# -- edit: guard ----------------------------------------------------------------


async def test_edit_refuses_unread_file(tool_ctx, tmp_path):
    (tmp_path / "f.py").write_text("x = 1\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "old_string": "x = 1", "new_string": "x = 2"}, tool_ctx
    )
    assert result.is_error
    assert "not been read" in result.content


async def test_edit_force_bypasses_guard(tool_ctx, tmp_path):
    (tmp_path / "f.py").write_text("x = 1\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "old_string": "x = 1", "new_string": "x = 2", "force": True}, tool_ctx
    )
    assert not result.is_error
    assert (tmp_path / "f.py").read_text() == "x = 2\n"


async def test_edit_allowed_after_write(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "x = 1\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "old_string": "x = 1", "new_string": "x = 2"}, tool_ctx
    )
    assert not result.is_error


# -- edit: fuzzy ------------------------------------------------------------------


async def test_fuzzy_exact(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "def f():\n    return 1\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "old_string": "return 1", "new_string": "return 2"}, tool_ctx
    )
    assert not result.is_error
    assert "return 2" in (tmp_path / "f.py").read_text()


async def test_fuzzy_whitespace_normalized(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "def f():\n    return    1\n")
    result = await edit.make_tool().run(
        {
            "path": "f.py",
            "old_string": "def f():\n    return 1",
            "new_string": "def f():\n    return 2",
        },
        tool_ctx,
    )
    assert not result.is_error
    assert (tmp_path / "f.py").read_text() == "def f():\n    return 2\n"


async def test_fuzzy_zero_occurrences(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "x = 1\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "old_string": "nope", "new_string": "y"}, tool_ctx
    )
    assert result.is_error
    assert "not found" in result.content


async def test_fuzzy_two_occurrences_error(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "x = 1\ny\nx = 1\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "old_string": "x = 1", "new_string": "x = 2"}, tool_ctx
    )
    assert result.is_error
    assert "2 times" in result.content


async def test_fuzzy_replace_all(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "a a a\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "old_string": "a", "new_string": "b", "replace_all": True}, tool_ctx
    )
    assert not result.is_error
    assert (tmp_path / "f.py").read_text() == "b b b\n"


# -- edit: crc ----------------------------------------------------------------------


async def _anchored(ctx, path) -> list[str]:
    from lecode.agent.tools.read import make_tool as read_tool

    result = await read_tool().run({"path": path, "with_anchors": True}, ctx)
    return result.content.splitlines()


async def test_crc_replace_span(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "one\ntwo\nthree\nfour\n")
    lines = await _anchored(tool_ctx, "f.py")
    start = lines[1].split("\t")[0]  # anchor of "two"
    end = lines[2].split("\t")[0]  # anchor of "three"
    result = await edit.make_tool().run(
        {
            "path": "f.py",
            "engine": "crc",
            "start_anchor": start,
            "end_anchor": end,
            "new_string": "TWO-THREE",
        },
        tool_ctx,
    )
    assert not result.is_error
    assert (tmp_path / "f.py").read_text() == "one\nTWO-THREE\nfour\n"


async def test_crc_anchor_mismatch(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "one\ntwo\n")
    lines = await _anchored(tool_ctx, "f.py")
    stale = lines[0].split("\t")[0]
    (tmp_path / "f.py").write_text("CHANGED\ntwo\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "engine": "crc", "start_anchor": stale, "new_string": "x"},
        tool_ctx,
    )
    assert result.is_error
    assert "file changed" in result.content


async def test_crc_invalid_anchor(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.py", "one\n")
    result = await edit.make_tool().run(
        {"path": "f.py", "engine": "crc", "start_anchor": "bogus", "new_string": "x"}, tool_ctx
    )
    assert result.is_error
    assert "invalid start_anchor" in result.content


# -- edit: bytes outside the edited span survive ------------------------------------


async def _edit_bytes(ctx, tmp_path, before: bytes, **args):
    target = tmp_path / "f.py"
    target.write_bytes(before)
    result = await edit.make_tool().run({"path": "f.py", "force": True, **args}, ctx)
    return result, target.read_bytes()


async def test_edit_keeps_crlf_line_endings(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx, tmp_path, b"a\r\nb\r\nc\r\n", old_string="a\nb", new_string="a\nB\nB2"
    )
    assert not result.is_error
    assert after == b"a\r\nB\r\nB2\r\nc\r\n"


async def test_edit_keeps_mixed_line_endings_outside_the_span(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx, tmp_path, b"a\r\nb\nc\rd", old_string="b", new_string="B"
    )
    assert not result.is_error
    assert after == b"a\r\nB\nc\rd"


async def test_edit_blank_line_does_not_match_inside_one_crlf(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx, tmp_path, b"a\r\nb\r\n", old_string="a\n\nb", new_string="x"
    )
    assert result.is_error
    assert after == b"a\r\nb\r\n"


async def test_edit_replace_all_across_crlf_lines(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx,
        tmp_path,
        b"x\r\ny\r\nx\r\ny\r\n",
        old_string="x\ny\n",
        new_string="z\n",
        replace_all=True,
    )
    assert not result.is_error
    assert after == b"z\r\nz\r\n"


async def test_edit_can_convert_line_endings_explicitly(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx, tmp_path, b"a\r\nb\r\n", old_string="a\r\nb\r\n", new_string="a\nb\n"
    )
    assert not result.is_error
    assert after == b"a\nb\n"


@pytest.mark.parametrize(
    "args",
    [
        {"old_string": "x = 1", "new_string": "x = 2"},
        {"engine": "crc", "start_anchor": line_anchor(2, "x = 1"), "new_string": "x = 2"},
    ],
)
async def test_edit_refuses_files_that_are_not_utf8(tool_ctx, tmp_path, args):
    before = "# café\nx = 1\n".encode("latin-1")
    result, after = await _edit_bytes(tool_ctx, tmp_path, before, **args)
    assert result.is_error
    assert "not valid UTF-8" in result.content
    assert after == before


async def test_edit_unencodable_replacement_leaves_the_file_alone(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx, tmp_path, b"x = 1\n", old_string="1", new_string="\ud83d"
    )
    assert result.is_error
    assert after == b"x = 1\n"


async def test_fuzzy_refuses_a_match_with_different_indentation(tool_ctx, tmp_path):
    before = b"def f():\n    return  1"
    result, after = await _edit_bytes(
        tool_ctx, tmp_path, before, old_string="return 1", new_string="return 2"
    )
    assert result.is_error
    assert "    return  1" in result.content
    assert after == before


@pytest.mark.parametrize("line_break", ["", "\n"])
async def test_fuzzy_whitespace_match_adds_no_trailing_newline(tool_ctx, tmp_path, line_break):
    result, after = await _edit_bytes(
        tool_ctx,
        tmp_path,
        b"def f():\r\n    return  1",
        old_string=f"    return 1{line_break}",
        new_string=f"    return 2{line_break}",
    )
    assert not result.is_error
    assert after == b"def f():\r\n    return 2"


async def test_fuzzy_whitespace_match_adds_no_blank_line(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx, tmp_path, b"x  = 1\r\ny = 2\r\n", old_string="x = 1\n", new_string="x = 3\n"
    )
    assert not result.is_error
    assert after == b"x = 3\r\ny = 2\r\n"


async def test_crc_keeps_line_endings_and_missing_final_newline(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx,
        tmp_path,
        b"one\r\ntwo",
        engine="crc",
        start_anchor=line_anchor(2, "two"),
        new_string="TWO\nTHREE",
    )
    assert not result.is_error
    assert after == b"one\r\nTWO\r\nTHREE"


async def test_crc_edit_of_the_first_line_keeps_the_byte_order_mark(tool_ctx, tmp_path):
    result, after = await _edit_bytes(
        tool_ctx,
        tmp_path,
        b"\xef\xbb\xbfone\r\ntwo\r\n",
        engine="crc",
        start_anchor=line_anchor(1, "\ufeffone"),
        new_string="ONE",
    )
    assert not result.is_error
    assert after == b"\xef\xbb\xbfONE\r\ntwo\r\n"


async def test_write_keeps_content_exactly_and_cleans_up_on_failure(tool_ctx, tmp_path):
    await _write(tool_ctx, "f.txt", "a\r\nb")
    assert (tmp_path / "f.txt").read_bytes() == b"a\r\nb"
    result = await _write(tool_ctx, "f.txt", "\ud83d")
    assert result.is_error
    assert (tmp_path / "f.txt").read_bytes() == b"a\r\nb"
    assert not list(tmp_path.glob(".*.tmp"))
