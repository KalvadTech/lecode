"""The simple commands inside a bash command line, for deny rules.

This reads what the command line spells out. It does not expand variables or
globs, and does not look inside ``sh -c`` strings, scripts or interpreters.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node, Parser

FILE_PRINTERS = frozenset({"cat", "head", "tail", "less", "more"})


@cache
def _parser() -> Parser:
    import tree_sitter
    import tree_sitter_bash

    return tree_sitter.Parser(tree_sitter.Language(tree_sitter_bash.language()))


def _nodes(root: Node) -> Iterator[Node]:
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(node.named_children)


def _text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


def simple_commands(command: str) -> list[list[str]]:
    """The words of each simple command, without assignments or redirections."""
    root = _parser().parse(command.encode("utf-8", errors="replace")).root_node
    return [
        [
            _text(child)
            for child in node.named_children
            if child.type != "variable_assignment" and not child.type.endswith("_redirect")
        ]
        for node in _nodes(root)
        if node.type == "command"
    ]


def plain_words(words: list[str]) -> list[str]:
    """``words`` without quotes or backslashes, and the command without its directory."""
    unquoted = [re.sub(r"[\\'\"]", "", word) for word in words]
    return [name.rpartition("/")[2] or name for name in unquoted[:1]] + unquoted[1:]


def printed_files(words: list[str]) -> list[str]:
    """The files a plain ``cat``-like command prints."""
    if not words or words[0] not in FILE_PRINTERS:
        return []
    return [word for word in words[1:] if not word.startswith("-")]
