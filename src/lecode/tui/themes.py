"""The single, fixed lecode theme.

There is exactly one theme, ``kalvad`` — dark and purple-dominant,
following Kalvad's brand. The former theming system (JSON theme files,
``.lecode/themes/`` overrides, the ``[colors]`` config table) was removed:
no selection, no overrides, no theme files.
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.theme import Theme as RichTheme

#: The nine semantic color slots every theme defines.
COLOR_KEYS = (
    "accent",
    "text",
    "muted",
    "error",
    "warning",
    "success",
    "thinking",
    "tool",
    "permission",
)


@dataclass(frozen=True)
class Theme:
    """A resolved theme: a name plus one hex color per semantic slot."""

    name: str
    accent: str
    text: str
    muted: str
    error: str
    warning: str
    success: str
    thinking: str
    tool: str
    permission: str


#: Picker-dropdown panel colors, part of the one fixed theme.
PICKER_MENU_BG = "#1c162b"
PICKER_MENU_SELECTED_BG = "#35264f"

#: The one and only theme: Kalvad purple on dark.
THEME = Theme(
    name="kalvad",
    accent="#a78bfa",  # violet — primary brand purple
    text="#ece7f7",  # lavender-white
    muted="#8a80a3",  # grayed purple
    error="#f0647e",
    warning="#e0a458",
    success="#6fd3a7",
    thinking="#6e6392",  # dim purple
    tool="#8a80a3",  # same as muted: tool lines recede behind answer text
    permission="#e879f9",  # fuchsia — stands out inside the purple family
)

#: Light violet for secondary emphasis (inline code, links, minor headings).
_LIGHT_VIOLET = "#c4b5fd"

#: Rich style overrides for the TUI console, so Markdown answers use the
#: palette. Rich's defaults (cyan, magenta, bright blue, inline code as cyan
#: on black, which many terminals draw as cyan on grey) ignore the theme.
RICH_THEME = RichTheme(
    {
        "markdown.code": f"bold {_LIGHT_VIOLET} on {PICKER_MENU_BG}",
        "markdown.code_block": f"{THEME.text} on {PICKER_MENU_BG}",
        "markdown.h1": f"bold underline {THEME.accent}",
        "markdown.h2": f"bold {THEME.accent}",
        "markdown.h3": f"bold {_LIGHT_VIOLET}",
        "markdown.h4": f"italic {_LIGHT_VIOLET}",
        "markdown.h5": f"italic {THEME.muted}",
        "markdown.h6": THEME.muted,
        "markdown.h7": f"italic {THEME.muted}",
        "markdown.block_quote": f"italic {_LIGHT_VIOLET}",
        "markdown.list": THEME.accent,
        "markdown.item.bullet": f"bold {THEME.accent}",
        "markdown.item.number": THEME.accent,
        "markdown.link": f"underline {_LIGHT_VIOLET}",
        "markdown.link_url": f"underline {THEME.muted}",
        "markdown.hr": THEME.muted,
        "markdown.table.border": THEME.muted,
        "markdown.table.header": f"bold {THEME.accent}",
        "markdown.kbd": f"bold {THEME.warning}",
    }
)

#: Pygments theme for fenced code blocks: dark purple-grey (#282a36), closer
#: to the palette than Rich's default monokai.
CODE_THEME = "dracula"
