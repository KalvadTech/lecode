"""Tests for the single hardcoded theme (tui/themes.py)."""

from __future__ import annotations

from lecode.tui.themes import CODE_THEME, COLOR_KEYS, RICH_THEME, THEME


def test_theme_is_kalvad():
    assert THEME.name == "kalvad"


def test_theme_palette_is_locked():
    assert {key: getattr(THEME, key) for key in COLOR_KEYS} == {
        "accent": "#a78bfa",
        "text": "#ece7f7",
        "muted": "#8a80a3",
        "error": "#f0647e",
        "warning": "#e0a458",
        "success": "#6fd3a7",
        "thinking": "#6e6392",
        "tool": "#8a80a3",
        "permission": "#e879f9",
    }


def test_markdown_code_is_not_cyan_on_black():
    """Rich's default (cyan on black) reads as cyan on grey in many terminals."""
    from io import StringIO

    from rich.console import Console
    from rich.markdown import Markdown

    out = StringIO()
    console = Console(file=out, force_terminal=True, color_system="truecolor", theme=RICH_THEME)
    console.print(Markdown("run `ls` now"))
    rendered = out.getvalue()
    assert "\x1b[1;38;2;196;181;253;48;2;28;22;43mls" in rendered
    assert str(RICH_THEME.styles["markdown.code_block"]) == "#ece7f7 on #1c162b"


def test_markdown_styles_use_the_palette():
    """No Markdown style falls back to Rich's cyan/magenta/blue defaults."""
    palette = {c.lower() for c in (THEME.accent, THEME.text, THEME.muted, THEME.warning)}
    palette |= {"#c4b5fd", "#1c162b"}
    markdown = {k: v for k, v in RICH_THEME.styles.items() if k.startswith("markdown.")}
    for name, style in markdown.items():
        for color in (style.color, style.bgcolor):
            if color is not None:
                assert color.triplet is not None, name
                assert color.triplet.hex in palette, (name, color.triplet.hex)


def test_code_theme_is_a_known_pygments_style():
    from pygments.styles import get_style_by_name

    assert get_style_by_name(CODE_THEME).background_color.lower() == "#282a36"
