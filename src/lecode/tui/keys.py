"""Terminal key handling: modified-key sequences and xterm/Kitty key modes."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable
from typing import TextIO

from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys


def _register_key_sequences() -> None:
    """Map modified keys emitted by the enabled terminal modes.

    prompt_toolkit 3.0.53 does not parse Kitty's CSI-u controls. Enabling
    disambiguation changes every Ctrl/Alt key and Escape, not just Shift+Enter.
    The vt100 parser reads ``ANSI_SEQUENCES`` live; registration is idempotent.
    """
    ANSI_SEQUENCES.setdefault("\x1b[13;2u", Keys.ControlJ)
    ANSI_SEQUENCES["\x1b[27;2;13~"] = Keys.ControlJ
    ANSI_SEQUENCES.setdefault("\x1b[27u", Keys.Escape)
    ANSI_SEQUENCES.setdefault("\x1b[9;2u", Keys.BackTab)
    for level in range(4):
        ANSI_SEQUENCES.setdefault(f"\x1b[>4;{level}m", Keys.Ignore)

    controls = {
        ord(char): Keys(f"c-{char.lower()}")
        for char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    }
    controls.update(
        {
            32: Keys.ControlAt,
            50: Keys.ControlAt,
            51: Keys.Escape,
            52: Keys.ControlBackslash,
            53: Keys.ControlSquareClose,
            54: Keys.ControlCircumflex,
            55: Keys.ControlUnderscore,
            56: Keys.ControlH,
            63: Keys.ControlH,
            64: Keys.ControlAt,
            91: Keys.Escape,
            92: Keys.ControlBackslash,
            93: Keys.ControlSquareClose,
            94: Keys.ControlCircumflex,
            95: Keys.ControlUnderscore,
        }
    )
    for code, key in controls.items():
        for modifier in (5, 6):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", key)
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", key)
        for modifier in (7, 8):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", (Keys.Escape, key))
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", (Keys.Escape, key))

    for code in range(32, 127):
        char = chr(code)
        # Printable chars are not Keys members, but the parser passes them through.
        ANSI_SEQUENCES.setdefault(f"\x1b[27;2;{code}~", char)  # ty: ignore[no-matching-overload]
        for modifier in (3, 4):
            key = (Keys.Escape, char.upper() if modifier == 4 else char)
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", key)  # ty: ignore[no-matching-overload]
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", key)  # ty: ignore[no-matching-overload]

    for code, key in (
        (9, Keys.ControlI),
        (13, Keys.ControlM),
        (27, Keys.Escape),
        (127, Keys.ControlH),
    ):
        for modifier in (3, 4):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", (Keys.Escape, key))
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", (Keys.Escape, key))
        for modifier in (5, 6):
            ANSI_SEQUENCES.setdefault(f"\x1b[{code};{modifier}u", key)
            ANSI_SEQUENCES.setdefault(f"\x1b[27;{modifier};{code}~", key)
    ANSI_SEQUENCES.setdefault("\x1b[27;2;9~", Keys.BackTab)
    ANSI_SEQUENCES.setdefault("\x1b[27;2;127~", Keys.ControlH)


_LOCK_BITS = 0xC0  # Kitty reports Caps Lock (64) and Num Lock (128) as modifiers
_SHIFT_BIT, _ALT_BIT = 0x01, 0x02
_CSI_KEY_RE = re.compile(r"\x1b\[(?:27;(\d+);(\d+)~|(\d+);(\d+)([A-Za-z~u]))")


def _drop_modifiers(sequence: str, mask: int) -> str | None:
    """Rewrite a CSI key sequence without the ``mask`` modifier bits.

    None if it is not a modified CSI key or has none of those bits. Num Lock
    alone turns Left into ``ESC[1;129D``, Ctrl+Backspace into ``ESC[127;133u``.
    A fully plain key comes back as its bare character (``\x7f``, ``a``).
    """
    m = _CSI_KEY_RE.fullmatch(sequence)
    if m is None:
        return None
    xterm = m[1] is not None  # modifyOtherKeys: ESC[27;mod;code~
    num, mod, final = (m[2], m[1], "~") if xterm else (m[3], m[4], m[5])
    bits = int(mod) - 1
    if not bits & mask:
        return None
    mod = str((bits & ~mask) + 1)
    if mod != "1":
        return f"\x1b[27;{mod};{num}~" if xterm else f"\x1b[{num};{mod}{final}"
    if xterm or final == "u":
        return chr(int(num))
    return f"\x1b[{'' if num == '1' and final.isalpha() else num}{final}"


#: Mode sequences that make Shift+Enter distinguishable from plain Enter:
#: ``ESC [ > 1 u`` pushes the Kitty keyboard protocol's disambiguate flag
#: (Kitty, Ghostty, WezTerm, foot, Contour) and ``ESC [ > 4 ; 2 m`` sets
#: xterm's modifyOtherKeys level 2. Terminals without support ignore both;
#: _register_key_sequences maps their modified keys to the existing bindings.
_ENABLE_KEY_MODES = "\x1b[>1u\x1b[>4;2m"
_QUERY_XTERM_MODE = "\x1b[?4m"
# ponytail: if xterm does not answer the query, fall back to its configured default.
# A guaranteed restore would require waiting for a response before enabling the mode.
_DISABLE_KEY_MODES = "\x1b[<u\x1b[>4m"


def _set_key_modes(sequence: str, stream: TextIO | None = None) -> None:
    """Write a terminal mode sequence to the real terminal, when there is one."""
    if sys.platform == "win32" or os.environ.get("TERM") == "dumb":
        return
    stream = stream if stream is not None else sys.stdout
    if not stream.isatty():
        return
    stream.write(sequence)
    stream.flush()


def patch_vt100_parser(vt100_input: Vt100Input, on_mode_report: Callable[[str], None]) -> None:
    """Decode xterm modifyOtherKeys/CSI-u chords the stock parser misses.

    ``on_mode_report`` receives the restore sequence when the terminal
    answers the xterm modifyOtherKeys query.
    """
    parser = vt100_input.vt100_parser
    get_match = parser._get_match
    feed_key = parser.feed_key_callback
    xterm_alt = False

    def match_xterm_unicode(sequence: str):
        match = get_match(sequence)
        if match is not None:
            return match
        modified = re.fullmatch(r"\x1b\[27;([234]);([0-9]{1,7})~", sequence)
        if modified:
            code = int(modified[2])
            if 127 < code <= 0x10FFFF and chr(code).isprintable():
                char = chr(code)
                return char if modified[1] == "2" else (Keys.Escape, char)
        # Num/Caps Lock never matters; Shift only changes keys we do not
        # bind (Shift+Backspace acts as Backspace). Alt+F-key is Esc then F-key.
        for mask in (_LOCK_BITS, _SHIFT_BIT, _ALT_BIT):
            stripped = _drop_modifiers(sequence, mask)
            if stripped is None:
                continue
            if len(stripped) == 1:
                base = get_match(stripped) or stripped
            else:
                base = match_xterm_unicode(stripped)
            if base is None:
                return None
            if mask != _ALT_BIT:
                return base
            ok = isinstance(base, str) or (isinstance(base, Keys) and base != Keys.Ignore)
            return (Keys.Escape, base) if ok else Keys.Ignore
        # Any other chord (Ctrl+1, Super+x...) is unbound: swallow it, not as text.
        return Keys.Ignore if _CSI_KEY_RE.fullmatch(sequence) else None

    def normalize_xterm_shift(key: KeyPress) -> None:
        nonlocal xterm_alt
        if key.key == Keys.Ignore and key.data.startswith("\x1b[>4;"):
            on_mode_report("\x1b[<u" + key.data)
            return
        if xterm_alt:
            xterm_alt = False
            if len(key.key) == 1 and not key.data:
                key = KeyPress(key.key, key.key)
        elif key.key == Keys.Escape and key.data.startswith(("\x1b[27;3;", "\x1b[27;4;")):
            xterm_alt = True
        if key.data.startswith("\x1b[") and len(key.key) == 1:
            key = KeyPress(key.key, key.key)
        feed_key(key)

    parser._get_match = match_xterm_unicode  # ty: ignore[invalid-assignment]
    parser.feed_key_callback = normalize_xterm_shift
