"""Redact identifiers from collected text before it is saved (docs/evaluation.md section 3).

Deliberately broader than core.entities: losing a harmless number costs nothing, keeping a
real one does. It cannot find people's names or places: a person does that before the file
is used. Placeholders follow the table in docs/evaluation.md section 3.
"""

from __future__ import annotations

import re

from core import config

# The project's own patterns, so a change there reaches the collector too.
from core.entities import _IFSC, _URL, _WALLETS

_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_UPI = re.compile(r"[\w.\-]+@[A-Za-z]{2,64}")  # any handle, not only the listed ones
_HANDLE = re.compile(r"(?<![\w@])@\w{2,}|(?<![\w/])/?u/[\w\-]{3,}")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
# \d also matches Devanagari digits.
_DIGITS = re.compile(rf"\+?\(?\d(?:[ \-.()]{{0,2}}\d){{{config.COLLECT_MIN_DIGITS - 1},}}")


def _number(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    phone = match.group().startswith(("+", "(")) or 10 <= len(digits) <= 11
    return "[PHONE]" if phone else "[ACCOUNT]"


def scrub(text: str) -> str:
    """`text` with links, addresses, ids, handles and long numbers replaced."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _UPI.sub("[UPI]", text)
    text = _URL.sub("[LINK]", text)  # the whole link, so no path or query survives
    text = _HANDLE.sub("[HANDLE]", text)
    for pattern in _WALLETS:
        text = pattern.sub("[ACCOUNT]", text)
    text = _IFSC.sub("[IFSC]", text)
    text = _PAN.sub("[ID]", text)
    return _DIGITS.sub(_number, text)
