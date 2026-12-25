"""Sentences and clauses of one long turn. Pure: no I/O.

A forward pasted as one message stays one turn, but one sentence embedding dilutes several
moves packed into it. The tagger therefore also tags each sentence, and each comma clause
of a sentence, and keeps the highest probability per move (tagger/model.py).
"""

import re
from typing import Final

from core import config

# A full stop after one of these does not end a sentence.
_ABBREVIATIONS: Final = frozenset(
    "rs mr mrs ms dr sr smt shri prof govt dept insp col capt रु डॉ".split()
)
# These only when a number follows ("ref no. 42"); "I said no." does end a sentence.
_BEFORE_NUMBER: Final = frozenset("no ref acct ac".split())
_INITIALS: Final = re.compile(r"(?:[A-Za-z]\.)*[A-Za-z]")  # "R", "i.e", "U.P"

# A danda or a line break always ends a sentence; . ? ! only before a space, which leaves
# numbers ("2.5") and links ("example.com/a?b=1") whole.
_END: Final = re.compile(r"(?<=।)|[\r\n]+|(?<=[.?!])[ \t]+")


def _abbreviated(piece: str, following: str) -> bool:
    if not piece.endswith("."):
        return False
    word = piece.split()[-1][:-1].lstrip("([\"'")
    if word.lower() in _ABBREVIATIONS or _INITIALS.fullmatch(word):
        return True
    return word.lower() in _BEFORE_NUMBER and following[:1].isdigit()


def sentences(text: str) -> list[str]:
    """The non-empty sentences of `text`, in order."""
    out: list[str] = []
    glue = False
    for line in text.splitlines():
        for piece in filter(None, (p.strip() for p in _END.split(line))):
            if glue and _abbreviated(out[-1], piece):
                out[-1] = f"{out[-1]} {piece}"
            else:
                out.append(piece)
            glue = True
        glue = False  # never join across a line break
    return out


# A comma or semicolon before a space; "2,50,000" stays whole.
_CLAUSE_END: Final = re.compile(r"(?<=[,;])[ \t]+")


def clauses(sentence: str) -> list[str]:
    """The comma clauses of one sentence; none when it cannot be divided."""
    pieces = _CLAUSE_END.split(sentence)
    if len(pieces) < 2:
        return []
    return [p for p in pieces if len(p.split()) >= config.TAGGER_MIN_CLAUSE_WORDS]


def tiers(text: str) -> tuple[list[str], list[str]]:
    """The sentences and the clauses of a long turn, on top of the whole text."""
    if len(text) <= config.TAGGER_LONG_TURN_CHARS:
        return [], []
    parts = sentences(text)
    fine = [c for part in parts for c in clauses(part)]
    return (parts if len(parts) > 1 else []), fine


def segments(text: str) -> list[str]:
    """Everything to tag for one turn: the whole text, its sentences, then their clauses."""
    coarse, fine = tiers(text)
    return [text, *coarse, *fine]
