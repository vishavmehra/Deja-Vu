"""Sentences of one long turn. Pure: no I/O.

A forward pasted as one message stays one turn, but one sentence embedding dilutes several
moves packed into it. The tagger therefore also tags each sentence and keeps the highest
probability per move (tagger/model.py).
"""

import re
from typing import Final

# A turn up to this many characters is tagged whole only. About one long chat sentence;
# chosen by hand, not tuned.
LONG_TURN_CHARS: Final = 80
# Most sentences tagged on top of the whole turns in one call, so that a huge forward cannot
# multiply the encoding work. Later sentences are then seen only inside their whole turn.
MAX_EXTRA_SENTENCES: Final = 64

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


def segments(text: str) -> list[str]:
    """What to tag for one turn: the whole text, plus its sentences when it is long."""
    if len(text) <= LONG_TURN_CHARS:
        return [text]
    parts = sentences(text)
    return [text, *parts] if len(parts) > 1 else [text]
