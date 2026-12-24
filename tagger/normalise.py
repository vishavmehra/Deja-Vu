"""Script normalisation (technical-doc section 5.1). Pure: no I/O.

Hindi typed in Latin script is detected and converted to Devanagari, so both forms of a
sentence reach the encoder looking alike.
"""

import re
import unicodedata
from typing import Final

from tagger.lexicon import LEXICON, MARKERS

_WORD: Final = re.compile(r"[A-Za-z]+")
_MIN_MARKERS: Final = 2  # fewer than this many Hindi words reads as English ...
_MIN_SHARE: Final = 0.5  # ... unless they are at least this share of a short text


def is_romanised_hindi(text: str) -> bool:
    """True when the Latin-script words in `text` look like Hindi.

    One sure Hindi word backed by an ambiguous one ("main ... hoon, sir") is also enough.
    """
    words = [w.lower() for w in _WORD.findall(text)]
    hits = sum(w in MARKERS for w in words)
    if hits == 0:
        return False
    known = sum(w in LEXICON for w in words)
    return known >= _MIN_MARKERS or hits / len(words) >= _MIN_SHARE


def normalise(text: str) -> str:
    """NFC form, single spaces, and romanised Hindi words rewritten in Devanagari."""
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if not is_romanised_hindi(text):
        return text
    return _WORD.sub(lambda m: LEXICON.get(m.group().lower(), m.group()), text)
