"""Which fixed-reply language fits a forwarded message (design-doc 19.1 and 21). Pure: no I/O.

The word lists are the Latin spellings of `tagger/lexicon.py`, copied because `core/` imports
no tagger. `tests/core/test_lang.py` fails if the two differ.
"""

from __future__ import annotations

import re
from typing import Final

from core import config

_DEVANAGARI: Final = re.compile("[\u0900-\u097f]")
_WORD: Final = re.compile(r"[A-Za-z]+")

# Words that are not ordinary English words, so they are evidence that the text is Hindi.
MARKERS: Final = frozenset(
    """
aap aapka aapke aapki aapko aapse aapne hai hain hoon hu tha thi ho hoga hogi honge hua hue
hui nahi nahin nhi mat kya kyon kyun kaise kab kahan kaun kitna yeh ye woh wo yahan wahan
iska iske uske mera meri mere mujhe hum humara hamara hamare tum tumhara apna apne apni ka
ke ki ko se mein pe liye wala wale wali aur ya lekin agar toh tou kyunki phir bhi hi koi
kuch sab bahut bohot sirf abhi turant jaldi warna varna karo karna karne karni kar karke
karenge karega karegi karunga kiya kiye kijiye kariye karein rakhiye rakho rakhna raha rahe
rahi gaya gaye gayi jayega jayegi jayenge jaayega jao jaiye dena denge dega dijiye diya diye
lena lenge lijiye liya batao bataiye batata batana bataye dekhiye dekho dekhna boliye bolo
bol bolna baat bhejo bhejiye bheje bheja bhejna poochiye puchiye pucho milega milegi milenge
chahiye sakte sakta sakti paas paisa paise rupaye rupay khata naam ghar gharwale gharwalon
pariwar kisi kisiko galat wapas vapas bahar andar band jaise jaisi jaisa sawaal sawal
giraftar giraftari kanooni hata hatana aaj kal raat ghante
""".split()
)
# Also English words or too short to count as evidence on their own: they only back up a word
# from MARKERS that is not listed here. "hi sir" is English.
AMBIGUOUS: Final = frozenset(
    "main me par do de le ek na ji sir haan hi ho hum mat band bol hue ye ya".split()
)


def _is_romanised_hindi(line: str) -> bool:
    words = [w.lower() for w in _WORD.findall(line)]
    hits = sum(w in MARKERS and w not in AMBIGUOUS for w in words)
    if hits == 0:
        return False
    known = sum(w in MARKERS or w in AMBIGUOUS for w in words)
    return known >= config.TAGGER_MIN_MARKERS or hits / len(words) >= config.TAGGER_MIN_SHARE


def detect_lang(text: str) -> str:
    """ "hi" for any Devanagari, "hi-Latn" if any line reads as romanised Hindi, else "en"."""
    if _DEVANAGARI.search(text):
        return "hi"
    return "hi-Latn" if any(map(_is_romanised_hindi, text.splitlines())) else "en"
