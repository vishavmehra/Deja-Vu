import pytest

from core.lang import AMBIGUOUS, MARKERS, detect_lang
from tagger.lexicon import LEXICON
from tagger.lexicon import MARKERS as TAGGER_MARKERS


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("", "en"),
        ("Your parcel is held. Pay the fee today.", "en"),
        ("आपका खाता बंद होगा", "hi"),
        ("Police case: गिरफ्तारी", "hi"),
        ("aapka account band ho jayega", "hi-Latn"),
        ("Dear customer,\nabhi paisa bhejo", "hi-Latn"),
        ("main bank officer hoon, sir", "hi-Latn"),
        ("the main sir said do it", "en"),
        ("hi", "en"),
        ("hi sir", "en"),
        ("Hi, ho ho! Mat and band", "en"),
        ("hello, is this safe?", "en"),
        ("ok do it", "en"),
        ("hi sir, aapka parcel ruka hai", "hi-Latn"),
        ("kisi ko mat batana", "hi-Latn"),
        ("turant paise bhejo warna giraftari hogi", "hi-Latn"),
        ("phone band mat karo", "hi-Latn"),
        ("kya ho raha hai", "hi-Latn"),
        ("hi जी", "hi"),
    ],
)
def test_detect_lang(text: str, lang: str) -> None:
    assert detect_lang(text) == lang


def test_word_lists_match_the_tagger_lexicon() -> None:
    assert MARKERS == {w for w in TAGGER_MARKERS if w.isascii()}
    assert MARKERS | AMBIGUOUS == {w for w in LEXICON if w.isascii()}
