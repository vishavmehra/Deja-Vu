import pytest

from core import config
from core.taxonomy import MOVES
from tagger.model import HEAD_PATH, get_tagger
from tagger.normalise import is_romanised_hindi, normalise

# (romanised chat spelling, Devanagari)
PAIRS = [
    ("yeh baat kisi ko mat batana", "यह बात किसी को मत बताना"),
    ("aapko abhi paise bhejna hoga", "आपको अभी पैसे भेजना होगा"),
    ("aapka khata band ho jayega", "आपका खाता बंद हो जाएगा"),
    ("hum aapka paisa wapas kar denge", "हम आपका पैसा वापस कर देंगे"),
]


@pytest.mark.parametrize(("roman", "deva"), PAIRS)
def test_romanised_hindi_becomes_devanagari(roman: str, deva: str) -> None:
    assert normalise(roman) == deva
    assert normalise(deva) == deva


@pytest.mark.parametrize(
    "text",
    [
        "This is Inspector R. from the Cyber Crime Cell.",
        "Do not tell the main branch to pay me.",
        "Call me at 5.",
        "",
    ],
)
def test_english_is_unchanged(text: str) -> None:
    assert not is_romanised_hindi(text)
    assert normalise(text) == text


def test_one_sure_word_backed_by_ambiguous_ones_is_hindi() -> None:
    assert normalise("Main SEBI registered advisor hoon, sir.") == (
        "मैं SEBI registered advisor हूँ, सर."
    )


def test_loanwords_stay_latin() -> None:
    assert normalise("Video  call ON rakhiye, camera band mat karna.") == (
        "Video call ON रखिए, camera बंद मत करना."
    )


@pytest.mark.integration
@pytest.mark.parametrize(("roman", "deva"), PAIRS)
def test_paired_scripts_tag_alike(roman: str, deva: str) -> None:
    if not HEAD_PATH.exists():
        pytest.skip("no trained head; run python -m tagger.train")
    a, b = get_tagger().tag_many([roman, deva])
    for move in MOVES:
        assert abs(a[move] - b[move]) <= config.TAG_BILINGUAL_TOL, move
