import pytest

from core.replies import ALL_SENTENCES, MOVE_PHRASES, REPLIES, reply, text
from core.taxonomy import FAM_DIGITAL_ARREST, MOVES

LANGS = ("en", "hi", "hi-Latn")
NEXT = [("mv_payment", 0.61), ("mv_install", 0.22), ("mv_isolate", 0.15), ("mv_threat", 0.11)]


@pytest.mark.parametrize("lang", LANGS)
def test_near_match_is_identical_to_match(lang):
    assert reply("near_match", None, NEXT, lang) == reply("match", None, NEXT, lang)


def test_no_match_says_do_not_pay():
    assert reply("no_match", None, [], "en").startswith("Do not pay")
    assert reply("no_match", None, [], "hi").startswith("पैसे न भेजें")


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("state", ("match", "no_match"))
def test_no_family_or_probability_leak(state, lang):
    out = reply(state, FAM_DIGITAL_ARREST, NEXT, lang)
    assert not any(s in out for s in ("fam_", "digital", "arrest", "mv_", "0.", "%", "61"))


def test_next_block_renders_at_most_three_phrases():
    out = reply("match", None, NEXT, "en")
    assert out.splitlines()[-1] == (
        "In other chats like this, what came next was: asked to send money or payment details; "
        "asked to install an app or share their screen; told not to tell anyone."
    )
    assert len(reply("match", None, [], "en").splitlines()) == 2


def test_hinglish_is_hindi_then_english_first_line():
    assert reply("match", None, NEXT, "hi-Latn") == (
        reply("match", None, NEXT, "hi") + "\nStop replying. Do not pay."
    )


def test_money_moved_overrides_state():
    assert reply("no_match", None, [], "en", money_moved=True) == text("reply_money_moved", "en")


def test_every_phrase_and_line_is_listed():
    assert set(MOVE_PHRASES["en"]) == set(MOVE_PHRASES["hi"]) == set(MOVES)
    lines = (line for by_lang in REPLIES.values() for ls in by_lang.values() for line in ls)
    assert all(line in ALL_SENTENCES for line in lines)
    assert not any("safe" in s.lower() for s in ALL_SENTENCES)


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("key", REPLIES)
def test_every_key_and_language_renders_cleanly(key, lang):
    out = text(key, lang, NEXT)
    assert out.strip()
    assert not any(bad in out.lower() for bad in ("http", "www", "{", "}"))
    assert len(out.splitlines()[0].split()) < 12
