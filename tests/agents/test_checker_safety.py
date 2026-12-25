"""Checker: only fixed sentences on every path, match == near-match, no forward text kept."""

import json

import pytest

from agents import checker
from agents.checker import check
from core import config, replies
from tests.agents.test_checker import ACC, AUTH, BLOCK, ISO, NOW, THREAT, FakeTagger, _store

LANGS = ["en", "hi", "hi-Latn"]
SCAM_MOVES = {AUTH: 0.97, ACC: 0.94, BLOCK: 0.88, ISO: 0.91, THREAT: 0.83}


class ScamTagger:
    """Every line carries the scam moves, whatever it says."""

    def tag_many(self, texts, max_sentences=None):
        return [dict(SCAM_MOVES) for _ in texts]


def _check(text, lang, store=None, tagger=None, **kw):
    store = store or _store()
    reply, _ = check(text, lang, store, check_id="c1", tagger=tagger or ScamTagger(), **kw)
    return reply, store


def _fixed(reply: str) -> bool:
    """Every line is a reviewed sentence; a next-step block holds only reviewed phrases."""
    lines = {s for by in replies.REPLIES.values() for ls in by.values() for s in ls}
    ack = {s for ls in replies.REPLIES["reply_ack"].values() for s in ls}

    def next_block(line):
        for lang, template in replies.NEXT_BLOCK.items():
            head, tail = template.split("{phrases}")
            if line.startswith(head) and line.endswith(tail):
                phrases = line[len(head) : len(line) - len(tail)].split("; ")
                return set(phrases) <= set(replies.MOVE_PHRASES[lang].values())
        return False

    return bool(reply) and all(
        line not in ack and (line in lines or next_block(line)) for line in reply.split("\n")
    )


@pytest.mark.parametrize("lang", [*LANGS, None])
def test_match_and_near_match_are_byte_identical(lang, monkeypatch):
    match, store = _check("Hello", lang)
    assert store.read_trace("c1").payload["verdict"]["state"] == "match"
    monkeypatch.setattr(config, "GATE_MATCH", 1e9)
    near, store = _check("Hello", lang)
    assert store.read_trace("c1").payload["verdict"]["state"] == "near_match"
    assert near.encode() == match.encode()


@pytest.mark.parametrize("lang", LANGS)
def test_each_condition_gives_its_reply_key(lang):
    match, store = _check("Hello", lang)
    verdict = store.read_trace("c1").payload["verdict"]
    moves = verdict["next_moves"]
    assert verdict["reply_key"] == "reply_match"
    assert match == replies.text("reply_match", lang, moves)
    none, _ = _check("", lang)
    assert none == replies.text("reply_no_match", lang)
    for text in ("Hello", ""):  # money moved wins over the verdict, with no next-step block
        paid, _ = _check(text, lang, money_moved=True)
        assert paid == replies.text("reply_money_moved", lang)
    # reply_ack is the form's "Received. Checking."; the checker never returns it
    assert set(replies.REPLIES) == {
        "reply_ack",
        "reply_match",
        "reply_no_match",
        "reply_money_moved",
    }


FORWARDS = {
    "empty": "",
    "whitespace": " \t\n\r\n ",
    "emoji": "\U0001f642\U0001f6a8\U0001f4b8",
    "many_lines": "pay now\n" * (config.CHECK_MAX_LINES + 5),
    "one_word": "Hello",
    "mixed_scripts": "Aapka खाता block होगा, pay 500 रुपये",
    "asks_if_safe": "is this safe?",
    "surrogate": "abc \ud800 def",
    "huge": "a" * 10_000,
}
STORE_CALLS = [
    "list_families",
    "search",
    "list_edges",
    "list_starts",
    "list_graph_versions",
    "list_observations",
    "write_trace",
]


@pytest.mark.parametrize("failing", [None, "tagger", "tagger_load", "reply", *STORE_CALLS])
@pytest.mark.parametrize("name", FORWARDS)
def test_every_path_returns_only_fixed_sentences(name, failing, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("boom")

    store, tagger = _store(), ScamTagger()
    if failing == "tagger":
        tagger.tag_many = fail
    elif failing == "tagger_load":
        monkeypatch.setattr("agents.checker.get_tagger", fail)
    elif failing == "reply":  # rendering the verdict fails, the fallback rendering works
        real = replies.reply

        def first_fails(state, family, next_moves, lang, money_moved=False):
            if family is not None:
                fail()
            return real(state, family, next_moves, lang, money_moved)

        monkeypatch.setattr(replies, "reply", first_fails)
    elif failing:
        monkeypatch.setattr(store, failing, fail)
    for lang in (*LANGS, None, "fr"):
        for money_moved in (False, True):
            reply, _ = check(
                FORWARDS[name],
                lang,
                store,
                check_id="c1",
                money_moved=money_moved,
                tagger=None if failing == "tagger_load" else tagger,
            )
            assert _fixed(reply), (lang, money_moved, reply)


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Your account will be blocked today. Send the fee.", "en"),
        ("आपका खाता बंद हो जाएगा", "hi"),
        ("Dear customer\nआपका खाता बंद हो जाएगा", "hi"),
        ("aapka khata band ho jayega, turant paise bhejo", "hi-Latn"),
        ("", "en"),
    ],
)
def test_no_chosen_language_replies_in_the_language_of_the_forward(text, lang, monkeypatch):
    reply, store = _check(text, None, tagger=FakeTagger())
    assert reply == replies.text("reply_no_match", lang)
    assert store.read_trace("c1").payload["lang"] == lang
    monkeypatch.setattr(store, "list_families", lambda: 1 / 0)
    assert _check(text, None, store)[0] == replies.text("reply_no_match", lang)
    assert _check(text, "en")[1].read_trace("c1").payload["lang"] == "en"  # a choice wins


@pytest.mark.parametrize("failing", [None, "list_edges", "tagger"])
def test_nothing_from_the_forward_text_is_traced_or_stored(failing, monkeypatch, caplog):
    text = "Zqxvj Kwqyz okpzq@ybl\nझक्कास बटाटेवडा ९८७६५\nqqzzj xxkkv http://vvq.zz/jjx"
    store, tagger, queries = _store(), ScamTagger(), []
    search = store.search

    def recording_search(query, *args, **kwargs):
        queries.append(query)
        return search(query, *args, **kwargs)

    def fail(*args, **kwargs):
        raise OSError(text)

    monkeypatch.setattr(store, "search", recording_search)
    if failing == "tagger":
        tagger.tag_many = fail
    elif failing:
        monkeypatch.setattr(store, failing, fail)
    _check(text, None, store, tagger, now=NOW)
    traces = store.list_traces()
    assert [t.trace_id for t in traces] == ["c1"]
    assert store.list_conversations() == [] and store.list_observations() == []
    kept = json.dumps([t.payload for t in traces], ensure_ascii=False)
    kept += " ".join(queries) + caplog.text
    leaked = [text[i : i + 4] for i in range(len(text) - 3) if text[i : i + 4] in kept]
    assert leaked == []


@pytest.mark.parametrize(
    ("money_moved", "key"), [(False, "reply_no_match"), (True, "reply_money_moved")]
)
def test_trace_degraded_records_no_forward_text_and_never_raises(money_moved, key, monkeypatch):
    store = _store()
    checker.trace_degraded(store, "c9", "TimeoutError", money_moved, NOW)
    assert store.read_trace("c9").payload == {
        "schema_version": 1,
        "verdict": {"state": "no_match", "evidence_obs": [], "reply_key": key},
        "degraded": True,
        "reason": "TimeoutError",
        "checked_at": NOW,
    }
    monkeypatch.setattr(store, "write_trace", lambda *args: 1 / 0)
    checker.trace_degraded(store, "c10", "TimeoutError", money_moved, NOW)
    assert checker._trace_degraded is checker.trace_degraded
