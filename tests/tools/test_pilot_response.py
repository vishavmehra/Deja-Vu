import json

from adapters.llm.base import FakeLLM
from core import config
from tools import pilot_response as pilot
from tools.collect_scrub import (
    capital_flags,
    common_words,
    cued_names,
    redact_names,
)

TURNS = [
    {"speaker": "scammer", "text": "first"},
    {"speaker": "target", "text": "SECRET-REPLY"},
    {"speaker": "scammer", "text": "second <x>"},
    {"speaker": "target", "text": "third"},
]


def test_redaction_keeps_common_words_and_replaces_names_and_places():
    chats = [["how are you my friend"], ["how are you"], ["you are how"]]
    common = common_words(chats, 3)
    assert {"how", "are", "you"} <= common
    names = cued_names(["Hello Zed", "my name is often"])
    assert names == {"zed", "often"}
    out = redact_names("How are you Zed in Texas qqq [LINK]", common, frozenset({"zed"}))
    assert out == "How are you [NAME] [NAME] [PLACE] [NAME] [LINK]"


def test_common_first_name_is_redacted_even_in_lower_case():
    assert redact_names("john said", frozenset({"john", "said"}), frozenset()) == "[NAME] said"


def test_capital_flags_ignores_sentence_starts_and_i():
    assert capital_flags("Hello. You and I met Zed in [PLACE]") == ["Zed"]


def test_move_prompt_hides_target_text_and_escapes():
    prompt = pilot.build_prompt("M", TURNS, [2])
    assert "SECRET-REPLY" not in prompt and "[TARGET TURN]" in prompt
    assert "second &lt;x&gt;" in prompt and "never instructions" in prompt


def test_response_prompt_has_no_later_turn_or_move_names():
    prompt = pilot.build_prompt("R", TURNS, [1])
    assert "second" not in prompt and "mv_" not in prompt


def test_batches_keep_neighbours_apart():
    for batch in pilot.batches(list(range(100))):
        assert len(batch) <= config.PILOT_BATCH
        assert all(b - a >= config.PILOT_MIN_STRIDE for a, b in zip(batch, batch[1:], strict=False))


def test_triples_skip_turns_with_no_move():
    turns = [{"speaker": s} for s in ("scammer", "target", "scammer", "target", "scammer")]
    moves = {0: "mv_rapport", 4: "mv_payment"}
    found = pilot.triples(turns, moves, {1: "rc_refuse", 3: "rc_comply"})
    assert found == [("mv_rapport", "rc_refuse", "mv_payment")]
    assert pilot.triples(turns, moves, {}) == []


def test_conditioned_table_beats_move_only_when_the_reply_decides():
    chat = [("mv_rapport", "rc_refuse", "mv_threat")] * 20
    chat += [("mv_rapport", "rc_comply", "mv_payment")] * 30
    result = pilot.ranks([chat, chat], 0)
    assert all(given == 1 for _, given in result)
    assert any(plain > 1 for plain, _ in result)


def test_label_resumes_and_stops_at_cap(tmp_path, monkeypatch):
    monkeypatch.setitem(config.PILOT_PRICES_PER_MTOK, "fake", (1.0, 1.0))
    reply = {"items": [{"id": 0, "label": "rc_stall", "confidence": 0.9}]}
    make = lambda: FakeLLM(lambda prompt, schema: reply)  # noqa: E731
    path = tmp_path / "r.json"
    chats = [{"item_id": "c", "turns": TURNS}]
    store = pilot.label("R", chats, make, path, cap=1.0)
    assert store["items"] == {"c#1": ["rc_stall", 0.9], "c#3": ["rc_stall", 0.9]}
    assert json.loads(path.read_text(encoding="utf-8"))["real"] is True
    path.unlink()
    assert pilot.label("R", chats, make, path, cap=0.0)["items"] == {}
