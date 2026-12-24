"""Long turns are tagged sentence by sentence as well as whole (tagger/split.py)."""

import numpy as np
import pytest

from core.taxonomy import MOVES, MV_ISOLATE, MV_PAYMENT, MV_THREAT
from tagger.model import MoveTagger
from tagger.split import LONG_TURN_CHARS, MAX_EXTRA_SENTENCES, segments, sentences
from tests.tagger.test_model import FakeEncoder


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Pay now. Police will come! Are you there?", 3),
        ("पैसे भेजिए। पुलिस आएगी।किसी को मत बताना।", 3),
        ("Paise bhejo. Police aayegi? Kisi ko mat batana!", 3),
        ("पैसे भेजिए\nपुलिस आएगी\r\n\nकिसी को मत बताना", 3),
        ("Pay Rs. 2.5 lakh at www.example.com/a?b=1 today", 1),
        ("Pay Rs.500 to Mr. R. Verma, ref no. 42, i.e. today", 1),
        ("रु. 500 भेजिए", 1),
        ("I said no. Then he left.", 2),
    ],
)
def test_sentence_ends(text: str, expected: int) -> None:
    assert len(sentences(text)) == expected


def test_short_or_single_sentence_text_is_only_itself() -> None:
    short = "Pay now. Tell nobody."
    assert len(short) <= LONG_TURN_CHARS
    assert segments(short) == [short]
    long_one = "pay " * LONG_TURN_CHARS
    assert segments(long_one) == [long_one]
    assert segments("") == [""]


class CountingEncoder(FakeEncoder):
    calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return super().encode(texts)


PAY = "kindly transfer the money into this account immediately."
THREAT = "officers from police station will arrest you tonight."
ISOLATE = "keep quiet and never tell anybody inside your family."
HELLO = "good morning dear friend hope your week is going nicely."


@pytest.fixture(scope="module")
def tagger() -> MoveTagger:
    rows = [(PAY, {MV_PAYMENT}), (THREAT, {MV_THREAT}), (ISOLATE, {MV_ISOLATE}), (HELLO, set())]
    return MoveTagger.train(CountingEncoder(), rows * 8, [], seed=7)


def test_long_turn_with_three_moves_yields_all_three(tagger: MoveTagger) -> None:
    text = " ".join([HELLO, PAY, HELLO, THREAT, ISOLATE, HELLO, HELLO])
    whole = dict(zip(MOVES, tagger._raw([text])[0], strict=True))
    probs = tagger.tag(text)
    for move in (MV_PAYMENT, MV_THREAT, MV_ISOLATE):
        assert probs[move] > 0.8
        assert probs[move] >= whole[move]
    assert any(whole[m] < probs[m] for m in (MV_PAYMENT, MV_THREAT, MV_ISOLATE))


def test_short_turn_is_unchanged(tagger: MoveTagger) -> None:
    text = "transfer money. never tell."
    assert list(tagger.tag(text).values()) == list(tagger._raw([text])[0])


def test_tag_many_keeps_order_and_encodes_in_one_batch(tagger: MoveTagger) -> None:
    texts = ["pay", f"{HELLO} {THREAT}", ISOLATE]
    one_by_one = [tagger.tag(t) for t in texts]
    tagger.encoder.calls = 0
    together = tagger.tag_many(texts)
    assert tagger.encoder.calls == 1
    for alone, batched in zip(one_by_one, together, strict=True):
        assert batched == pytest.approx(alone)


def test_extra_sentences_per_call_are_bounded(
    tagger: MoveTagger, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[int] = []
    encode = FakeEncoder.encode

    def counting(texts: list[str]) -> np.ndarray:
        sizes.append(len(texts))
        return encode(tagger.encoder, texts)

    monkeypatch.setattr(tagger.encoder, "encode", counting)
    long_turn = " ".join([PAY, THREAT, ISOLATE])
    result = tagger.tag_many([long_turn] * 100)
    assert len(result) == 100
    assert sizes == [100 + MAX_EXTRA_SENTENCES]

    sizes.clear()
    tagger.tag_many([long_turn] * 100, max_sentences=5)
    assert sizes == [100 + 5]
