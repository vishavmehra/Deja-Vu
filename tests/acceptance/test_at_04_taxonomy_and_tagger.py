"""AT-04 Taxonomy and tagger. Needs the real trained head and, for calibration, gold data."""

from pathlib import Path

import pytest

from core import config
from core.taxonomy import MOVES, RESPONSE_CLASSES
from tagger.model import ENCODER_NAME, HEAD_PATH, get_tagger
from tagger.train import load_split
from tests.acceptance._support import ARREST, ARREST_MOVES, ROOT
from tests.tagger.test_calibration import expected_calibration_error

GOLD = ROOT / "data" / "gold"  # only the calib split is read here


def _encoder_cached() -> bool:
    from huggingface_hub import constants

    return (Path(constants.HF_HUB_CACHE) / f"models--{ENCODER_NAME.replace('/', '--')}").is_dir()


needs_model = pytest.mark.skipif(
    not (HEAD_PATH.exists() and _encoder_cached()),
    reason="needs models/tagger_head.joblib and the encoder in the local Hugging Face cache",
)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)


def test_at_04_taxonomy_is_twelve_moves_and_six_classes() -> None:
    """AT-04 (P0-4): the 12-move taxonomy the five expected moves come from."""
    assert len(set(MOVES)) == 12 and len(set(RESPONSE_CLASSES)) == 6
    assert set(ARREST_MOVES) <= set(MOVES)


@needs_model
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Seed-set tagger head: on the Appendix A forward only mv_authority and "
        "mv_accusation clear TAG_MIN (block_verify, isolate and threat do not). Needs a "
        "head trained on real gold data."
    ),
)
def test_at_04_appendix_a_forward_gets_the_five_moves(offline: None) -> None:
    """AT-04: "Tag the Appendix A forward -> The five expected moves are above TAG_MIN"."""
    probs = get_tagger().tag(ARREST)
    assert [m for m in ARREST_MOVES if probs[m] <= config.TAG_MIN] == []


@needs_model
@pytest.mark.skipif(
    not any((GOLD / "calib").glob("*.jsonl")),
    reason="no gold calibration split: data/gold/calib/ holds no *.jsonl yet",
)
def test_at_04_calibration_on_the_gold_split(offline: None) -> None:
    """AT-04: "calibration test passes" (ECE per move at most ECE_MAX on gold calib)."""
    rows = load_split(GOLD, "calib")
    assert rows
    tagged = get_tagger().tag_many([text for text, _ in rows])
    errors = {
        move: expected_calibration_error([p[move] for p in tagged], [move in m for _, m in rows])
        for move in MOVES
    }
    assert {m: round(e, 3) for m, e in errors.items() if e > config.ECE_MAX} == {}
