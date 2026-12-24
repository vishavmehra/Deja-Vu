from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from core import config
from core.taxonomy import MOVES, MV_PAYMENT, MV_THREAT
from tagger.model import HEAD_PATH, MoveTagger, get_tagger
from tagger.train import load_split
from tests.tagger.test_model import FakeEncoder, toy_rows

GOLD = Path(__file__).resolve().parents[2] / "data" / "gold"


def expected_calibration_error(probs: Sequence[float], labels: Sequence[bool]) -> float:
    """10 equal bins: size-weighted gap between mean probability and observed frequency."""
    p, y = np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)
    bins = np.minimum((p * 10).astype(int), 9)
    return float(sum(abs(p[bins == b].sum() - y[bins == b].sum()) for b in range(10)) / len(p))


def test_ece_of_known_values() -> None:
    assert expected_calibration_error([1.0, 0.0], [True, False]) == 0.0
    assert expected_calibration_error([0.9, 0.9], [False, False]) == pytest.approx(0.9)


def test_isotonic_brings_calibration_split_within_limit() -> None:
    rows = toy_rows()
    tagger = MoveTagger.train(FakeEncoder(), rows, rows, seed=7)
    assert set(tagger.calibrators) == {MV_PAYMENT, MV_THREAT}
    tagged = tagger.tag_many([t for t, _ in rows])
    for move in MOVES:
        ece = expected_calibration_error([p[move] for p in tagged], [move in m for _, m in rows])
        assert ece <= config.ECE_MAX, move


def test_too_few_positives_are_left_uncalibrated() -> None:
    tagger = MoveTagger.train(FakeEncoder(), toy_rows(), toy_rows(2), seed=7)
    assert tagger.calibrators == {}


@pytest.mark.integration
def test_ece_on_gold_calibration_split() -> None:
    rows = load_split(GOLD, "calib") if GOLD.exists() else []
    if not rows or not HEAD_PATH.exists():
        pytest.skip("no gold calibration split or trained head yet")
    tagged = get_tagger().tag_many([t for t, _ in rows])
    failures = {}
    for move in MOVES:
        labels = [move in m for _, m in rows]
        ece = expected_calibration_error([p[move] for p in tagged], labels)
        if ece > config.ECE_MAX:
            failures[move] = (round(ece, 3), sum(labels))  # error, positive count
    assert not failures
