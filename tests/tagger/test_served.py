"""Serve-aware training: clause negatives and calibration on the score the checker serves."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from core import config
from core.taxonomy import MOVES, MV_ISOLATE, MV_PAYMENT, MV_THREAT
from tagger.model import MoveTagger
from tagger.normalise import normalise
from tagger.served import Platt, served_scores, train_served
from tagger.split import segments
from tagger.train import load_groups, load_split, main
from tests.tagger.test_model import FakeEncoder, toy_rows, write_split

# No move, long enough to be split into sentences and comma clauses.
GENUINE = (
    "Your bank will never ask for the one time code, please keep it safe. "
    "Do not share it with anyone who calls you about your account."
)


class Recorder(FakeEncoder):
    def __init__(self) -> None:
        self.seen: set[str] = set()

    def encode(self, texts: list[str]) -> np.ndarray:
        self.seen.update(texts)
        return super().encode(texts)


def rows() -> list[tuple[str, set[str]]]:
    return [*toy_rows(), (GENUINE, set())]


def parts() -> set[str]:
    return {normalise(p) for p in segments(normalise(GENUINE))[1:]}


def test_default_training_sees_whole_lines_only_and_is_isotonic() -> None:
    encoder = Recorder()
    tagger = MoveTagger.train(encoder, rows(), rows(), seed=7)
    assert parts() and not parts() & encoder.seen
    assert all(isinstance(c, IsotonicRegression) for c in tagger.calibrators.values())


def test_serve_aware_uses_the_checkers_splitter_for_negatives() -> None:
    encoder = Recorder()
    train_served(encoder, rows(), list(range(len(rows()))), seed=7)
    assert parts() <= encoder.seen


def test_a_part_is_never_a_positive() -> None:
    """A line with a move adds its parts as negatives only for the moves it lacks."""
    long_scam = (
        "Send the money to this account today, without delay. Do not tell anyone about this call."
    )
    data = [*rows(), *((f"{long_scam} {i}", {MV_ISOLATE, MV_PAYMENT}) for i in range(8))]
    tagger = train_served(FakeEncoder(), data, list(range(len(data))), seed=7)
    assert isinstance(tagger.units[MV_THREAT], float) is False
    assert tagger.meta["part_negatives"][MV_ISOLATE] < tagger.meta["part_negatives"][MV_THREAT]


def test_served_scores_are_the_checkers_maximum_over_parts() -> None:
    tagger = MoveTagger.train(FakeEncoder(), rows(), [], seed=7)  # no calibrators: raw
    lines = [normalise(GENUINE)]
    expected = tagger.tag_many(lines, max_sentences=config.CHECK_MAX_SENTENCES)[0]
    np.testing.assert_allclose(served_scores(tagger, [GENUINE])[0], [expected[m] for m in MOVES])


@pytest.mark.parametrize("kind,cls", [("platt", Platt), ("isotonic", IsotonicRegression)])
def test_calibration_option(kind: str, cls: type, tmp_path: Path) -> None:
    tagger = train_served(FakeEncoder(), rows(), list(range(len(rows()))), seed=7, calibration=kind)
    assert set(tagger.calibrators) == {MV_PAYMENT, MV_THREAT}
    assert all(type(c) is cls for c in tagger.calibrators.values())
    assert (tagger.meta["serve_aware"], tagger.meta["calibration"]) == (True, kind)
    probs = tagger.tag("send money now")
    assert probs[MV_PAYMENT] > 0.5 > probs[MV_THREAT]
    tagger.save(tmp_path / "head.joblib")
    assert MoveTagger.load(tmp_path / "head.joblib", FakeEncoder()).tag("send money now") == probs


def test_platt_is_strictly_increasing() -> None:
    raw = np.linspace(0.01, 0.99, 50)
    out = Platt().fit(raw, (raw > 0.6).astype(int)).predict(raw)
    assert np.all(np.diff(out) > 0)


def test_groups_align_with_rows(tmp_path: Path) -> None:
    write_split(tmp_path / "train", "conv")
    groups = load_groups(tmp_path, "train")
    assert len(groups) == len(load_split(tmp_path, "train"))
    assert len(set(groups)) == 1  # one conversation, one fold


def test_cli_refuses_to_overwrite_the_shipped_head_or_to_ignore_calibration(tmp_path: Path) -> None:
    for argv in (["--serve-aware"], ["--calibration", "platt"]):
        with pytest.raises(SystemExit):
            main(["--data", str(tmp_path), *argv])
