"""Retraining is exact, and a head records what it was trained from (tagger/provenance.py)."""

from pathlib import Path

import pytest

from tagger import model, provenance
from tagger.model import MoveTagger
from tagger.train import train_from, verify
from tests.tagger.test_model import FakeEncoder, toy_rows, write_split

ARGS = {"serve_aware": False, "calibration": "isotonic"}


def trained(tmp_path: Path) -> tuple[Path, Path]:
    data, head = tmp_path / "data", tmp_path / "head.joblib"
    write_split(data, "train")
    write_split(data, "calib")
    # write_split makes <data>/train.json; training reads folders or .jsonl
    for split in ("train", "calib"):
        (data / split).mkdir()
        (data / f"{split}.json").rename(data / split / "turns.json")
    train_from(data, FakeEncoder(), seed=7).save(head)
    provenance.write(head, data, 7, ARGS)
    return data, head


def test_same_seed_gives_the_same_head() -> None:
    a, b = (MoveTagger.train(FakeEncoder(), toy_rows(), toy_rows(), seed=7) for _ in range(2))
    assert provenance.differences(a, b) == []
    texts = [t for t, _ in toy_rows()]
    assert a.tag_many(texts) == b.tag_many(texts)


def test_provenance_is_written_and_read_back(tmp_path: Path) -> None:
    data, head = trained(tmp_path)
    read = provenance.read(head)
    assert read == provenance.record(head, data, 7, ARGS)
    assert read["seed"] == 7
    assert read["rows"] == {"train": 24, "calib": 24, "eval": 0}
    assert set(read["data_sha256"]) == {"train/turns.json", "calib/turns.json"}


def test_verify_reproduces_the_head(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, head = trained(tmp_path)
    assert verify(head, FakeEncoder())
    assert "changed since training" not in capsys.readouterr().out


def test_verify_catches_a_changed_normaliser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real failure: normalise.py changed after the head was trained."""
    _, head = trained(tmp_path)
    monkeypatch.setattr(model, "normalise", lambda t: t.replace("money", "cash now please"))
    assert not verify(head, FakeEncoder())
    assert "changed since training: inputs_sha256.train" in capsys.readouterr().out


def test_head_without_provenance_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        provenance.read(tmp_path / "head.joblib")
