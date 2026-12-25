import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from core.taxonomy import MOVES, MV_PAYMENT, MV_THREAT
from tagger import model
from tagger.model import MoveTagger
from tagger.train import load_split, train_from


class FakeEncoder:
    """Deterministic hashed bag of words; no download."""

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 64))
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, hashlib.sha256(word.encode()).digest()[0] % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def toy_rows(n: int = 8) -> list[tuple[str, set[str]]]:
    rows: list[tuple[str, set[str]]] = []
    for i in range(n):
        rows += [
            (f"send money now {i}", {MV_PAYMENT}),
            (f"police will arrest {i}", {MV_THREAT}),
            (f"good morning friend {i}", set()),
        ]
    return rows


def write_split(folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    turns = [{"speaker": "scammer", "text": t, "moves": sorted(m)} for t, m in toy_rows()]
    turns.append({"speaker": "target", "text": "who is this", "moves": []})
    (folder / f"{name}.json").write_text(json.dumps({"turns": turns}), encoding="utf-8")


def test_tag_returns_all_moves_as_probabilities() -> None:
    tagger = MoveTagger.train(FakeEncoder(), toy_rows(), toy_rows(), seed=7)
    probs = tagger.tag("send money now")
    assert tuple(probs) == MOVES
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert probs[MV_PAYMENT] > 0.5 > probs[MV_THREAT]
    assert tagger.tag_many([]) == []


def test_same_seed_same_output_and_save_load(tmp_path: Path) -> None:
    first = MoveTagger.train(FakeEncoder(), toy_rows(), toy_rows(), seed=7)
    second = MoveTagger.train(FakeEncoder(), toy_rows(), toy_rows(), seed=7)
    assert first.tag("police will arrest") == second.tag("police will arrest")
    first.save(tmp_path / "head.joblib")
    loaded = MoveTagger.load(tmp_path / "head.joblib", FakeEncoder())
    assert loaded.tag("police will arrest") == first.tag("police will arrest")


def test_train_reads_gold_layout_and_skips_target_turns(tmp_path: Path) -> None:
    data = tmp_path / "data" / "gold"
    write_split(data / "train", "gs_toy_001")
    write_split(data / "calib", "gs_toy_002")
    assert len(load_split(data, "train")) == len(toy_rows())
    assert train_from(data, FakeEncoder(), seed=7).tag("send money now")[MV_PAYMENT] > 0.5


def test_model_load_is_logged_once_per_process(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    head = tmp_path / "head.joblib"
    MoveTagger.train(FakeEncoder(), toy_rows(), [], seed=7).save(head)
    monkeypatch.setattr(model, "HEAD_PATH", head)
    monkeypatch.setattr(model, "SentenceEncoder", FakeEncoder)
    model.get_tagger.cache_clear()
    with caplog.at_level("INFO", logger="tagger.model"):
        assert model.get_tagger() is model.get_tagger()
    model.get_tagger.cache_clear()
    assert [r.message.startswith("model loaded") for r in caplog.records] == [True]
