"""Move tagger (technical-doc section 5.2): frozen encoder, one logistic unit per move,
per-label isotonic calibration.

Encoder: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0),
pinned to the revision below. Confirmed on its Hugging Face API on 2026-12-24.
"""

import logging
import random
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Final, Protocol

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from core import config
from core.taxonomy import MOVES
from core.types import Move
from tagger.normalise import normalise
from tagger.split import tiers

_LOG: Final = logging.getLogger(__name__)

ENCODER_NAME: Final = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ENCODER_REVISION: Final = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
HEAD_PATH: Final = Path(__file__).resolve().parents[1] / "models" / "tagger_head.joblib"


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """One row per text."""
        ...


class SentenceEncoder:
    """The real encoder, on CPU. Imported lazily because torch is slow to load."""

    def __init__(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        # ponytail: one process-wide thread. On a busy CPU torch's default spin-waits (seconds
        # per turn). Raise it if bulk tagging on an idle machine becomes the bottleneck.
        torch.set_num_threads(1)

        self._model = SentenceTransformer(ENCODER_NAME, revision=ENCODER_REVISION, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts,
            batch_size=config.TAGGER_ENCODE_BATCH,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


def fit_unit(x: np.ndarray, y: np.ndarray, seed: int) -> LogisticRegression | float:
    """One move's logistic unit, or the constant label when `y` has one class."""
    if y.min() == y.max():
        return float(y[0])
    unit = LogisticRegression(
        alpha=config.TAGGER_HEAD_ALPHA,
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )
    return unit.fit(x, y)


class MoveTagger:
    """`units[move]` is a fitted classifier, or a constant when training had one class.

    `calibrators` holds an entry only for moves with enough calibration examples.
    """

    def __init__(
        self,
        encoder: Encoder,
        units: dict[Move, LogisticRegression | float],
        calibrators: dict[Move, IsotonicRegression],
        meta: dict[str, object] | None = None,
    ) -> None:
        self.encoder = encoder
        self.units = units
        self.calibrators = calibrators
        self.meta = meta or {}  # what trained this head; empty for heads saved without it

    @classmethod
    def train(
        cls,
        encoder: Encoder,
        train: Sequence[tuple[str, set[str]]],
        calib: Sequence[tuple[str, set[str]]],
        seed: int,
        meta: dict[str, object] | None = None,
    ) -> "MoveTagger":
        """Fit the head on `train` and the calibrators on `calib`: (text, moves) pairs.

        `meta` describes the data; line counts and the encoder revision are added to it.
        """
        rows = list(train)
        random.Random(seed).shuffle(rows)
        x = encoder.encode([normalise(text) for text, _ in rows])
        units: dict[Move, LogisticRegression | float] = {}
        for move in MOVES:
            y = np.array([move in moves for _, moves in rows], dtype=int)
            units[move] = fit_unit(x, y, seed)

        meta = {
            **(meta or {}),
            "train_lines": len(train),
            "calib_lines": len(calib),
            "encoder_revision": ENCODER_REVISION,
        }
        tagger = cls(encoder, units, {}, meta)
        if calib:
            raw = tagger._raw([text for text, _ in calib])
            for i, move in enumerate(MOVES):
                y = np.array([move in moves for _, moves in calib], dtype=int)
                if config.TAGGER_MIN_CALIB_POSITIVES <= y.sum() < len(y):
                    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    tagger.calibrators[move] = iso.fit(raw[:, i], y)
        return tagger

    def _raw(self, texts: Sequence[str]) -> np.ndarray:
        x = self.encoder.encode([normalise(t) for t in texts])
        columns = [
            np.full(len(texts), unit) if isinstance(unit, float) else unit.predict_proba(x)[:, 1]
            for unit in (self.units[move] for move in MOVES)
        ]
        return np.column_stack(columns)

    def tag_many(
        self, texts: Sequence[str], max_sentences: int = config.TAGGER_MAX_EXTRA_SENTENCES
    ) -> list[dict[Move, float]]:
        """One result per turn. A long turn gets, per move, the highest calibrated
        probability over the whole text, its sentences and their clauses (tagger/split.py).
        `max_sentences` bounds the parts tagged on top of the whole turns."""
        if not texts:
            return []
        turns = [[text] for text in texts]
        budget = max_sentences
        # Every turn's sentences before any turn's clauses, so a budget cut drops clauses first.
        for tier in zip(*(tiers(text) for text in texts), strict=True):
            for turn, extra in zip(turns, tier, strict=True):
                turn.extend(extra[:budget])
                budget -= len(extra[:budget])
        # One encode call for everything: the encoder batches it.
        probs = self._raw([part for parts in turns for part in parts])
        for i, move in enumerate(MOVES):
            if move in self.calibrators:
                probs[:, i] = self.calibrators[move].predict(probs[:, i])
        ends = np.cumsum([len(parts) for parts in turns])[:-1]
        return [
            {move: float(best[i]) for i, move in enumerate(MOVES)}
            for best in (rows.max(axis=0) for rows in np.split(probs, ends))
        ]

    def tag(self, text: str) -> dict[Move, float]:
        return self.tag_many([text])[0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "encoder": ENCODER_NAME,
                "revision": ENCODER_REVISION,
                "units": self.units,
                "calibrators": self.calibrators,
                "meta": self.meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, encoder: Encoder) -> "MoveTagger":
        """Load a head written by `save`. joblib runs code on load: trusted files only."""
        bundle = joblib.load(path)
        if (bundle["encoder"], bundle["revision"]) != (ENCODER_NAME, ENCODER_REVISION):
            raise ValueError(f"{path} was trained on a different encoder; retrain the head")
        return cls(encoder, bundle["units"], bundle["calibrators"], bundle.get("meta"))


@lru_cache(maxsize=1)
def get_tagger() -> MoveTagger:
    """The process-wide tagger; encoder and head are loaded on first use."""
    if not HEAD_PATH.exists():
        raise FileNotFoundError(f"{HEAD_PATH} not found; run: python -m tagger.train")
    tagger = MoveTagger.load(HEAD_PATH, SentenceEncoder())
    _LOG.info("model loaded: %s@%s", ENCODER_NAME, ENCODER_REVISION)  # once per process
    return tagger


def tag(text: str) -> dict[Move, float]:
    """Calibrated probability of each of the 12 moves in one turn."""
    return get_tagger().tag(text)


def tag_many(texts: Sequence[str]) -> list[dict[Move, float]]:
    return get_tagger().tag_many(texts)
