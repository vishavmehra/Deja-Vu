"""Serve-aware training of the move head (trial; off unless `--serve-aware`).

The checking plane serves, per move, the highest score over a line, its sentences and their
comma clauses (tagger/split.py). Here the head is trained and calibrated that way too: the
parts of every line are negatives for the moves the line lacks, and each calibrator is fitted
on out-of-fold served scores.
"""

from collections.abc import Sequence
from typing import Final

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from core import config
from core.taxonomy import MOVES
from core.types import Move
from tagger.model import ENCODER_REVISION, Encoder, MoveTagger, fit_unit
from tagger.normalise import normalise
from tagger.split import segments

FOLDS: Final = 5  # folds for the out-of-fold scores the calibrators are fitted on
_EPS: Final = 1e-6  # keeps the logit finite


class Platt:
    """A logistic curve on the logit of the raw score: strictly increasing, no plateaus."""

    def fit(self, raw: np.ndarray, y: np.ndarray) -> "Platt":
        self.curve = LogisticRegression(max_iter=1000).fit(self._logit(raw), y)
        if self.curve.coef_[0, 0] <= 0:  # else "max over parts" no longer commutes with it
            raise ValueError("raw score does not rise with the label; cannot calibrate")
        return self

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return self.curve.predict_proba(self._logit(raw))[:, 1]

    @staticmethod
    def _logit(raw: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw, dtype=float), _EPS, 1 - _EPS)
        return np.log(p / (1 - p)).reshape(-1, 1)


class _Cached:
    """Encodes each distinct text once."""

    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder
        self.vectors: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        if missing := list(dict.fromkeys(t for t in texts if t not in self.vectors)):
            self.vectors.update(zip(missing, self.encoder.encode(missing), strict=True))
        return np.stack([self.vectors[t] for t in texts])


def _lines(text: str) -> list[str]:
    """The lines of one message as agents/checker.py hands them to the tagger."""
    return [line for raw in text.splitlines() if (line := normalise(raw))]


def served_scores(tagger: MoveTagger, texts: Sequence[str]) -> np.ndarray:
    """One row per message, one column per move: what the checking plane compares with TAG_MIN
    (raw scores when the tagger has no calibrators)."""
    out = np.zeros((len(texts), len(MOVES)))
    for i, text in enumerate(texts):
        # One call per message: the part budget is per call.
        for probs in tagger.tag_many(_lines(text), max_sentences=config.CHECK_MAX_SENTENCES):
            out[i] = np.maximum(out[i], [probs[m] for m in MOVES])
    return out


def _labels(rows: Sequence[tuple[str, set[str]]]) -> np.ndarray:
    return np.array([[m in moves for m in MOVES] for _, moves in rows], dtype=int)


def _fit_units(
    encoder: Encoder, rows: Sequence[tuple[str, set[str]]], seed: int
) -> tuple[dict[Move, LogisticRegression | float], dict[Move, int]]:
    """One unit per move on whole lines plus, as negatives only, the parts of the lines that
    lack the move. A part never inherits a positive label: that would need a judge."""
    x = encoder.encode([normalise(text) for text, _ in rows])
    y = _labels(rows)
    parts, owner = [], []
    for i, (text, _) in enumerate(rows):
        for line in _lines(text):
            extra = segments(line)[1:]
            parts += [normalise(p) for p in extra]
            owner += [i] * len(extra)
    xp = encoder.encode(parts) if parts else x[:0]
    owner_of = np.array(owner, dtype=int)
    units: dict[Move, LogisticRegression | float] = {}
    negatives: dict[Move, int] = {}
    for j, move in enumerate(MOVES):
        keep = y[owner_of, j] == 0
        negatives[move] = int(keep.sum())
        target = np.concatenate([y[:, j], np.zeros(negatives[move], dtype=int)])
        units[move] = fit_unit(np.vstack([x, xp[keep]]), target, seed)
    return units, negatives


def train_served(
    encoder: Encoder,
    rows: Sequence[tuple[str, set[str]]],
    groups: Sequence[object],
    seed: int,
    calibration: str = "platt",
    meta: dict[str, object] | None = None,
) -> MoveTagger:
    """Fit units and calibrators on `rows` (train and calibration lines together). Lines of one
    group (one brief or conversation) always fall in the same fold."""
    if calibration not in ("platt", "isotonic"):
        raise ValueError(f"unknown calibration {calibration!r}")
    cached = _Cached(encoder)
    scores = np.zeros((len(rows), len(MOVES)))
    for fit, held in GroupKFold(FOLDS).split(rows, groups=list(groups)):
        units, _ = _fit_units(cached, [rows[i] for i in fit], seed)
        scores[held] = served_scores(MoveTagger(cached, units, {}), [rows[i][0] for i in held])
    units, negatives = _fit_units(cached, rows, seed)
    y = _labels(rows)
    calibrators: dict[Move, IsotonicRegression | Platt] = {}
    for j, move in enumerate(MOVES):
        if config.TAGGER_MIN_CALIB_POSITIVES <= y[:, j].sum() < len(rows):
            curve = (
                Platt()
                if calibration == "platt"
                else IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            )
            calibrators[move] = curve.fit(scores[:, j], y[:, j])
    meta = {
        **(meta or {}),
        "serve_aware": True,
        "calibration": calibration,
        "folds": FOLDS,
        "fit_lines": len(rows),
        "part_negatives": negatives,
        "encoder_revision": ENCODER_REVISION,
    }
    return MoveTagger(encoder, units, calibrators, meta)
