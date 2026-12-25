"""What a run heard from the baselines and the tagger, so that scores recompute later.

Only move ids, probabilities and counts are kept, keyed by a hash of the text: no model,
encoder or language model is needed to replay them.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from adapters.llm.base import LLM
from bench import baselines
from bench.metrics import Predictor
from core.types import Session

RAW = "baseline_raw_llm"


class Answers:
    """Built with nothing it records; built with `dump()` output it replays."""

    def __init__(self, saved: dict | None = None) -> None:
        self.saved = saved
        self._taken: dict[str, tuple[dict, object | None]] = {}

    def predictors(
        self, key: str, sessions: Sequence[Session], encoder: object, llm: LLM | None,
        log: Path | None = None,
    ) -> tuple[dict[str, Predictor], object | None]:  # fmt: skip
        """The baselines for one scoring pass, and the raw-transcript LLM if it took part."""
        if self.saved is not None:
            return _replayed(self.saved.get(key, {"guesses": {}, "lookups": None}))
        live = {
            "baseline_ngram": baselines.bigram(sessions),
            "baseline_pooled": baselines.pooled(sessions, encoder),
        }
        raw = None
        if llm is not None:
            raw = baselines.RawLLM(sessions, encoder, llm, log)
            live[RAW] = raw.predict
        guesses: dict[str, list] = {name: [] for name in live}
        self._taken[key] = (guesses, raw)
        return {n: _recorded(p, guesses[n]) for n, p in live.items()}, raw

    def dump(self) -> dict:
        return {
            key: {
                "guesses": guesses,
                "lookups": None if raw is None else [asdict(x) for x in raw.lookups],
            }
            for key, (guesses, raw) in self._taken.items()
        }


def _recorded(predict: Predictor, out: list) -> Predictor:
    def call(family: str, text: str, top: str | None) -> list[str]:
        out.append(list(predict(family, text, top)))
        return out[-1]

    return call


def _replayed(entry: dict) -> tuple[dict[str, Predictor], object | None]:
    def saved(guesses: list) -> Predictor:
        left = iter(guesses)
        return lambda family, text, top: next(left)

    predictors = {name: saved(g) for name, g in entry["guesses"].items()}
    if entry["lookups"] is None:
        return predictors, None
    lookups = [baselines.Lookup(**x) for x in entry["lookups"]]
    unusable = bool(lookups) and all(x.error for x in lookups)
    return predictors, SimpleNamespace(
        lookups=lookups, unusable=unusable, predict=predictors.get(RAW)
    )


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class SavedTagger:
    """Wraps a tagger and notes its probabilities; without one it answers from the notes."""

    def __init__(
        self, tagger: object | None = None, tags: dict | None = None, meta: dict | None = None
    ) -> None:
        self.tagger = tagger
        self.tags: dict[str, dict] = dict(tags or {})
        self.meta = getattr(tagger, "meta", meta)

    @property
    def encoder(self) -> object | None:
        return getattr(self.tagger, "encoder", None)

    def tag_many(self, texts: Sequence[str]) -> list[dict]:
        if self.tagger is None:
            try:
                return [self.tags[_key(t)] for t in texts]
            except KeyError:
                raise ValueError("the labelled files changed since the saved run") from None
        found = self.tagger.tag_many(list(texts))
        self.tags.update({_key(t): p for t, p in zip(texts, found, strict=True)})
        return found
