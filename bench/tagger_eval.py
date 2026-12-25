"""Tagger macro-F1 per language and expected calibration error per move (evaluation.md 6).

Real gold test turns only; records arrive already loaded. Only scores leave this module.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

import numpy as np

from bench.metrics import Row, make_row
from core import config
from core.taxonomy import MOVES

LANGUAGES = ("en", "hi", "hi-Latn")


def macro_f1(truth: np.ndarray, probs: np.ndarray) -> tuple[float, list[int]]:
    """Mean F1 over the moves that have a positive in `truth`, and which those are."""
    said = probs > config.TAG_MIN
    scored = [i for i in range(truth.shape[1]) if truth[:, i].any()]
    f1 = []
    for i in scored:
        hit = (said[:, i] & truth[:, i]).sum()
        f1.append(2 * hit / (said[:, i].sum() + truth[:, i].sum()))
    return (float(np.mean(f1)) if f1 else 0.0), scored


def ece(truth: np.ndarray, probs: np.ndarray) -> float:
    """One move: |mean probability - observed frequency| over 10 bins, weighted by size."""
    bins = np.minimum((probs * config.BENCH_ECE_BINS).astype(int), config.BENCH_ECE_BINS - 1)
    gap = np.bincount(bins, weights=probs - truth, minlength=config.BENCH_ECE_BINS)
    return float(np.abs(gap).sum() / len(probs))


def _interval(
    sessions: list[np.ndarray], metric: Callable[[np.ndarray], float], rng: random.Random
) -> tuple[float, float, float]:
    """Value and bootstrap interval, resampling whole conversations (not turns)."""
    value = metric(np.concatenate(sessions))
    n = len(sessions)
    reps = [
        metric(np.concatenate([sessions[i] for i in rng.choices(range(n), k=n)]))
        for _ in range(config.BOOTSTRAP_SAMPLES)
    ]
    tail = (1 - config.CI_LEVEL) / 2
    low, high = np.quantile(reps, [tail, 1 - tail])
    return value, float(low), float(high)


def training_source(tagger: object) -> str:
    """What the loaded head says trained it; "unrecorded" for a head that does not say."""
    meta = getattr(tagger, "meta", None)
    if not meta:
        return "unrecorded"
    text = ",".join(f"{k}={meta[k]}" for k in sorted(meta))
    return text.replace("|", "/").replace(";", ",").replace("\n", " ")


def tagger_rows(records: Sequence[dict], tagger: object, run_id: str, seed: int) -> list[Row]:
    """Scammer turns only (the target's and quoted turns are skipped, as in training)."""
    condition = f"tagger;train={training_source(tagger)}"
    print(f"real tagger: train={training_source(tagger)}")
    by_language: dict[str, list[np.ndarray]] = {}
    everything: list[np.ndarray] = []
    for record in records:
        heard = [t for t in record["turns"] if t.get("speaker") != "target" and not t.get("quoted")]
        if not heard:
            continue
        probs = tagger.tag_many([t["text"] for t in heard])
        # one array per conversation: [turn, move, (truth, probability)]
        table = np.array(
            [
                [(m in t.get("moves", []), p.get(m, 0.0)) for m in MOVES]
                for t, p in zip(heard, probs, strict=True)
            ],
            dtype=float,
        )
        everything.append(table)
        langs = np.array([t.get("lang") or record.get("lang", "") for t in heard])
        for language in LANGUAGES:
            if (langs == language).any():
                by_language.setdefault(language, []).append(table[langs == language])

    rows: list[Row] = []

    def add(metric: str, sessions: list, measure: Callable, n: int) -> None:
        value, low, high = _interval(sessions, measure, random.Random(f"{seed}:{metric}"))
        rows.append(make_row(run_id, seed, condition, metric, value, n, low, high, source="real"))

    for language in LANGUAGES:
        sessions = by_language.get(language)
        if not sessions:
            print(f"real tagger {language}: n=0, not measured")
            continue
        joined = np.concatenate(sessions)
        n = len(joined)
        _, scored = macro_f1(joined[..., 0].astype(bool), joined[..., 1])
        left_out = [m for i, m in enumerate(MOVES) if i not in scored]
        if left_out:
            print(f"real tagger {language}: no test positives for {', '.join(left_out)}")
        add(f"tagger_macro_f1.{language}", sessions,
            lambda x: macro_f1(x[..., 0].astype(bool), x[..., 1])[0], n)  # fmt: skip
        add(f"ece_mean.{language}", sessions,
            lambda x: float(np.mean([ece(x[:, i, 0], x[:, i, 1]) for i in range(len(MOVES))])),
            n)  # fmt: skip
        named = f"{condition};no_positives={','.join(left_out)}" if left_out else condition
        rows.append(make_row(run_id, seed, named, f"moves_averaged.{language}",
                             len(scored), n, source="real"))  # fmt: skip
    if everything:
        n = sum(len(t) for t in everything)
        for i, move in enumerate(MOVES):
            add(f"ece.{move}", everything, lambda x, i=i: ece(x[:, i, 0], x[:, i, 1]), n)
    return rows
