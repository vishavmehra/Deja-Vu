"""Row type, scoring and intervals shared by the harness (docs/evaluation.md sections 6, 7)."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from adapters.meko.records import BenchmarkRow
from core import config
from core.types import Move

MEAN_SEED = -1  # `seed` of a row that averages several seeds
CALIB_PREFIX = "split=calib;"  # starts the condition of every calibration-split row
TOKENISER = "regex-word-punct"  # one tokeniser for every retrieved-text count (section 6.2)
TRUTH_NOTE = "truth is tagger-labelled, simulated, self-authored scripts"
_SHARES = ("next_top1", "next_top3", "detection_rate", "false_alarm_rate")

# (family_id, current turn text, current top move or None) -> moves, most likely first
Predictor = Callable[[str, str, Move | None], Sequence[Move]]


@dataclass(frozen=True, kw_only=True)
class Row(BenchmarkRow):
    """A benchmark row as the harness emits it. `source` has no default (I-8)."""

    metric: str
    value: float
    source: Literal["real", "simulated"]


def make_row(
    run_id: str,
    seed: int,
    condition: str,
    metric: str,
    value: float,
    n: int,
    low: float | None = None,
    high: float | None = None,
    source: str = "simulated",
) -> Row:
    """A row. Without bounds the value is a plain count, so the interval has zero width."""
    return Row(
        run_id=run_id, seed=seed, condition=condition, metric=metric, value=float(value), n=n,
        ci_low=float(value if low is None else low),
        ci_high=float(value if high is None else high), source=source,
    )  # fmt: skip


def shown(row: Row) -> str:
    """The value as text: "7 of 12" for a share over few cases, three decimals otherwise.

    No false alarms is always a count, so "0.000" is never written (section 7.3).
    """
    name = row.metric.partition("@")[0]
    count = row.value * row.n
    share = name in _SHARES and "-minus-" not in row.condition and abs(count - round(count)) < 1e-6
    none_seen = name == "false_alarm_rate" and row.value == 0
    if share and row.n and (row.n < config.BENCH_SMALL_N or none_seen):
        return f"{round(count)} of {row.n}"
    return f"{row.value:.3f}"


@dataclass(frozen=True)
class EvalTurn:
    text: str
    top: Move | None  # the tagger's top move: what a predictor is given
    truth: frozenset  # moves a next-turn guess may hit


@dataclass(frozen=True)
class Item:
    session_id: str
    family: str
    turns: tuple[EvalTurn, ...]


Hits = dict[str, tuple[float, float, int]]  # session_id -> (top1 hits, top3 hits, transitions)


def score(items: Sequence[Item], predictors: Sequence[Predictor]) -> Hits:
    """Next-move hits per session, averaged over `predictors` (isolated decoys: one each)."""
    out: Hits = {}
    for item in items:
        turns = [t for t in item.turns if t.truth]
        hit1 = hit3 = 0.0
        for now, following in zip(turns, turns[1:], strict=False):
            for predict in predictors:
                ranked = predict(item.family, now.text, now.top) if now.top else []
                hit1 += bool(following.truth & set(ranked[:1]))
                hit3 += bool(following.truth & set(ranked[:3]))
        if len(turns) > 1:
            out[item.session_id] = (hit1 / len(predictors), hit3 / len(predictors), len(turns) - 1)
    return out


def bootstrap(pairs: Sequence[tuple[float, float]], rng: random.Random) -> tuple[float, ...]:
    """(value, low, high) of sum(numerator) / sum(denominator), resampling whole sessions."""
    data = np.asarray(pairs, dtype=float)
    n = len(data)
    value = float(data[:, 0].sum() / data[:, 1].sum())
    reps = []
    for _ in range(config.BOOTSTRAP_SAMPLES):
        total = data[rng.choices(range(n), k=n)].sum(axis=0)
        reps.append(total[0] / total[1])
    tail = (1 - config.CI_LEVEL) / 2
    low, high = np.quantile(reps, [tail, 1 - tail])
    return value, float(low), float(high)


def upper_bound_95(errors: int, n: int) -> float:
    """One-sided 95% upper bound: rule of three with no errors, else Wilson (section 7.3)."""
    if errors == 0:
        return min(1.0, 3 / n)
    z = 1.645
    p = errors / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z * z / n))


def count_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))
