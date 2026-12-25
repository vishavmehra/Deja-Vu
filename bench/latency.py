"""Latency of tagging one turn and of one full check (docs/performance.md sections 2, 6.2).

Timers live here, never in core/. A full check reads the store (one search each) and writes
a trace, so only the minimum of 20 runs is made: search quota is lifetime.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from agents import checker
from bench.experiments import make_row
from bench.metrics import Item, Row
from core import config

TAG_RUNS = 200  # performance.md section 6
CHECK_RUNS = 20  # performance.md section 6.2: at least 20


def _timed(call: Callable[[], object]) -> float:
    start = time.perf_counter()
    call()
    return (time.perf_counter() - start) * 1000


def _rows(name: str, times: list[float], run_id: str, seed: int, condition: str) -> list[Row]:
    """p50 and p95 in milliseconds, with a bootstrap interval over runs."""
    data = np.array(times)
    rng = np.random.default_rng(seed)
    reps = rng.choice(data, size=(config.BOOTSTRAP_SAMPLES, len(data)))
    tail = (1 - config.CI_LEVEL) / 2
    rows = []
    for q in (50, 95):
        low, high = np.quantile(np.percentile(reps, q, axis=1), [tail, 1 - tail])
        value = float(np.percentile(data, q))
        rows.append(make_row(run_id, seed, condition, f"{name}_p{q}_ms", value, len(data),
                             float(low), float(high)))  # fmt: skip
    return rows


def latency_rows(
    store: object, tagger: object, items: Sequence[Item], *, run_id: str, seed: int,
    load_ms: float | None = None,
) -> list[Row]:  # fmt: skip
    """Inputs are simulated evaluation conversations, so the rows say `simulated`."""
    turns = [t.text for item in items for t in item.turns]
    if not turns:
        print("latency: n=0, not measured")
        return []
    rng = random.Random(f"{seed}:latency")
    tagger.tag_many(turns[:1])  # warm-up: model load is not part of the figure
    picked = rng.choices(turns, k=TAG_RUNS)
    tag_times = [_timed(partial(tagger.tag_many, [t])) for t in picked]

    check_times = []
    for i in range(CHECK_RUNS):
        item = items[i % len(items)]
        text = "\n".join(t.text for t in item.turns)
        check_id = f"{run_id}-latency-{i}"
        check_times.append(
            _timed(partial(checker.check, text, "en", store, check_id=check_id, tagger=tagger))
        )
        # The checker hides failures behind its fixed reply; a failed check writes no trace.
        if store.read_trace(check_id) is None:
            print("latency: a check failed, check latency not measured")
            check_times = []
            break

    inner = getattr(store, "inner", store)
    condition = f"latency;store={type(inner).__name__}"
    rows = _rows("tag_turn", tag_times, run_id, seed, condition)
    if check_times:
        rows += _rows("check", check_times, run_id, seed, condition)
    for name, times in (("tag_turn", tag_times), ("check", check_times)):
        if times:
            rows.append(make_row(run_id, seed, condition, f"{name}_max_ms", max(times), len(times)))
    if load_ms is not None:  # model load, reported separately (performance.md 6.2)
        rows.append(make_row(run_id, seed, condition, "tagger_load_ms", load_ms, 1))
    return rows
