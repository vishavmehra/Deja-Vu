"""Latency of tagging one turn and of one full check (docs/performance.md sections 2, 6.2).

Timers live here, never in core/. A full check is timed as `POST /check` runs it: purpose
"check" (no metered decision turn), one deadline, refresh, then the checker. It reads the store
(one search each) and writes a trace, so only the minimum of 20 runs is made: search quota is
lifetime.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from agents import checker
from bench.metrics import Item, Row, make_row
from core import config


def _timed(call: Callable[[], object]) -> float:
    start = time.perf_counter()
    call()
    return (time.perf_counter() - start) * 1000


def _check(
    store: object, text: str, check_id: str, tagger: object
) -> tuple[float, dict[str, float]] | None:
    """Milliseconds for one check as the API makes it, and the trace's time per stage.

    None if it failed or was degraded.
    """
    try:
        with store.purpose("check"):
            start = time.perf_counter()
            with store.deadline(config.CHECK_STORE_BUDGET_S):
                store.refresh()
                checker.check(text, "en", store, check_id=check_id, tagger=tagger)
            elapsed = (time.perf_counter() - start) * 1000
            store.flush()  # after the reply, as the API does; not timed
            trace = store.read_trace(check_id)
    except Exception as error:  # the type only: a message could quote the text
        print(f"latency: {type(error).__name__}")
        return None
    # The checker hides failures behind its fixed reply, and says so in the trace.
    if trace is None or trace.payload.get("degraded"):
        return None
    return elapsed, trace.payload.get("stage_ms", {})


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
    picked = rng.choices(turns, k=config.BENCH_TAG_RUNS)
    tag_times = [_timed(partial(tagger.tag_many, [t])) for t in picked]

    check_times = []
    stages: dict[str, list[float]] = {}  # the checker's own stage_ms, from each trace
    for i in range(config.BENCH_CHECK_RUNS):
        item = items[i % len(items)]
        text = "\n".join(t.text for t in item.turns)
        timed = _check(store, text, f"{run_id}-latency-{i}", tagger)
        if timed is None:
            print("latency: a check failed, check latency not measured")
            check_times, stages = [], {}
            break
        check_times.append(timed[0])
        for stage, ms in timed[1].items():
            stages.setdefault(stage, []).append(ms)

    inner = getattr(store, "inner", store)
    condition = f"latency;store={type(inner).__name__}"
    rows = _rows("tag_turn", tag_times, run_id, seed, condition)
    if check_times:
        rows += _rows("check", check_times, run_id, seed, condition)
    for stage, times in stages.items():  # "align" includes the reads made after the counts
        rows += _rows(f"stage_{stage}", times, run_id, seed, condition)
    for name, times in (("tag_turn", tag_times), ("check", check_times)):
        if times:
            rows.append(make_row(run_id, seed, condition, f"{name}_max_ms", max(times), len(times)))
    if load_ms is not None:  # model load, reported separately (performance.md 6.2)
        rows.append(make_row(run_id, seed, condition, "tagger_load_ms", load_ms, 1))
    return rows
