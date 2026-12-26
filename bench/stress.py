"""Stress scenario of docs/performance.md section 6.3: `python -m bench.stress --seed N`.

Long mixed-script fragments, checks submitted together, one injected Meko timeout and one
injected rate-limit error. Checking path only: no language model is called. The learning round
that section 6.3 wants in the background needs one, so it is started separately (see `main`).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import random
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from adapters.meko.store import LiveStore, MekoError, Store, get_store
from agents import checker
from bench.dryrun import refuse_sample_sessions
from bench.manifest import git_commit
from bench.metrics import Row, make_row
from core import config, replies
from core.taxonomy import MOVES
from tagger.model import get_tagger
from tools import seed_lines_eval_en, seed_lines_eval_hi, seed_lines_eval_hl

LANG = "en"
# fault name -> (store method that fails once, MekoError code)
FAULTS = {"timeout": ("list_edges", "timeout"), "rate_limit": ("list_starts", "429")}


@dataclass(frozen=True)
class Check:
    text: str
    order_known: bool  # False: lines shuffled, as separate forwards arrive; True: by move
    fault: str | None = None


@dataclass(frozen=True)
class Outcome:
    check_id: str
    reply: str
    ms: float


class FaultStore:
    """The store interface with one method that fails once. Everything else passes through."""

    def __init__(
        self, inner: Store, fault: str, delay_s: float, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self.inner, self.fault, self.delay_s, self.sleep = inner, fault, delay_s, sleep
        self.fired = False

    def __getattr__(self, name: str) -> Any:
        method, code = FAULTS[self.fault]
        target = getattr(self.inner, name)
        if name != method or self.fired:
            return target

        def fail(*args: Any, **kwargs: Any) -> Any:
            self.fired = True
            if code == "timeout":
                self.sleep(self.delay_s)
            raise MekoError(f"injected {self.fault}", code)

        return fail


def _pool(module: Any) -> list[tuple[int, str]]:
    """(move position, line) for the synthetic templates of one language without placeholders."""
    return [
        (MOVES.index(move), line)
        for move, block in module.MOVES.items()
        for line in block.split("\n")
        if line and "{" not in line
    ]


def plan(seed: int, runs: int = config.BENCH_STRESS_RUNS) -> list[Check]:
    """Every input of the scenario, one group of concurrent checks per run, fixed by the seed."""
    rng = random.Random(f"{seed}:stress")
    sources = [
        (_pool(seed_lines_eval_hi), config.BENCH_STRESS_DEVANAGARI_TURNS),
        (_pool(seed_lines_eval_hl), config.BENCH_STRESS_HINGLISH_TURNS),
        (
            _pool(seed_lines_eval_en),
            config.BENCH_STRESS_TURNS
            - config.BENCH_STRESS_DEVANAGARI_TURNS
            - config.BENCH_STRESS_HINGLISH_TURNS,
        ),
    ]
    unordered = set(rng.sample(range(runs), runs // 2))
    total = runs * config.BENCH_STRESS_CONCURRENT_CHECKS
    faults = dict(zip(rng.sample(range(total), len(FAULTS)), FAULTS, strict=True))
    checks = []
    for i in range(total):
        picked = [item for pool, n in sources for item in rng.sample(pool, n)]
        known = i // config.BENCH_STRESS_CONCURRENT_CHECKS not in unordered
        rng.shuffle(picked)
        if known:  # a script runs through the moves in order; the sort keeps scripts mixed
            picked.sort(key=lambda item: item[0])
        checks.append(Check("\n".join(line for _, line in picked), known, faults.get(i)))
    return checks


def _submit(store: Any, check: Check, check_id: str, tagger: Any) -> Outcome:
    """One check as `POST /check` runs it, timed up to the reply."""
    start = time.perf_counter()
    try:
        with store.purpose("check"), store.deadline(config.CHECK_STORE_BUDGET_S):
            try:
                store.refresh()
            except Exception as error:
                checker.trace_degraded(store, check_id, type(error).__name__, False, None)
                raise
            reply, _ = checker.check(
                check.text,
                LANG,
                store,
                check_id=check_id,
                tagger=tagger,
                order_known=check.order_known,
            )
    except Exception as error:  # the type only: a message could quote the text
        print(f"stress: {check_id} {type(error).__name__}")
        reply = replies.reply("no_match", None, [], LANG, False)
    return Outcome(check_id, reply, (time.perf_counter() - start) * 1000)


def peak_rss_mb() -> float:
    """Peak resident size of this process, from the operating system."""
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t) for name in ("peak", "now", "a", "b", "c", "d", "e", "f")
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    counters = Counters(cb=ctypes.sizeof(Counters))
    ok = kernel.K32GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak / (1024 * 1024)


def _percentile_row(
    run_id: str, seed: int, condition: str, times: list[float], q: int, rng: np.random.Generator
) -> Row:
    reps = rng.choice(times, size=(config.BOOTSTRAP_SAMPLES, len(times)))
    tail = (1 - config.CI_LEVEL) / 2
    low, high = np.quantile(np.percentile(reps, q, axis=1), [tail, 1 - tail])
    value = float(np.percentile(times, q))
    return make_row(run_id, seed, condition, f"check_p{q}_ms", value, len(times),
                    float(low), float(high))  # fmt: skip


def run_stress(
    store: Store,
    tagger: Any = None,
    *,
    seed: int,
    run_id: str,
    runs: int = config.BENCH_STRESS_RUNS,
    timeout_s: float = config.BENCH_STRESS_INJECTED_TIMEOUT_S,
    background_round: bool = False,
) -> tuple[list[Row], dict[str, bool]]:
    """Run the scenario and return (rows, pass conditions).
    `background_round` is the operator's word that a learning round is running; it only
    labels the rows. The inputs are synthetic templates, so the rows say `simulated`.
    """
    start = time.perf_counter()
    tagger = tagger or get_tagger()
    tagger.tag_many(["warm-up"])
    load_ms = (time.perf_counter() - start) * 1000
    store.warm()
    refuse_sample_sessions(store.list_conversations(), store.list_assignments())

    checks = plan(seed, runs)
    ids = [f"{run_id}-{i}" for i in range(len(checks))]
    # one wrapper per failing check, so the fault hits that check and no other
    wrapped = [FaultStore(store, c.fault, timeout_s) if c.fault else store for c in checks]
    outcomes: list[Outcome] = []
    with ThreadPoolExecutor(config.BENCH_STRESS_CONCURRENT_CHECKS) as pool:
        for first in range(0, len(checks), config.BENCH_STRESS_CONCURRENT_CHECKS):
            together = threading.Barrier(config.BENCH_STRESS_CONCURRENT_CHECKS)

            def one(i: int, together: threading.Barrier = together) -> Outcome:
                together.wait()
                return _submit(wrapped[i], checks[i], ids[i], tagger)

            outcomes += pool.map(one, range(first, first + config.BENCH_STRESS_CONCURRENT_CHECKS))
            store.flush()  # after the replies, as the API does; not safe to run twice at once

    injected = [i for i, c in enumerate(checks) if c.fault]
    for i in injected:  # the retry: the same check id again, without the fault
        _submit(store, checks[i], ids[i], tagger)
    store.flush()

    traces = store.list_traces(prefix=f"{run_id}-")
    written = Counter(t.trace_id for t in traces)
    degraded = {t.trace_id for t in traces if t.payload.get("degraded")}
    unplanned = len(degraded - {ids[i] for i in injected})
    safe = replies.reply("no_match", None, [], LANG, False)
    models = len(store.list_families())
    edge_rows = max(Counter(e.family_id for e in store.list_edges()).values(), default=0)
    rss = peak_rss_mb()

    times = [o.ms for o in outcomes]
    background = "operator-started" if background_round else "none"
    condition = f"stress;store={type(store).__name__};background={background}"
    rng = np.random.default_rng(seed)
    rows = [_percentile_row(run_id, seed, condition, times, q, rng) for q in (50, 95)]
    for metric, value, n in (
        ("check_max_ms", max(times), len(times)),
        *((f"{checks[i].fault}_check_ms", outcomes[i].ms, 1) for i in injected),
        ("tagger_load_ms", load_ms, 1),
        ("unplanned_degraded", unplanned, len(checks)),
        ("duplicate_traces", sum(n - 1 for n in written.values()), len(checks)),
        ("models", models, 1),
        ("max_edge_rows_per_family", edge_rows, models),
        ("peak_rss_mb", rss, 1),
    ):
        rows.append(make_row(run_id, seed, condition, metric, value, n))

    passed = {
        "models_setting": models == config.BENCH_STRESS_MODELS,
        "background_round": background_round,
        # a degraded check skips the work, so its time proves nothing
        "p95_within_budget": float(np.percentile(times, 95)) <= config.CHECK_BUDGET_S * 1000
        and not unplanned,
        "safe_reply_on_failure": all(
            wrapped[i].fired and outcomes[i].reply == safe for i in injected
        ),
        "failure_recorded": all(ids[i] in degraded for i in injected),
        "no_duplicate_writes": all(written[i] == 1 for i in ids),
        "memory_under_budget": rss < config.BENCH_STRESS_MEMORY_BUDGET_MB
        and edge_rows <= config.BENCH_STRESS_MAX_EDGE_ROWS,
    }
    return rows, passed


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bench.stress")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--background-round",
        action="store_true",
        help="you have started a learning round of "
        f"{config.BENCH_STRESS_BACKGROUND_DECOYS} decoys in another "
        "terminal (python -m orchestrate.runner --rounds 1 --seed N)",
    )
    args = parser.parse_args(argv)
    refused = "refused: stress timings need live Meko, never the test fake store (I-14)"
    test_env = os.environ.get("DV_ENV") == "test"  # first: the fake raises outside pytest
    if test_env or not isinstance(store := get_store(), LiveStore):
        sys.exit(refused)
    now = datetime.now(UTC)
    print(
        f"date={now.isoformat()} machine={platform.platform()} commit={git_commit()} "
        "store=live Meko"
    )
    rows, passed = run_stress(
        store,
        seed=args.seed,
        run_id=f"stress-s{args.seed}-{now:%Y%m%dT%H%M%SZ}",
        background_round=args.background_round,
    )
    for row in rows:
        print(
            f"schema_version={row.schema_version} run_id={row.run_id} seed={row.seed} "
            f"condition={row.condition} metric={row.metric} value={row.value:.4f} n={row.n} "
            f"ci=[{row.ci_low:.4f},{row.ci_high:.4f}] source={row.source}"
        )
    for name, ok in passed.items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    if not all(passed.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
