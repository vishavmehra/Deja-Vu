"""The smaller steps of one benchmark run: budget, guards, output."""

from __future__ import annotations

import io
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from agents.checker import GENUINE_CLASS
from bench import report
from bench.counting import CountingStore
from bench.dryrun import LABEL
from bench.experiments import CONDITIONS
from bench.metrics import Row
from core import config
from tools import seed_negatives

AGENT_ID = "bench"
_TABLES = {
    "next_top1": "R1",
    "tagger_macro_f1": "R2",
    "false_alarm_rate": "R3",
    "detection_rate": "R3",
    "context_tokens_per_lookup": "S2",
}


class _Labelled(io.TextIOBase):
    """Puts the dry-run label in front of every line that does not carry it yet."""

    def __init__(self, out: TextIO) -> None:
        self.out, self.at_start = out, True

    def write(self, text: str) -> int:
        for line in text.splitlines(keepends=True):
            if self.at_start and not line.startswith(f"[{LABEL}]"):
                self.out.write(f"[{LABEL}] ")
            self.out.write(line)
            self.at_start = line.endswith("\n")
        return len(text)

    def flush(self) -> None:
        self.out.flush()


@contextmanager
def labelled(dry: bool) -> Iterator[None]:
    """In a dry run, everything printed says so (the runner's lines too)."""
    if not dry:
        yield
        return
    with redirect_stdout(_Labelled(sys.stdout)):
        yield


def budget(quick: bool, max_sessions: int | None, n_seeds: int = 1) -> tuple[int, int]:
    """(decoys, rounds) per condition and seed. The budget is a TOTAL over both."""
    total = config.BENCH_QUICK_SESSIONS if quick else config.SESSIONS_TARGET
    total = total if max_sessions is None else min(total, max_sessions)
    total //= n_seeds
    per_condition = total if quick else total // len(CONDITIONS)
    decoys = min(config.BENCH_QUICK_DECOYS if quick else config.DECOYS_PER_ROUND, per_condition)
    if decoys < 1:
        raise ValueError("session budget too small: no condition would get a session")
    return decoys, per_condition // decoys


def stop_if_partial(condition: str, summaries: Sequence[dict]) -> None:
    """flow.md 12.1: a run with a skipped step stops; no figure comes from part of a run."""
    skipped = [f"round {i}: {', '.join(s['skipped'])}" for i, s in enumerate(summaries)
               if s.get("skipped")]  # fmt: skip
    if skipped:
        raise RuntimeError(
            f"benchmark stopped, {condition} did not finish cleanly ({'; '.join(skipped)}); "
            "no figure is reported for it"
        )


def emit(rows: Sequence[Row], out_dir: Path, dry: bool = False) -> None:
    prefix = f"[{LABEL}] " if dry else ""
    for row in rows:
        print(
            f"{prefix}run_id={row.run_id} seed={row.seed} condition={row.condition} "
            f"metric={row.metric} value={row.value:.4f} n={row.n} "
            f"ci=[{row.ci_low:.4f},{row.ci_high:.4f}] source={row.source}"
        )
    if rows and not dry:
        for path in report.write(rows, out_dir):
            print(f"wrote {path}")


def ensure_genuine_model(store: CountingStore, tagger: Any, path: str | Path) -> None:
    """Seed the genuine-contact models once, so false alarms can be measured."""
    if any(f.scam_class == GENUINE_CLASS for f in store.list_families()):
        return
    try:
        seed_negatives.seed(store, tagger=tagger, now=datetime.now(UTC).isoformat(), path=path)
    except FileNotFoundError:
        print("genuine model not seeded: run python -m tools.make_negative_set first")


def record(store: CountingStore, rows: Sequence[Row], dry: bool) -> None:
    if dry:
        return
    for row in rows:
        store.add_benchmark_row(row, AGENT_ID)


def tables_filled(rows: Sequence[Row]) -> list[str]:
    """The README tables these real rows can fill (evaluation.md 10)."""
    found = {_TABLES.get(r.metric.partition(".")[0]) for r in rows}
    return sorted(found - {None})
