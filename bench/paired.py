"""Comparison rows of the reduced benchmark, from the saved transcripts of shared_on cells.

`python -m bench.paired transcripts_shared_on_s11_n96.json [...]` prints the tables. Offline:
no model and no store. The rules are M, H1, H2, H3 and C0 of Addendum 2 to the review of the
reduced plan. Each is read per cell, at round 6 and at the cell's last round, and no
significance is claimed. Cells of different sizes are never set side by side.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from bench.counting import round_of
from bench.dryrun import refuse_sample_sessions
from bench.metrics import MEAN_SEED, EvalTurn, Item, Row, make_row
from bench.paired_rows import SIMULATED, coverage_rows, reading_rows
from bench.readme_tables import paired_tables
from bench.transcripts import _Replay
from core import config

EXPLORATORY_SEEDS = {7}  # shown, never counted in "k of n cells" (amendments 1 and 2)


def paired_rows(path: str | Path, run_id: str = "paired") -> list[Row]:
    """The rows of one cell."""
    return _read(path, run_id)[0]


def compare_seeds(paths: Sequence[str | Path], run_id: str = "paired") -> list[Row]:
    """The rows of every cell, and in how many cells H1 and H2 held."""
    read = [_read(path, run_id) for path in paths]
    seeds = [seed for _, seed, _ in read]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"one file per seed; got seeds {seeds}")
    if len({size for _, _, size in read}) > 1:
        sizes = ", ".join(f"seed {s}: {r} rounds, {c} chats" for _, s, (r, c) in read)
        raise ValueError(
            f"cells of different sizes are never averaged or counted together: {sizes}"
        )
    rows = [r for found, _, _ in read for r in found]
    rounds = read[0][2][0]
    for rule in ("h1", "h2"):
        held = [
            r.value
            for r in rows
            if r.condition.startswith(f"{rule}_held;")
            and r.metric == f"held@r{rounds:02d}"
            and r.seed not in EXPLORATORY_SEEDS
        ]
        if held:
            name = f"{rule}_cells;{SIMULATED}"
            rows.append(make_row(run_id, MEAN_SEED, name, "cells_held", sum(held), len(held)))
    return rows


def _read(path: str | Path, run_id: str) -> tuple[list[Row], int, tuple[int, int]]:
    """The rows of one file, its seed, and its size (rounds, chats)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["condition"] != "shared_on":
        raise ValueError("the comparison is read from a shared_on cell only")
    saved = _Replay(data)
    refuse_sample_sessions(saved.sessions)
    sessions = [s for s in saved.sessions if s.family_hint and s.assign_id]
    shared = [o for o in saved.shared if o.kind == "transition" and o.status == "shared"]
    if missing := [o.obs_id for o in shared if o.obs_id not in saved.promoted_round]:
        raise ValueError(
            f"{len(missing)} shared observations have no promotion round in `promoted_round` "
            f"(first: {missing[0]}); per-round corroborated coverage cannot be rebuilt"
        )
    truth = {tuple(x) for x in data["truth"]}
    if not truth or not sessions:
        raise ValueError("the saved cell has no truth graph or no chats")
    items = [
        Item(sid, family, tuple(EvalTurn(text, top, frozenset(t)) for text, top, t in turns))
        for sid, family, turns in data["items"]
    ]
    seed, rounds = data["seed"], data["rounds"]
    extra = "demonstration on one seed, not evidence;" if seed in EXPLORATORY_SEEDS else ""

    def row(condition: str, metric: str, value: float, n: int, *bounds: float) -> Row:
        name = f"{condition};{extra}{SIMULATED}"
        return make_row(run_id, seed, name, metric, value, n, *bounds)

    rows = [row("cov_chats", "chats", len(sessions), len(sessions))]
    homes: dict[str, set] = {}
    for s in sessions:
        homes.setdefault(s.decoy_id, set()).add(s.family_hint)
    left = sum(len(f) > 1 for f in homes.values())
    rows.append(row("cov_left_family", "decoys_left_family", left, len(homes)))
    for index in range(rounds):
        so_far = [s for s in sessions if round_of(s.assign_id) <= index]
        ids = {s.session_id for s in so_far}
        promoted = [
            o for o in shared if saved.promoted_round[o.obs_id] <= index and o.session_id in ids
        ]
        tag = f"r{index + 1:02d}"
        rows += coverage_rows(so_far, promoted, truth, tag, row)
        if index + 1 in (config.BENCH_EARLY_ROUND, rounds):
            rows += reading_rows(so_far, promoted, truth, items, tag, seed, run_id, row)
    return rows, seed, (rounds, len(sessions))


def main(argv: Sequence[str] | None = None) -> None:
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        sys.exit("usage: python -m bench.paired <transcripts_shared_on_*.json> ...")
    print(paired_tables(compare_seeds(paths)))


if __name__ == "__main__":
    main()
