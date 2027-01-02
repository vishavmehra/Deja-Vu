"""Comparison rows of the reduced benchmark, from the saved transcripts of one shared_on cell.

`python -m bench.paired transcripts_shared_on_s7_n36.json [...]` prints the tables. Offline:
no model and no store. One decoy, the corroborated shared set and all chats pooled are three
readings of the same chats, so the isolated view is not a separate run.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Sequence
from math import comb
from pathlib import Path

from bench.compare import paired_difference, sightings
from bench.counting import round_of
from bench.dryrun import refuse_sample_sessions
from bench.experiments import move_model, own_counts, shared_counts
from bench.metrics import MEAN_SEED, EvalTurn, Item, Row, bootstrap, make_row, score
from bench.readme_tables import paired_tables
from bench.transcripts import _Replay
from core.script_model import Counts
from core.types import Session

SIMULATED = "simulated, self-authored"
ISOLATED = (
    "isolated view of the same chats (each decoy's own chats only; not a separate run)"  # fmt: skip
)
COVERAGE = "share of script transitions seen, against an automatically labelled truth graph"
HELD_FIXED = "interval over evaluation conversations with the memory held fixed"
POOLED = (
    "interval over evaluation conversations with each trained memory held fixed, so it does "
    "not cover run-to-run variation"
)


def paired_rows(path: str | Path, run_id: str = "paired") -> list[Row]:
    """Coverage per family and round, P1, decoys that left their family, and prediction."""
    return _read(path, run_id)[0]


def compare_seeds(paths: Sequence[str | Path], run_id: str = "paired") -> list[Row]:
    """The rows of every file and, over two or more seeds, the pooled P2 and P2b."""
    read = [_read(path, run_id) for path in paths]
    seeds = [seed for _, _, seed in read]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"one file per seed; got seeds {seeds}")
    rows = [r for found, _, _ in read for r in found]
    return rows + _pooled(read, run_id) if len(read) > 1 else rows


def _read(path: str | Path, run_id: str) -> tuple[list[Row], dict, int]:
    """The rows of one file, its prediction hits by model, and its seed."""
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

    def row(condition: str, metric: str, value: float, n: int, *bounds: float) -> Row:
        return make_row(run_id, seed, f"{condition};{SIMULATED}", metric, value, n, *bounds)

    rows = _coverage(sessions, shared, saved.promoted_round, truth, rounds, row)
    rows.append(row("cov_chats", "chats", len(sessions), len(sessions)))
    predicted, hits = _prediction(sessions, shared, items, seed, run_id, row)
    return rows + predicted, hits, seed


def _sign_p(k: int, n: int) -> float:
    """Exact two-sided sign test for k successes of n fair trials."""
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(k, n - k), n + 1)) / 2**n)


def _pooled(read: Sequence[tuple[list[Row], dict, int]], run_id: str) -> list[Row]:
    """P2 and P2b over all seeds: top-3, shared minus isolated (verdict 4.4)."""

    def row(key: str, metric: str, value: float, n: int, *bounds: float) -> Row:
        return make_row(run_id, MEAN_SEED, f"{key};{SIMULATED}", metric, value, n, *bounds)

    rows = []
    for key, other, note in (
        ("p2", "paired_isolated", "own families only"),
        ("p2b", "paired_isolated_all", "includes families the decoy never met"),
    ):
        # Keyed by seed as well, so equal session ids of two seeds stay separate items.
        first, second = (
            {(seed, sid): h for _, hits, seed in read for sid, h in hits[name].items()}
            for name in ("paired_shared", other)
        )
        label = f"{key}_pooled;shared-minus-{ISOLATED};{note};{POOLED};{SIMULATED}"
        found = paired_difference(first, second, run_id, MEAN_SEED, label)
        rows += [r for r in found if r.metric == "next_top3"]
        if key == "p2b" or not found:
            continue  # P2b has no pass bar
        signs = []
        for _, hits, _ in read:
            mine, theirs = hits["paired_shared"], hits[other]
            total = sum(mine[s][1] - theirs[s][1] for s in set(mine) & set(theirs))
            signs.append(0 if abs(total) < 1e-9 else (1 if total > 0 else -1))
        n, k = len(signs), signs.count(1)
        # A seed with no difference counts as not positive, and the sign test leaves it out.
        untied = n - signs.count(0)
        passed = k == n and rows[-1].ci_low > 0
        rows += [
            row("p2_positive", "positive_seeds", k, n),
            row("p2_sign_p", "sign_test_p", _sign_p(k, untied), untied),
            row("p2_pass", "p2_pass", passed, n),
        ]
    return rows


def _seen(chats: Sequence[Session]) -> set:
    return {s.transition for s in sightings(chats)}


def _coverage(sessions, shared, promoted_round, truth, rounds, row) -> list[Row]:
    rows: list[Row] = []
    families = sorted({family for family, _, _ in truth})
    passed = []
    for index in range(rounds):
        tag = f"r{index + 1:02d}"
        so_far = [s for s in sessions if round_of(s.assign_id) <= index]
        ids = {s.session_id for s in so_far}
        backed = {
            (o.family_id, o.payload["from"], o.payload["to"])
            for o in shared
            if promoted_round[o.obs_id] <= index and o.session_id in ids
        }
        for family in families:
            mine = [s for s in so_far if s.family_hint == family]
            true = {t for t in truth if t[0] == family}
            n = len(true)
            held = {
                d: _seen([s for s in mine if s.decoy_id == d]) & true
                for d in sorted({s.decoy_id for s in mine})
            }
            best = max(held, key=lambda d: len(held[d]), default=None)  # ties: first decoy id
            corroborated = backed & true
            shares = [len(h) / n for h in held.values()]

            def add(key, value, metric="coverage", extra="", family=family, n=n, tag=tag):
                name = f"{key};family={family}{extra};{COVERAGE}"
                rows.append(row(name, f"{metric}@{tag}", value, n))

            if best is not None:
                add("cov_decoy_mean", sum(shares) / len(shares), extra=f";{ISOLATED}")
                add("cov_decoy_min", min(shares), extra=f";{ISOLATED}")
                add("cov_decoy_best", max(shares), extra=f";decoy={best};{ISOLATED}")
                add("cov_decoy_max", max(shares), extra=f";{ISOLATED}")
            add("cov_shared", len(corroborated) / n)
            add("cov_pooled", len(_seen(mine) & true) / n)
            best_held = held.get(best, set())
            add("cov_shared_not_best", len(corroborated - best_held), "transitions")
            add("cov_best_uncorroborated", len(best_held - backed), "transitions")
            if index == rounds - 1:
                # P1: strictly above. A family that no decoy chatted in cannot pass.
                passed.append(best is not None and len(corroborated) > len(best_held))
                add("cov_p1", passed[-1], "p1_pass")
    rows.append(row("cov_p1_seed", "p1_pass@final", all(passed), len(passed)))
    homes: dict[str, set] = {}
    for s in sessions:
        homes.setdefault(s.decoy_id, set()).add(s.family_hint)
    left = sum(len(f) > 1 for f in homes.values())
    rows.append(row("cov_left_family", "decoys_left_family", left, len(homes)))
    return rows


def _prediction(sessions, shared, items, seed, run_id, row) -> tuple[list[Row], dict]:
    by_decoy = {
        d: [s for s in sessions if s.decoy_id == d] for d in sorted({s.decoy_id for s in sessions})
    }
    alone = {d: move_model(own_counts(chats)) for d, chats in by_decoy.items()}
    own: dict = {}
    for family in sorted({i.family for i in items}):
        models = [
            alone[d] for d, chats in by_decoy.items() if any(s.family_hint == family for s in chats)
        ]
        if models:
            own |= score([i for i in items if i.family == family], models)
    hits = {
        "paired_shared": score(items, [move_model(shared_counts(sessions, shared))]),
        "paired_isolated": own,
        "paired_isolated_all": score(items, list(alone.values())),
        "paired_none": score(items, [move_model(Counts())]),
        "paired_unfiltered": score(items, [move_model(own_counts(sessions))]),
    }
    labels = {
        "paired_shared": f"shared memory, corroborated;{HELD_FIXED}",
        "paired_isolated": f"{ISOLATED};own families only;{HELD_FIXED}",
        "paired_isolated_all": f"{ISOLATED};includes families the decoy never met;{HELD_FIXED}",
        "paired_none": f"no memory;{HELD_FIXED}",
        "paired_unfiltered": f"all chats, no corroboration filter;{HELD_FIXED}",
    }
    rows = []
    for key, found in hits.items():
        for k, name in ((0, "next_top1"), (1, "next_top3")):
            if found:
                pairs = [(h[k], h[2]) for h in found.values()]
                value, low, high = bootstrap(pairs, random.Random(f"{seed}:{key}:{name}"))
                n = sum(h[2] for h in found.values())
                rows.append(row(f"{key};{labels[key]}", name, value, n, low, high))
    for other, suffix, note in (
        ("paired_isolated", "", "own families only"),
        ("paired_isolated_all", "_all", "includes families the decoy never met"),
    ):
        label = f"paired_difference{suffix};shared-minus-{ISOLATED};{note};{HELD_FIXED};{SIMULATED}"
        rows += paired_difference(hits["paired_shared"], hits[other], run_id, seed, label)
    return rows, hits


def main(argv: Sequence[str] | None = None) -> None:
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        sys.exit("usage: python -m bench.paired <transcripts_shared_on_*.json> ...")
    print(paired_tables(compare_seeds(paths)))


if __name__ == "__main__":
    main()
