"""The rows of one reading of a cell: coverage, then M, H1, H2, H3 and C0 (see bench/paired.py).

Row wording and caveats are copied from Addendum 2 of the review; change them only with it.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence

from bench.compare import paired_difference, sightings
from bench.experiments import move_model, own_counts, shared_counts
from bench.metrics import Row, bootstrap, score
from core import config
from core.script_model import Counts
from core.types import Observation, Session

SIMULATED = "simulated, self-authored"
ISOLATED = (
    "isolated view of the same chats (each decoy's own chats only; not a separate run)"  # fmt: skip
)
COVERAGE = "share of script transitions seen, against an automatically labelled truth graph"
HELD_FIXED = "interval over evaluation conversations with the memory held fixed"
M_ROW = (
    "M, magnitude: pooled decoy observations against the best single decoy of the family, "
    "distinct truth transitions"
)
M_CAVEAT = (
    "the pool contains each decoy's observations, so this ratio cannot be below 1"  # fmt: skip
)
H1_ROW = (
    "H1, trust filter: share of distinct corroborated transitions inside the truth graph, "
    "against the same share for the transitions the filter held back (seen by a decoy, not "
    "corroborated)"
)
H1_CAVEAT = (
    "H1 guards against one decoy's chance mis-tag. It does not guard against a mis-tag the "
    "tagger makes every time; two decoys would agree on it."
)
H2_ROW = (
    "H2, pooling helps prediction: top-3, move model on all decoys' observations minus each "
    "isolated decoy scored on its own families"
)
H3_ISOLATED_ROW = (
    "H3, price of the filter: top-3, corroborated model minus isolated decoy (the old P2)"
)
H3_POOLED_ROW = "H3, price of the filter: top-3, corroborated model minus pooled"
H3_FORECAST = "Forecast recorded now: negative."
C0_ROW = "C0, old P1: corroborated coverage against the best single decoy, per family"
C0_FORECAST = "Forecast recorded now: below the best decoy in every cell."

MakeRow = Callable[..., Row]  # (condition, metric, value, n, *bounds)


def _seen(chats: Sequence[Session]) -> set:
    return {s.transition for s in sightings(chats)}


def _by_decoy(chats: Sequence[Session]) -> dict[str, list[Session]]:
    return {d: [s for s in chats if s.decoy_id == d] for d in sorted({s.decoy_id for s in chats})}


def _backed(promoted: Sequence[Observation]) -> set:
    return {(o.family_id, o.payload["from"], o.payload["to"]) for o in promoted}


def coverage_rows(
    so_far: Sequence[Session], promoted: Sequence[Observation], truth: set, tag: str, row: MakeRow
) -> list[Row]:
    """Per family: one decoy, the corroborated set and all chats pooled, up to one round."""
    rows: list[Row] = []
    backed = _backed(promoted)
    for family in sorted({f for f, _, _ in truth}):
        mine = [s for s in so_far if s.family_hint == family]
        true = {t for t in truth if t[0] == family}
        n = len(true)
        held = {d: _seen(chats) & true for d, chats in _by_decoy(mine).items()}
        best = max(held, key=lambda d: len(held[d]), default=None)  # ties: first decoy id
        corroborated = backed & true
        shares = [len(h) / n for h in held.values()]

        def add(key, value, metric="coverage", extra="", family=family, n=n):
            rows.append(
                row(f"{key};family={family}{extra};{COVERAGE}", f"{metric}@{tag}", value, n)
            )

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
    return rows


def reading_rows(
    so_far: Sequence[Session], promoted: Sequence[Observation], truth: set, items: list,
    tag: str, seed: int, run_id: str, row: MakeRow,
) -> list[Row]:  # fmt: skip
    """M, H1, H2, H3 and the prediction rows on the chats up to one round."""
    rows = _magnitude(so_far, truth, tag, row) + _trust(so_far, promoted, truth, tag, row)
    return rows + _prediction(so_far, promoted, items, tag, seed, run_id, row)


def _magnitude(so_far, truth, tag, row) -> list[Row]:
    rows = []
    for family in sorted({f for f, _, _ in truth}):
        mine = [s for s in so_far if s.family_hint == family]
        true = {t for t in truth if t[0] == family}
        pooled = len(_seen(mine) & true)
        best = max((len(_seen(c) & true) for c in _by_decoy(mine).values()), default=0)
        label = f"family={family};{M_ROW};{M_CAVEAT}"
        rows.append(row(f"m_pooled;{label}", f"transitions@{tag}", pooled, len(true)))
        rows.append(row(f"m_best;{label}", f"transitions@{tag}", best, len(true)))
        if best:
            rows.append(row(f"m_ratio;{label}", f"ratio@{tag}", pooled / best, best))
    return rows


def _trust(so_far, promoted, truth, tag, row) -> list[Row]:
    """H1. The rule is per cell; the per-family shares and the split of the held-back
    transitions are shown beside it with no verdict."""
    holders: defaultdict[tuple, set] = defaultdict(set)
    for decoy, chats in _by_decoy(so_far).items():
        for transition in _seen(chats):
            holders[transition].add(decoy)
    corroborated = _backed(promoted)
    held_back = set(holders) - corroborated
    groups = (
        ("corroborated", corroborated),
        ("held_back", held_back),
        ("one_decoy", {t for t in held_back if len(holders[t]) == 1}),
        ("several_decoys", {t for t in held_back if len(holders[t]) >= 2}),
    )
    rows, cell = [], {}
    for family in ["", *sorted({f for f, _, _ in truth})]:
        label = (f"family={family};" if family else "") + f"{H1_ROW};{H1_CAVEAT}"
        for key, found in groups:
            mine = {t for t in found if not family or t[0] == family}
            n, k = len(mine), len(mine & truth)
            rows.append(row(f"h1_{key};{label}", f"in_truth@{tag}", k / n if n else 0, n))
            if not family:
                cell[key] = (k, n)
    (k, n), (k_back, n_back) = cell["corroborated"], cell["held_back"]
    label = f"{H1_ROW};{H1_CAVEAT}"
    if n and n_back:
        rows.append(row(f"h1_difference;{label}", f"difference@{tag}", k / n - k_back / n_back, n))
    if n < config.BENCH_H1_MIN_CORROBORATED:
        rows.append(row(f"h1_too_few;{label}", f"too_few@{tag}", 1, n))
    held = n >= config.BENCH_H1_MIN_CORROBORATED and n_back > 0 and k / n > k_back / n_back
    return [*rows, row(f"h1_held;{label}", f"held@{tag}", held, n)]


def _prediction(so_far, promoted, items, tag, seed, run_id, row) -> list[Row]:
    by_decoy = _by_decoy(so_far)
    alone = {d: move_model(own_counts(chats)) for d, chats in by_decoy.items()}
    own: dict = {}
    for family in sorted({i.family for i in items}):
        models = [
            alone[d] for d, chats in by_decoy.items() if any(s.family_hint == family for s in chats)
        ]
        if models:
            own |= score([i for i in items if i.family == family], models)
    hits = {
        "paired_shared": score(items, [move_model(shared_counts(so_far, promoted))]),
        "paired_isolated": own,
        "paired_isolated_all": score(items, list(alone.values())),
        "paired_none": score(items, [move_model(Counts())]),
        "paired_unfiltered": score(items, [move_model(own_counts(so_far))]),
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
                rng = random.Random(f"{seed}:{tag}:{key}:{name}")
                value, low, high = bootstrap(pairs, rng)
                n = sum(h[2] for h in found.values())
                rows.append(row(f"{key};{labels[key]}", f"{name}@{tag}", value, n, low, high))

    def difference(key: str, first: str, second: str, wording: str) -> list[Row]:
        # paired_difference names its rows without a round; `row` adds the seed's labels.
        found = paired_difference(hits[first], hits[second], run_id, seed, key)
        name = f"{key};{wording};{HELD_FIXED}"
        return [row(name, f"{r.metric}@{tag}", r.value, r.n, r.ci_low, r.ci_high) for r in found]

    h2 = difference("paired_h2-minus-isolated", "paired_unfiltered", "paired_isolated", H2_ROW)
    rows += h2
    rows += difference(
        "paired_h3-minus-isolated", "paired_shared", "paired_isolated",
        f"{H3_ISOLATED_ROW};{H3_FORECAST}",
    )  # fmt: skip
    rows += difference(
        "paired_h3-minus-pooled", "paired_shared", "paired_unfiltered",
        f"{H3_POOLED_ROW};{H3_FORECAST}",
    )  # fmt: skip
    rows += difference(
        "paired_p2b-minus-isolated", "paired_shared", "paired_isolated_all",
        f"shared-minus-{ISOLATED};includes families the decoy never met",
    )  # fmt: skip
    if top3 := [r for r in h2 if r.metric == f"next_top3@{tag}"]:
        held = top3[0].value > 0 and top3[0].ci_low > 0
        rows.append(row(f"h2_held;{H2_ROW};{HELD_FIXED}", f"held@{tag}", held, top3[0].n))
    return rows
