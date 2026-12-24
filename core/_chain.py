"""Storage for script-model counts: the Counts record, updates and table rows.

Arrays hold the raw sums that the `edge` and `start` tables hold (technical-doc 3.2).
`weighted_count` is the raw inverse-propensity sum; it is self-normalised when read
(`effective`), so incremental updates and row round trips lose nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core import config
from core.taxonomy import FAMILY_CLASS, MOVES, RESPONSE_CLASSES
from core.types import Move, ResponseClass, Session, Turn

N_MOVES = len(MOVES)
N_RC = len(RESPONSE_CLASSES)
COUNT, SHARED, WEIGHTED = 0, 1, 2  # last axis of an edge array
MOVE_INDEX: dict[str, int] = {m: i for i, m in enumerate(MOVES)}
RC_INDEX: dict[str, int] = {r: i for i, r in enumerate(RESPONSE_CLASSES)}


@dataclass(frozen=True)
class Counts:
    """Per-family counts. Treat as immutable: every update returns a new object."""

    edges: dict[str, np.ndarray] = field(default_factory=dict)  # (from, to, rc, 3)
    starts: dict[str, np.ndarray] = field(default_factory=dict)  # (move,)
    classes: Mapping[str, str] = field(default_factory=lambda: dict(FAMILY_CLASS))


def moves_present(turn: Turn) -> list[Move]:
    """Moves above TAG_MIN, in taxonomy order."""
    return [m for m in MOVES if turn.moves.get(m, 0.0) > config.TAG_MIN]


def top_move(turn: Turn) -> Move | None:
    """The most probable move above TAG_MIN (ties: taxonomy order), else None."""
    present = moves_present(turn)
    return max(present, key=lambda m: turn.moves[m]) if present else None


def _chain_of(session: Session) -> list[Move]:
    """One move per non-target turn that has one; other turns do not advance."""
    return [m for t in session.turns if t.speaker != "target" if (m := top_move(t))]


def session_transitions(session: Session) -> list[tuple[Move, Move, ResponseClass]]:
    """(from_move, to_move, response_class) for each step of the session, repeats kept."""
    chain = _chain_of(session)
    return [(a, b, session.response_class) for a, b in zip(chain, chain[1:], strict=False)]


def update_counts(counts: Counts, session: Session, shared: bool = False) -> Counts:
    """Add one session and return a new Counts.

    Every session feeds `count`, `weighted_count` and the start count (technical-doc 4).
    `shared=True` means the whole session is corroborated: it also feeds `shared_count`.
    Do not call this again to promote a session that is already counted. Promotion adds
    only an edge delta with `shared_count=1` (count and weight 0) to the store.
    """
    family = session.family_hint
    if family is None:
        raise ValueError("session has no family_hint")

    chain = _chain_of(session)
    edges = dict(counts.edges)
    starts = dict(counts.starts)
    if not chain:
        return Counts(edges, starts, counts.classes)

    weight = 1.0 / max(session.propensity, config.PROPENSITY_FLOOR)
    rc = RC_INDEX[session.response_class]
    arr = edges[family].copy() if family in edges else np.zeros((N_MOVES, N_MOVES, N_RC, 3))
    for a, b, _ in session_transitions(session):
        cell = arr[MOVE_INDEX[a], MOVE_INDEX[b], rc]
        cell[COUNT] += 1
        cell[SHARED] += 1 if shared else 0
        cell[WEIGHTED] += weight
    edges[family] = arr

    # `start` has one count column, so it holds uncorroborated sessions too. align reads
    # it only when is_start=True, which the checker never sets in P0, so an
    # uncorroborated session still cannot change what a person is told.
    start = starts[family].copy() if family in starts else np.zeros(N_MOVES)
    start[MOVE_INDEX[chain[0]]] += 1
    starts[family] = start
    return Counts(edges, starts, counts.classes)


def effective(counts: Counts, family: str, use_shared: bool) -> np.ndarray:
    """Self-normalised propensity-weighted counts (from, to, rc).

    The weights are scaled so they sum to the number of observations in the chosen view.
    The shared view gives each shared observation the mean weight of its edge row.
    """
    arr = counts.edges.get(family)
    if arr is None:
        return np.zeros((N_MOVES, N_MOVES, N_RC))
    count, weighted = arr[..., COUNT], arr[..., WEIGHTED]
    n = count
    if use_shared:
        n = arr[..., SHARED]
        weighted = n * np.divide(weighted, count, out=np.zeros_like(count), where=count > 0)
    total = weighted.sum()
    return weighted * (n.sum() / total) if total > 0 else np.zeros_like(count)


def to_rows(counts: Counts) -> dict[str, list[dict[str, Any]]]:
    """JSON-serialisable rows for the `edge` and `start` tables."""
    edge_rows = [
        {
            "family_id": family,
            "from_move": MOVES[a],
            "to_move": MOVES[b],
            "response_class": RESPONSE_CLASSES[r],
            "count": int(arr[a, b, r, COUNT]),
            "shared_count": int(arr[a, b, r, SHARED]),
            "weighted_count": float(arr[a, b, r, WEIGHTED]),
        }
        for family, arr in sorted(counts.edges.items())
        for a, b, r in zip(*np.nonzero(arr.any(axis=-1)), strict=True)
    ]
    start_rows = [
        {"family_id": family, "move": MOVES[i], "count": int(arr[i])}
        for family, arr in sorted(counts.starts.items())
        for i in np.nonzero(arr)[0]
    ]
    return {"edge": edge_rows, "start": start_rows}


def from_rows(
    edge_rows: Iterable[Mapping[str, Any]],
    start_rows: Iterable[Mapping[str, Any]],
    classes: Mapping[str, str] | None = None,
) -> Counts:
    """Rebuild Counts from table rows. `classes` is family_id -> scam_class.

    Rows with the same key are summed, so stored totals and unmerged deltas (such as a
    `shared_count=1` promotion) read the same.
    """
    edges: dict[str, np.ndarray] = {}
    starts: dict[str, np.ndarray] = {}
    for row in edge_rows:
        arr = edges.setdefault(row["family_id"], np.zeros((N_MOVES, N_MOVES, N_RC, 3)))
        arr[
            MOVE_INDEX[row["from_move"]],
            MOVE_INDEX[row["to_move"]],
            RC_INDEX[row["response_class"]],
        ] += (row["count"], row["shared_count"], row["weighted_count"])
    for row in start_rows:
        start = starts.setdefault(row["family_id"], np.zeros(N_MOVES))
        start[MOVE_INDEX[row["move"]]] += row["count"]
    return Counts(edges, starts, dict(FAMILY_CLASS if classes is None else classes))
