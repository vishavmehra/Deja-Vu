"""First-order move chain with three-level backoff (technical-doc 5.3 and 5.5)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from core import config
from core._chain import (
    MOVE_INDEX,
    N_MOVES,
    RC_INDEX,
    Counts,
    effective,
    from_rows,
    session_transitions,
    to_rows,
    update_counts,
)
from core.taxonomy import MOVES
from core.types import Move, ResponseClass

__all__ = [
    "Counts",
    "class_dist",
    "from_rows",
    "move_occupancy_dist",
    "next_dist",
    "predict_next",
    "predict_next_from_set",
    "session_transitions",
    "start_dist",
    "to_rows",
    "transition_matrix",
    "update_counts",
]


def _smooth(c: np.ndarray, k: float, prior: np.ndarray) -> np.ndarray:
    """Row-wise (c + k * prior) / (row total + k)."""
    return (c + k * prior) / (c.sum(axis=1, keepdims=True) + k)


def _class_matrix(counts: Counts, scam_class: str | None, use_shared: bool) -> np.ndarray:
    total = np.zeros((N_MOVES, N_MOVES))
    in_class = np.zeros((N_MOVES, N_MOVES))
    for family in sorted(counts.edges):
        c = effective(counts, family, use_shared).sum(axis=2)
        total += c
        if scam_class is not None and counts.classes.get(family) == scam_class:
            in_class += c
    alpha = config.GLOBAL_ALPHA
    p_global = (total + alpha) / (total.sum(axis=1, keepdims=True) + N_MOVES * alpha)
    return _smooth(in_class, config.BACKOFF_K3, p_global)


def transition_matrix(
    counts: Counts, family: str, rc: ResponseClass | None = None, use_shared: bool = True
) -> np.ndarray:
    """P_f(next | current[, rc]) for all 12 current moves; rows sum to 1."""
    c = effective(counts, family, use_shared)
    p_class = _class_matrix(counts, counts.classes.get(family), use_shared)
    p_family = _smooth(c.sum(axis=2), config.BACKOFF_K2, p_class)
    if rc is None:
        return p_family
    return _smooth(c[:, :, RC_INDEX[rc]], config.BACKOFF_K1, p_family)


def class_dist(
    counts: Counts, scam_class: str, move: Move, use_shared: bool = True
) -> dict[Move, float]:
    """P_class(next | move), the level a new family borrows from."""
    row = _class_matrix(counts, scam_class, use_shared)[MOVE_INDEX[move]]
    return dict(zip(MOVES, row.tolist(), strict=True))


def next_dist(
    counts: Counts,
    family: str,
    move: Move,
    rc: ResponseClass | None = None,
    use_shared: bool = True,
) -> dict[Move, float]:
    """P_f(next | move[, rc]) over all 12 moves."""
    row = transition_matrix(counts, family, rc, use_shared)[MOVE_INDEX[move]]
    return dict(zip(MOVES, row.tolist(), strict=True))


def predict_next(
    counts: Counts, family: str, last_move: Move, rc: ResponseClass | None = None
) -> list[tuple[Move, float]]:
    """Top moves after `last_move` with P >= PREDICT_MIN, from shared counts only."""
    dist = next_dist(counts, family, last_move, rc=rc, use_shared=True)
    return _top(dist)


def predict_next_from_set(
    counts: Counts, family: str, move_probs: Mapping[Move, float]
) -> list[tuple[Move, float]]:
    """Next moves for moves whose order is unknown, from shared counts only.

    The mixture of P_f(next | a) over every given move a, weighted by its tag
    probability. Moves already given are dropped (the rest are not renormalised).
    """
    if not move_probs:
        return []
    weights = np.array(list(move_probs.values()))
    rows = transition_matrix(counts, family)[[MOVE_INDEX[m] for m in move_probs]]
    mix = (weights @ rows / weights.sum()).tolist()
    return _top({m: p for m, p in zip(MOVES, mix, strict=True) if m not in move_probs})


def _top(dist: Mapping[Move, float]) -> list[tuple[Move, float]]:
    ranked = sorted(dist.items(), key=lambda item: -item[1])  # stable: ties by taxonomy
    return [(m, p) for m, p in ranked[: config.PREDICT_TOP_K] if p >= config.PREDICT_MIN]


def start_dist(counts: Counts, family: str) -> np.ndarray:
    """P_f(first move), add-alpha smoothed, in taxonomy order."""
    start = counts.starts.get(family, np.zeros(N_MOVES))
    return (start + config.GLOBAL_ALPHA) / (start.sum() + N_MOVES * config.GLOBAL_ALPHA)


def _visits(counts: Counts, family: str, use_shared: bool) -> np.ndarray:
    """How often each move was a turn's chain state in the family."""
    edges = effective(counts, family, use_shared).sum(axis=2)
    outgoing, incoming = edges.sum(axis=1), edges.sum(axis=0)
    if use_shared:
        # Starts have no shared column, so only shared edges are read. A turn with a
        # step on both sides must count once, hence the larger side, not the sum.
        return np.maximum(outgoing, incoming)
    return counts.starts.get(family, np.zeros(N_MOVES)) + incoming


def move_occupancy_dist(counts: Counts, family: str, use_shared: bool = True) -> np.ndarray:
    """How often each move appears in the family's conversations, in taxonomy order.

    Backs off family -> scam class -> global with K2, K3 and GLOBAL_ALPHA. This is what
    5.4 step 3 means by the "stationary move distribution". The mathematical stationary
    distribution of the chain is not used: scripts run from an opening move to payment
    and never return, so the chain is not ergodic and that distribution gives the
    opening moves almost no mass (D-31).
    """
    scam_class = counts.classes.get(family)
    total, in_class = np.zeros(N_MOVES), np.zeros(N_MOVES)
    for other in sorted(set(counts.edges) | set(counts.starts)):
        visits = _visits(counts, other, use_shared)
        total += visits
        if scam_class is not None and counts.classes.get(other) == scam_class:
            in_class += visits
    alpha = config.GLOBAL_ALPHA
    p_global = (total + alpha) / (total.sum() + N_MOVES * alpha)
    p_class = (in_class + config.BACKOFF_K3 * p_global) / (in_class.sum() + config.BACKOFF_K3)
    own = _visits(counts, family, use_shared)
    return (own + config.BACKOFF_K2 * p_class) / (own.sum() + config.BACKOFF_K2)
