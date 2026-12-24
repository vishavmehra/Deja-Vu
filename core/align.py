"""Fragment alignment (technical-doc 5.4). Pure: no I/O, and no raw text in the output."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from core import config, replies
from core._chain import MOVE_INDEX, N_RC, effective, moves_present, top_move
from core.script_model import (
    Counts,
    move_occupancy_dist,
    predict_next,
    predict_next_from_set,
    start_dist,
    transition_matrix,
)
from core.taxonomy import RESPONSE_CLASSES
from core.types import SCHEMA_VERSION, Turn, Verdict


def _ordered_score(counts: Counts, family: str, kept: Sequence[Turn], is_start: bool) -> float:
    """Sum of log P(next | current), response class marginalised, plus start if known."""
    rc_counts = effective(counts, family, use_shared=True).sum(axis=(0, 1))
    total = rc_counts.sum()
    freq = rc_counts / total if total > 0 else np.full(N_RC, 1 / N_RC)
    p = sum(
        f * transition_matrix(counts, family, rc)
        for rc, f in zip(RESPONSE_CLASSES, freq, strict=True)
    )
    chain = [MOVE_INDEX[top_move(t)] for t in kept]
    score = float(sum(np.log(p[a, b]) for a, b in zip(chain, chain[1:], strict=False)))
    if is_start:
        score += float(np.log(start_dist(counts, family)[chain[0]]))
    return score


def _unordered_score(counts: Counts, family: str, kept: Sequence[Turn]) -> float:
    """Sum of log P(move appears) over every move present in every kept turn."""
    log_p = np.log(move_occupancy_dist(counts, family))
    return float(sum(log_p[MOVE_INDEX[m]] for t in kept for m in moves_present(t)))


def _has_data(counts: Counts, family: str) -> bool:
    """Whether the family has any corroborated transition to score against."""
    return bool(effective(counts, family, use_shared=True).any())


def align(
    fragment: Sequence[Turn],
    models: Mapping[str, Counts],
    negatives: Mapping[str, Counts],
    *,
    order_known: bool,
    is_start: bool = False,
    graph_version: int = 0,
    check_id: str,
) -> Verdict:
    """Match a forwarded fragment against scam families and genuine-contact models.

    `models` and `negatives` map family_id -> the Counts that hold that family.
    Turns known to be from the target are ignored. A model with no corroborated counts
    is skipped; with no scam model or no genuine-contact model left, nothing can be
    compared and the verdict is `no_match`.
    """
    scam: dict[str, float] = {}
    genuine: dict[str, float] = {}

    def verdict(state: str, family: str | None, score: float, next_moves: list) -> Verdict:
        return Verdict(
            schema_version=SCHEMA_VERSION,
            check_id=check_id,
            state=state,
            family_id=family,
            score=score,
            next_moves=next_moves,
            graph_version=graph_version,
            evidence_obs=[],
            reply_key=replies.STATE_KEYS[state],
            scam_scores=scam,
            genuine_scores=genuine,
        )

    kept = [t for t in fragment if t.speaker != "target" and top_move(t)]
    if not kept:
        return verdict("no_match", None, 0.0, [])

    ordered = order_known and len(kept) > 1

    def score(family: str, counts: Counts) -> float:
        if ordered:
            return _ordered_score(counts, family, kept, is_start)
        return _unordered_score(counts, family, kept)

    scam.update((f, score(f, models[f])) for f in sorted(models) if _has_data(models[f], f))
    genuine.update(
        (g, score(g, negatives[g])) for g in sorted(negatives) if _has_data(negatives[g], g)
    )
    if not scam or not genuine:
        return verdict("no_match", None, 0.0, [])
    best = max(scam, key=scam.__getitem__)
    s = (scam[best] - max(genuine.values())) / len(kept)

    if s >= config.GATE_MATCH:
        state = "match"
    elif s >= config.GATE_NEAR:
        state = "near_match"
    else:
        return verdict("no_match", None, s, [])
    if ordered:  # 5.5: the last confident move
        next_moves = predict_next(models[best], best, top_move(kept[-1]))
    else:  # no meaningful last move: mix over every move present
        present: dict[str, float] = {}
        for t in kept:
            for m in moves_present(t):
                present[m] = max(t.moves[m], present.get(m, 0.0))
        next_moves = predict_next_from_set(models[best], best, present)
    return verdict(state, best, s, next_moves)
