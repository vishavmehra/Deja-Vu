"""Coverage-guided assignment (technical-doc section 5.6, design-doc section 7).

Reads edge counts from the store, asks ``core.coverage`` which (move, response class)
arm each decoy should try next, and writes one ``Assignment`` per decoy.

The store exposes no gap output, so gaps come from the edge table (section 7.3 fallback).
"""

from __future__ import annotations

import random
from typing import Any, Literal

from adapters.meko.store import Store
from core import config, coverage
from core.types import SCHEMA_VERSION, Assignment, ResponseClass, to_dict

AGENT_ID = "strategist"

# Persona consistency (content.md section 3): previous class -> classes it cannot turn into.
_BLOCKED_AFTER: dict[ResponseClass, set[ResponseClass]] = {"rc_comply": {"rc_refuse"}}


def _arm_table(store: Store, family: str) -> dict[coverage.Arm, tuple[float, float]]:
    """Beta posterior per arm from every session's edge counts, not only shared ones.

    For an arm (move, response class): each distinct next move was once a new
    transition (success); every other sighting revealed nothing new (failure).
    """
    seen: dict[coverage.Arm, tuple[int, int]] = {}  # arm -> (distinct next moves, sightings)
    for edge in store.list_edges(family):
        if edge.count > 0:
            arm = (edge.from_move, edge.response_class)
            distinct, total = seen.get(arm, (0, 0))
            seen[arm] = (distinct + 1, total + edge.count)
    return {
        arm: (config.THOMPSON_ALPHA0 + distinct, config.THOMPSON_BETA0 + total - distinct)
        for arm, (distinct, total) in seen.items()
    }


def _allowed_arms(previous: ResponseClass | None) -> list[coverage.Arm]:
    blocked = _BLOCKED_AFTER.get(previous, set())
    return [arm for arm in coverage.ARMS if arm[1] not in blocked]


def run(
    store: Store,
    rng: random.Random,
    *,
    n_assignments: int,
    decoy_ids: list[str],
    families: list[str],
    mode: Literal["thompson", "uniform"] = "thompson",
    round_id: str,
) -> dict[str, Any]:
    """Assign the first ``n_assignments`` decoys, taking families in turn.

    ``propensity`` is the chance of the (move, response class) arm given that family.
    Idempotent by ``round_id``: stored rows win and are returned unchanged.
    Result: ``{"round_id", "mode", "assignments": [dict], "written": int}``.
    """
    if mode not in ("thompson", "uniform"):
        raise ValueError(f"unknown mode: {mode!r}")
    if not families:
        raise ValueError("families is empty")
    if len(set(decoy_ids)) != len(decoy_ids) or not 0 <= n_assignments <= len(decoy_ids):
        raise ValueError("need distinct decoy_ids, at least n_assignments of them")

    decoys = decoy_ids[:n_assignments]
    ids = {decoy: f"as:{round_id}:{decoy}" for decoy in decoys}
    stored = {a.assign_id: a for a in store.list_assignments()}
    # This round's rows are left out, so a re-run sees the same history.
    # Assumes list_assignments returns oldest first: the last row per decoy wins.
    this_round = set(ids.values())
    previous = {
        a.decoy_id: a.response_class for a in stored.values() if a.assign_id not in this_round
    }
    tables = {family: _arm_table(store, family) for family in families}

    rows: list[Assignment] = []
    written = 0
    for index, decoy in enumerate(decoys):
        family = families[index % len(families)]
        allowed = _allowed_arms(previous.get(decoy))
        # Every decoy is drawn, stored or not, so a half-finished round resumes identically.
        if mode == "thompson":
            move, rc, propensity = coverage.choose_assignment(tables[family], rng, allowed)
        else:
            move, rc, propensity = coverage.choose_uniform(rng, allowed)
        assign_id = ids[decoy]
        row = stored.get(assign_id)
        if row is None:
            gaps = {g.arm: g.reason for g in coverage.gap_list(tables[family], allowed)}
            why = "gap" if mode == "thompson" else "uniform baseline, not gap-driven; arm history"
            row = Assignment(
                schema_version=SCHEMA_VERSION,
                assign_id=assign_id,
                decoy_id=decoy,
                family_id=family,
                move=move,
                response_class=rc,
                propensity=propensity,
                reason=f"{family} {why}: {gaps[move, rc]}",
            )
            store.create_assignment(row, AGENT_ID)
            written += 1
        rows.append(row)

    assignments = [to_dict(row) for row in rows]
    store.write_trace(
        f"strategist:{round_id}",
        AGENT_ID,
        {"round_id": round_id, "mode": mode, "assignments": assignments},
    )
    return {"round_id": round_id, "mode": mode, "assignments": assignments, "written": written}
