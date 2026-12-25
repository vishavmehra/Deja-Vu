"""Table half of FakeStore (technical-doc section 3.2). Tests only."""

from __future__ import annotations

import copy
import logging
from collections import Counter
from dataclasses import replace
from typing import Any, get_args

from adapters.meko.records import (
    BenchmarkRow,
    EdgeRow,
    Family,
    GraphVersionRow,
    Source,
    StartRow,
)
from core.taxonomy import MOVES
from core.types import Assignment, Entity, check_schema_version, from_dict, to_dict

log = logging.getLogger(__name__)


def checked(record: Any) -> Any:
    """Version-check and copy, so callers never share mutable state with the store."""
    check_schema_version(record.schema_version)
    return copy.deepcopy(record)


def validated(record: Any) -> Any:
    """`checked` for writes: also refuses a move name outside the 12 (flow 12.4)."""
    from_dict(type(record), to_dict(record))
    return checked(record)


def check_turn_moves(moves: list[dict]) -> None:
    if any(name not in MOVES for turn in moves for name in turn):
        raise ValueError("unknown move name in turn moves")


class FakeTables:
    def __init__(self) -> None:
        self._families: dict[str, Family] = {}
        self._edges: dict[tuple, EdgeRow] = {}
        self._starts: dict[tuple, StartRow] = {}
        self._counted: set[tuple] = set()  # (row key, idempotency key)
        self._entities: dict[str, Entity] = {}
        self._graph_versions: dict[tuple[str, int], GraphVersionRow] = {}
        self._assignments: dict[str, Assignment] = {}
        self._taken: dict[str, str] = {}  # assign_id -> session_id
        self._bench: dict[tuple, BenchmarkRow] = {}
        self._skipped: set[tuple[str, str]] = set()  # (kind, record id) refused on load

    def _skip(self, kind: str, record_id: str) -> None:
        """Report a stored record that was refused. Never log its content."""
        if (kind, record_id) not in self._skipped:
            self._skipped.add((kind, record_id))
            log.warning("skipped a bad stored record: kind=%s id=%s", kind, record_id)

    def skipped_counts(self) -> dict[str, int]:
        return dict(Counter(kind for kind, _ in self._skipped))

    def upsert_family(self, family: Family, agent_id: str) -> None:
        self._families.setdefault(family.family_id, checked(family))

    def list_families(self) -> list[Family]:
        return [checked(f) for f in self._families.values()]

    def upsert_edge(self, delta: EdgeRow, key: str, agent_id: str) -> None:
        validated(delta)
        pk = (delta.family_id, delta.from_move, delta.to_move, delta.response_class)
        if (pk, key) in self._counted:
            return
        self._counted.add((pk, key))
        old = self._edges.get(pk) or replace(delta, count=0, shared_count=0, weighted_count=0.0)
        self._edges[pk] = replace(
            old,
            count=max(0, old.count + delta.count),
            shared_count=max(0, old.shared_count + delta.shared_count),
            weighted_count=max(0.0, old.weighted_count + delta.weighted_count),
        )

    def list_edges(self, family: str | None = None) -> list[EdgeRow]:
        return [checked(e) for e in self._edges.values() if family in (None, e.family_id)]

    def upsert_start(self, delta: StartRow, key: str, agent_id: str) -> None:
        validated(delta)
        pk = (delta.family_id, delta.move)
        if (pk, key) in self._counted:
            return
        self._counted.add((pk, key))
        old = self._starts.get(pk)
        self._starts[pk] = delta if old is None else replace(old, count=old.count + delta.count)

    def list_starts(self, family: str | None = None) -> list[StartRow]:
        return [checked(s) for s in self._starts.values() if family in (None, s.family_id)]

    def put_entity(self, entity: Entity, agent_id: str) -> None:
        new = checked(entity)
        old = self._entities.get(new.entity_id, replace(new, sessions=[]))
        sessions = list(dict.fromkeys([*old.sessions, *new.sessions]))
        self._entities[new.entity_id] = replace(old, sessions=sessions)

    def add_entity_session(self, entity_id: str, session_id: str, agent_id: str) -> None:
        sessions = self._entities[entity_id].sessions
        if session_id not in sessions:
            sessions.append(session_id)

    def list_entities(self, session_id: str | None = None) -> list[Entity]:
        return [
            checked(e)
            for e in self._entities.values()
            if session_id is None or session_id in e.sessions
        ]

    def add_graph_version(self, row: GraphVersionRow, agent_id: str) -> None:
        self._graph_versions.setdefault((row.family_id, row.version), checked(row))

    def list_graph_versions(self, family: str | None = None) -> list[GraphVersionRow]:
        rows = [r for r in self._graph_versions.values() if family in (None, r.family_id)]
        return [checked(r) for r in sorted(rows, key=lambda r: r.version)]

    def create_assignment(self, assignment: Assignment, agent_id: str) -> None:
        self._assignments.setdefault(assignment.assign_id, validated(assignment))

    def list_assignments(self, family: str | None = None) -> list[Assignment]:
        return [checked(a) for a in self._assignments.values() if family in (None, a.family_id)]

    def list_open_assignments(self, decoy_id: str | None = None) -> list[Assignment]:
        return [
            checked(a)
            for a in self._assignments.values()
            if a.assign_id not in self._taken and decoy_id in (None, a.decoy_id)
        ]

    def take_assignment(self, assign_id: str, session_id: str, agent_id: str) -> bool:
        if assign_id not in self._assignments:
            raise KeyError(assign_id)
        return self._taken.setdefault(assign_id, session_id) == session_id

    def add_benchmark_row(self, row: BenchmarkRow, agent_id: str) -> None:
        if row.source not in get_args(Source):
            raise ValueError(f"benchmark source must be real or simulated, not {row.source!r}")
        key = (row.run_id, row.condition, row.metric, row.source)
        self._bench.setdefault(key, checked(row))

    def list_benchmark_rows(
        self, source: Source | None = None, run_id: str | None = None
    ) -> list[BenchmarkRow]:
        return [
            checked(r)
            for r in self._bench.values()
            if source in (None, r.source) and run_id in (None, r.run_id)
        ]
