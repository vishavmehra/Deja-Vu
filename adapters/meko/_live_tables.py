"""State half of LiveStore: batched structured records in Meko, folded client side.

There is no SQL tool in a datapack (U-03), so each table row is a write operation:
`{"seq", "op", "k": idempotency key, "a": arguments}`. Rows are buffered and `flush()` saves
ONE memory per (datapack, table): `{"dv_table", "schema_version", "rows"}`. On first use the
store lists every memory and replays the rows in `seq` order. The same `_apply` serves writes
and replay, so "first write wins" and "counted once per key" hold across restarts. Reads never
search (quota) and never touch the network once loaded.

Threads: one re-entrant lock guards state and buffer. `flush()` takes the rows out under it and
sends them outside it, and `refresh()` reads outside it and only folds under it, so a check never
waits behind an upload or another check's read. Only the very first load holds it on the network.

The table rules themselves are reused from `_fake_tables.FakeTables` (pure dict logic), so the
fake and the live store cannot drift apart.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from adapters.meko._fake_tables import FakeTables
from adapters.meko._transport import TRANSIENT_CODES
from adapters.meko.client import NOT_YET_THERE, MekoClient, MekoError
from adapters.meko.records import BenchmarkRow, EdgeRow, Family, GraphVersionRow, StartRow
from core import config
from core.types import (
    SCHEMA_VERSION,
    Assignment,
    Entity,
    Observation,
    check_schema_version,
    from_dict,
    to_dict,
)

log = logging.getLogger(__name__)

STORE_AGENT = "dv-store"
# VERIFY IN MEKO: the real size limit of a memory (NOT IN DOCS)
MAX_ENVELOPE_CHARS = config.MEKO_MAX_ENVELOPE_CHARS


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def locked(method: Callable) -> Callable:
    """Run a method under the store's lock."""

    @wraps(method)
    def run(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return run


class LiveTables(FakeTables):  # _stamp, _visible: _live_ns.Namespaced
    def __init__(self, client: MekoClient | None = None) -> None:
        super().__init__()
        self.client = client or MekoClient()
        self._lock = threading.RLock()
        self._flushing = threading.Lock()  # one flush at a time keeps markers last
        self._loaded = False
        self._read_at: float | None = None  # when the loaded state was asked for
        self._seq = 0
        self._done: set[str] = set()  # idempotency keys already applied
        # (pack, table, writing agent) -> rows; "" for traces, which share one batch
        self._buffer: dict[tuple[str, str, str], list[dict]] = {}
        self._anchors: dict[str, str] = {}  # pack -> working conversation id
        self._observations: dict[str, Observation] = {}
        self._writers: dict[str, str] = {}
        self._superseded: dict[str, str] = {}
        self._memory_ids: dict[str, str] = {}  # obs_id -> Meko memory id
        self._moves: dict[str, list] = {}
        self._markers: dict[str, set[str]] = {}
        self._traces: dict[str, tuple[int, str, dict, int]] = {}  # id -> seq, agent, payload, v

    # --- datapacks (names from docs/env.template.md) ---
    def _pack(self, name: str) -> str:
        """`name` is ops, intel, negatives or a family id. Genuine-contact families (`neg_`,
        tools/seed_negatives.py) live in the negatives pack; other unknown families go to ops."""
        if name.startswith("neg_"):
            name = "negatives"
        value = os.environ.get(f"MEKO_DATAPACK_{name.upper()}", "").strip()
        if value:
            return value
        if name.startswith("fam_"):
            return self._pack("ops")
        raise MekoError(f"MEKO_DATAPACK_{name.upper()} is not set", "no_datapack")

    def _family_packs(self) -> list[str]:
        packs = [
            v.strip()
            for k, v in sorted(os.environ.items())
            if k.startswith("MEKO_DATAPACK_FAM_") and v.strip()
        ]
        return list(dict.fromkeys(packs)) or [self._pack("ops")]

    def _all_packs(self) -> list[str]:
        packs = [self._pack("ops"), self._pack("intel"), *self._family_packs()]
        if os.environ.get("MEKO_DATAPACK_NEGATIVES", "").strip():
            packs.append(self._pack("negatives"))
        return list(dict.fromkeys(packs))

    def _anchor(self, pack: str) -> str:
        """Most tools need a real conversation id: one long-lived conversation per pack."""
        if pack not in self._anchors:
            self._anchors[pack] = self.client.open_conversation(
                pack, "dv-adapter", "dv-adapter", STORE_AGENT
            )
        return self._anchors[pack]

    # --- fold and flush ---
    @locked
    def _load(self) -> None:
        if not self._loaded:
            asked = time.monotonic()
            self._fold(self._fetch())
            self._read_at = asked

    def snapshot_age(self) -> float:
        return float("inf") if self._read_at is None else time.monotonic() - self._read_at

    def _fetch(self) -> list[dict]:
        """Every saved row. Network only, no state read or written, so no lock is needed."""
        rows: list[dict] = []
        packs = self._all_packs()
        if self.client.current_purpose == "check" and self._loaded:
            # A check refresh leaves out the intel pack (entities and check traces, which a
            # check never reads), so public checks do not make later checks slower. A first
            # load reads everything, or intel would stay missing.
            needed = {self._pack("ops"), *self._family_packs()}
            if os.environ.get("MEKO_DATAPACK_NEGATIVES", "").strip():
                needed.add(self._pack("negatives"))
            packs = [p for p in packs if p in needed]
        for pack in packs:
            for text in self._listing(pack):
                if not text.startswith('{"dv_table"'):
                    continue  # per-observation memories and Meko's own extracted facts
                envelope = json.loads(text)
                check_schema_version(envelope["schema_version"])
                rows += envelope["rows"]
        return rows

    def _listing(self, pack: str) -> list[str]:
        """One pack's memories. Under a deadline the transport tries once, so a transient
        failure is retried here, once, if at least as long as it took is still left."""
        anchor, started = self._anchor(pack), time.monotonic()
        try:
            return self.client.memories(pack, anchor)
        except MekoError as error:
            left = self.client.remaining()  # None: the transport has already retried
            if left is None or error.code not in TRANSIENT_CODES:
                raise
            if left <= time.monotonic() - started:
                raise
            return self.client.memories(pack, anchor)

    @locked
    def _fold(self, rows: list[dict]) -> None:
        """Apply fetched rows. Rows already applied are skipped, so any order of calls works."""
        for row in sorted(filter(self._visible, rows), key=lambda r: r["seq"]):
            self._seq = max(self._seq, row["seq"])
            # a newer schema still refuses the whole load (technical-doc 3.4)
            for arg in row["a"]:
                if isinstance(arg, dict) and "schema_version" in arg:
                    check_schema_version(arg["schema_version"])
            try:
                self._apply(row)
            except KeyError:
                pass  # its parent row was never flushed
            except ValueError:  # one bad record (unknown move name) is refused alone
                self._skip(row["op"], dumps(row["k"]))
        self._loaded = True

    @locked
    def _next_seq(self) -> int:
        """Increases within a process and, being clock based, across processes."""
        self._seq = max(self._seq + 1, time.time_ns())
        return self._seq

    def _apply(self, row: dict) -> bool:
        done = dumps([row["op"], row["k"]])
        if done in self._done:
            return False
        getattr(self, f"_do_{row['op']}")(row["seq"], *row["a"])
        self._done.add(done)
        return True

    @locked
    def _write(
        self, agent_id: str, table: str, pack_name: str, op: str, key: Any, *args: Any
    ) -> None:
        self._load()
        row = {"seq": self._next_seq(), "op": op, "k": key, "a": list(args), "by": agent_id}
        row = json.loads(dumps(self._stamp(row)))  # exactly what a reload will see
        if self._apply(row):
            # one batch of traces per flush: a decision turn per agent would cost turn quota
            group = "" if table == "trace" else agent_id
            self._buffer.setdefault((self._pack(pack_name), table, group), []).append(row)

    def flush(self) -> None:
        """Markers go last: a session is only marked once everything else is saved."""
        with self._flushing:
            with self._lock:
                pending, self._buffer = self._buffer, {}
            try:
                traces = self._send_rows(pending)
            finally:
                with self._lock:  # unsent rows go back, ahead of anything written meanwhile
                    for key, rows in pending.items():
                        if rows:
                            self._buffer[key] = rows + self._buffer.get(key, [])
            for pack, rows in traces:
                try:
                    self._trace_turn(pack, rows)
                except MekoError as error:
                    # The rows are saved; only the visible copy is lost. Stopping here would
                    # kill the run. Quota and access refusals still raise.
                    if error.code not in NOT_YET_THERE:
                        raise
                    log.warning("decision-log turn not written: %s", error.code)

    def _send_rows(self, pending: dict) -> list[tuple[str, list[dict]]]:
        """Sends and removes rows from `pending`; returns the trace batches sent."""
        traces: list[tuple[str, list[dict]]] = []
        for pack, table, group in sorted(pending, key=lambda k: k[1] == "marker"):
            rows = pending[(pack, table, group)]
            while rows:
                count = len(rows)
                while count > 1 and len(dumps(rows[:count])) > MAX_ENVELOPE_CHARS:
                    count //= 2
                chunk = rows[:count]
                envelope = {"dv_table": table, "schema_version": SCHEMA_VERSION, "rows": chunk}
                writers = {row["by"] for row in chunk}
                agent_id = writers.pop() if len(writers) == 1 else STORE_AGENT
                self.client.add_memory(
                    pack, self._anchor(pack), agent_id, dumps(envelope), {"dv_table": table}
                )
                del rows[:count]
                if table == "trace":
                    traces.append((pack, chunk))
        return traces

    def _trace_turn(self, pack: str, rows: list[dict]) -> None:
        """One visible decision trace per batch (U-07): no write-trace tool exists."""
        agents = sorted({row["a"][1] for row in rows})
        agent_id = agents[0] if len(agents) == 1 else STORE_AGENT
        ids = [row["a"][0] for row in rows]
        actions = sorted({str(row["a"][2].get("action", "decision")) for row in rows})
        key = f"dv-trace-{rows[0]['seq']}"
        conversation = self.client.open_conversation(pack, key, key, agent_id)
        self.client.add_turn(
            pack,
            conversation,
            agent_id,
            f"decision log {key}",
            dumps({"schema_version": SCHEMA_VERSION, "trace_ids": ids}),
            key,
            reasoning=f"{', '.join(agents)} recorded {len(rows)} decision(s): "
            f"{', '.join(actions)}.",
            plan=[f"Record {i}" for i in ids[:4]],
        )

    @locked
    def _buffered(self) -> int:
        return sum(len(rows) for rows in self._buffer.values())

    # --- tables: public writes ---
    def upsert_family(self, family: Family, agent_id: str) -> None:
        check_schema_version(family.schema_version)
        self._write(
            agent_id,
            "family",
            family.family_id,
            "family",
            family.family_id,
            to_dict(family),
        )

    def upsert_edge(self, delta: EdgeRow, key: str, agent_id: str) -> None:
        check_schema_version(delta.schema_version)
        pk = [delta.family_id, delta.from_move, delta.to_move, delta.response_class, key]
        self._write(agent_id, "edge", delta.family_id, "edge", pk, to_dict(delta), key)

    def upsert_start(self, delta: StartRow, key: str, agent_id: str) -> None:
        check_schema_version(delta.schema_version)
        pk = [delta.family_id, delta.move, key]
        self._write(agent_id, "start", delta.family_id, "start", pk, to_dict(delta), key)

    def put_entity(self, entity: Entity, agent_id: str) -> None:
        check_schema_version(entity.schema_version)
        key = [entity.entity_id, sorted(entity.sessions)]
        self._write(agent_id, "entity", "intel", "entity", key, to_dict(entity))

    def add_entity_session(self, entity_id: str, session_id: str, agent_id: str) -> None:
        key = [entity_id, session_id]
        self._write(
            agent_id, "entity_session", "intel", "entity_session", key, entity_id, session_id
        )

    def add_graph_version(self, row: GraphVersionRow, agent_id: str) -> None:
        check_schema_version(row.schema_version)
        key = [row.family_id, row.version]
        self._write(agent_id, "graph_version", "ops", "graph_version", key, to_dict(row))

    def create_assignment(self, assignment: Assignment, agent_id: str) -> None:
        check_schema_version(assignment.schema_version)
        key = assignment.assign_id
        self._write(agent_id, "assignment", "ops", "assignment", key, to_dict(assignment))

    def take_assignment(self, assign_id: str, session_id: str, agent_id: str) -> bool:
        self._write(agent_id, "assignment", "ops", "take", assign_id, assign_id, session_id)
        return self._taken[assign_id] == session_id

    def add_benchmark_row(self, row: BenchmarkRow, agent_id: str) -> None:
        check_schema_version(row.schema_version)
        if row.source not in ("real", "simulated"):
            raise ValueError(f"benchmark source must be real or simulated, not {row.source!r}")
        key = [row.run_id, row.condition, row.metric, row.source]
        self._write(agent_id, "benchmark_run", "ops", "benchmark", key, to_dict(row))

    # --- tables: fold ---
    def _do_family(self, seq: int, data: dict) -> None:
        FakeTables.upsert_family(self, from_dict(Family, data), "")

    def _do_edge(self, seq: int, data: dict, key: str) -> None:
        FakeTables.upsert_edge(self, from_dict(EdgeRow, data), key, "")

    def _do_start(self, seq: int, data: dict, key: str) -> None:
        FakeTables.upsert_start(self, from_dict(StartRow, data), key, "")

    def _do_entity(self, seq: int, data: dict) -> None:
        FakeTables.put_entity(self, from_dict(Entity, data), "")

    def _do_entity_session(self, seq: int, entity_id: str, session_id: str) -> None:
        FakeTables.add_entity_session(self, entity_id, session_id, "")

    def _do_graph_version(self, seq: int, data: dict) -> None:
        FakeTables.add_graph_version(self, from_dict(GraphVersionRow, data), "")

    def _do_assignment(self, seq: int, data: dict) -> None:
        FakeTables.create_assignment(self, from_dict(Assignment, data), "")

    def _do_take(self, seq: int, assign_id: str, session_id: str) -> None:
        FakeTables.take_assignment(self, assign_id, session_id, "")

    def _do_benchmark(self, seq: int, data: dict) -> None:
        FakeTables.add_benchmark_row(self, from_dict(BenchmarkRow, data), "")

    # --- tables: reads (rows replay in seq order, so dict order is oldest first) ---
    @locked
    def list_families(self):
        self._load()
        return super().list_families()

    @locked
    def list_edges(self, family: str | None = None):
        self._load()
        return super().list_edges(family)

    @locked
    def list_starts(self, family: str | None = None):
        self._load()
        return super().list_starts(family)

    @locked
    def list_entities(self, session_id: str | None = None):
        self._load()
        return super().list_entities(session_id)

    @locked
    def list_graph_versions(self, family: str | None = None):
        self._load()
        return super().list_graph_versions(family)

    @locked
    def list_assignments(self, family: str | None = None):
        self._load()
        return super().list_assignments(family)

    @locked
    def list_open_assignments(self, decoy_id: str | None = None):
        self._load()
        return super().list_open_assignments(decoy_id)

    @locked
    def list_benchmark_rows(self, source=None, run_id: str | None = None):
        self._load()
        return super().list_benchmark_rows(source, run_id)
