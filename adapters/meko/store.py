"""The typed store interface every agent codes against (technical-doc section 7.1).

Contract for every implementation:
- every write takes `agent_id` and is idempotent, keyed by the id of the thing written:
  a repeated call changes nothing (first write wins);
- there are no delete methods and nothing is edited in place;
- every record carries `schema_version`; a higher unknown version is refused (ValueError).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from adapters.meko._transport import TRANSIENT_CODES as TRANSIENT_CODES  # public: runner
from adapters.meko._transport import MekoError as MekoError  # public: callers catch it
from adapters.meko.records import (
    BenchmarkRow,
    EdgeRow,
    Family,
    GraphVersionRow,
    LearningGap,
    Marker,
    SearchHit,
    SearchMeta,
    Source,
    StartRow,
    TraceRecord,
)
from core.types import Assignment, Entity, Move, Observation, Session


class Store(ABC):
    last_search: tuple[SearchMeta, ...] = ()  # one per datapack of the latest `search`

    # --- conversations ---
    @abstractmethod
    def save_conversation(self, session: Session, agent_id: str) -> None: ...

    @abstractmethod
    def list_conversations(
        self, family: str | None = None, missing_marker: Marker | None = None
    ) -> list[Session]:
        """`family` matches Session.family_hint."""

    @abstractmethod
    def get_conversation(self, session_id: str) -> Session | None: ...

    @abstractmethod
    def set_turn_moves(
        self, session_id: str, moves: list[dict[Move, float]], agent_id: str
    ) -> None:
        """One dict per turn. Later reads of the session carry these moves."""

    @abstractmethod
    def set_marker(self, session_id: str, marker: Marker, agent_id: str) -> None:
        """Call last, after every other write for the session has succeeded."""

    # --- memory ---
    @abstractmethod
    def add_private(self, obs: Observation, agent_id: str) -> str:
        """`obs.status` must be "private". Returns obs_id."""

    @abstractmethod
    def promote(self, obs_ids: list[str], agent_id: str) -> list[str]:
        """Verifier only (I-11). Adds a shared record `<obs_id>:shared` superseding each
        private one and returns the shared ids. Quarantined ids are skipped."""

    @abstractmethod
    def quarantine(self, obs_ids: list[str], agent_id: str) -> list[str]:
        """Adds `<obs_id>:quarantined` superseding each record. Returns the new ids."""

    @abstractmethod
    def list_observations(
        self,
        family: str | None = None,
        status: str | None = None,
        kind: str | None = None,
        include_superseded: bool = False,
    ) -> list[Observation]:
        """Current records only, unless `include_superseded`."""

    @abstractmethod
    def search(
        self, query: str, datapack: str | None = None, agent_id: str | None = None
    ) -> list[SearchHit]:
        """Best first. Private memory is visible only to the `agent_id` that wrote it.
        Sets `last_search`."""

    @abstractmethod
    def search_knowledge(
        self, query: str, datapack: str | None = None, agent_id: str | None = None
    ) -> list[SearchHit]:
        """Uploaded documents (advisories) only, best first."""

    @abstractmethod
    def learning_gaps(self, datapack: str | None = None) -> list[LearningGap]:
        """Meko's own report of what the memory answers badly (U-02), per datapack. May be
        empty: the caller then computes gaps from the edge table (technical-doc 7.3)."""

    # --- tables (technical-doc section 3.2) ---
    @abstractmethod
    def upsert_family(self, family: Family, agent_id: str) -> None: ...

    @abstractmethod
    def list_families(self) -> list[Family]: ...

    @abstractmethod
    def upsert_edge(self, delta: EdgeRow, key: str, agent_id: str) -> None:
        """Add delta's three counts to the edge, once per (edge, key); sum repeats first.

        Keys: the session_id for `count` and `weighted_count`; `shared:<session_id>` for a +1
        to `shared_count`, and `retract:<session_id>` with a negative delta when a promoted
        observation is quarantined. A count never goes below zero."""

    @abstractmethod
    def list_edges(self, family: str | None = None) -> list[EdgeRow]: ...

    @abstractmethod
    def upsert_start(self, delta: StartRow, key: str, agent_id: str) -> None:
        """Add delta.count to the start row, once per (row, key)."""

    @abstractmethod
    def list_starts(self, family: str | None = None) -> list[StartRow]: ...

    @abstractmethod
    def put_entity(self, entity: Entity, agent_id: str) -> None:
        """Insert by entity_id; on a known id only new `sessions` are added."""

    @abstractmethod
    def add_entity_session(self, entity_id: str, session_id: str, agent_id: str) -> None: ...

    @abstractmethod
    def list_entities(self, session_id: str | None = None) -> list[Entity]: ...

    @abstractmethod
    def add_graph_version(self, row: GraphVersionRow, agent_id: str) -> None: ...

    @abstractmethod
    def list_graph_versions(self, family: str | None = None) -> list[GraphVersionRow]:
        """Ordered by version, oldest first."""

    @abstractmethod
    def create_assignment(self, assignment: Assignment, agent_id: str) -> None: ...

    @abstractmethod
    def list_assignments(self, family: str | None = None) -> list[Assignment]: ...

    @abstractmethod
    def list_open_assignments(self, decoy_id: str | None = None) -> list[Assignment]: ...

    @abstractmethod
    def take_assignment(self, assign_id: str, session_id: str, agent_id: str) -> bool:
        """True if `session_id` holds the assignment, False if another session does."""

    @abstractmethod
    def add_benchmark_row(self, row: BenchmarkRow, agent_id: str) -> None:
        """`row.source` must be "real" or "simulated"."""

    @abstractmethod
    def list_benchmark_rows(
        self, source: Source | None = None, run_id: str | None = None
    ) -> list[BenchmarkRow]: ...

    # --- artifacts and knowledge ---
    @abstractmethod
    def put_artifact(self, data: bytes, name: str, agent_id: str) -> str:
        """Returns the content hash."""

    @abstractmethod
    def get_artifact(self, artifact_hash: str) -> bytes:
        """KeyError if unknown."""

    @abstractmethod
    def upload_knowledge(self, path_or_bytes: str | Path | bytes, name: str, agent_id: str) -> str:
        """Returns the document id."""

    # --- decision traces ---
    @abstractmethod
    def write_trace(self, trace_id: str, agent_id: str, payload: dict[str, Any]) -> None:
        """`trace_id` is the check or event id. A `text` or `raw` key anywhere in the
        payload is rejected: raw forwarded text is never traced (owner decision)."""

    @abstractmethod
    def read_trace(self, trace_id: str) -> TraceRecord | None: ...

    @abstractmethod
    def list_traces(self, prefix: str | None = None, limit: int | None = None) -> list[TraceRecord]:
        """Newest first. `prefix` filters on the trace id."""

    # --- batching and quota (no-ops unless the store needs them) ---
    def flush(self) -> None:
        """Save buffered writes. Call at the end of each agent run."""
        return None

    def warm(self) -> None:
        """Load state ahead of the first request."""
        return None

    def refresh(self) -> None:
        """Read what other processes have written since the last load. Call before each check
        and each agent step (technical-doc 7.4, architecture 8.4)."""
        return None

    def snapshot_age(self) -> float:
        """Seconds since the loaded state was last read from Meko (infinity if never). A store
        with no remote calls is always current."""
        return 0.0

    def deadline(self, seconds: float) -> AbstractContextManager[None]:
        """One time limit around everything this thread asks of the store inside the block.
        Remote calls share it and are not retried; running out raises `MekoError`. Limits set
        inside (`refresh`, `search`) can only shorten it. No-op for a store with no remote calls.
        """
        return nullcontext()

    def call_counts(self) -> dict[str, int]:
        """Remote calls made so far, by tool."""
        return {}

    def skipped_counts(self) -> dict[str, int]:
        """Stored records refused on load (bad data, unknown move name), by kind."""
        return {}

    def purpose(self, name: str) -> AbstractContextManager[None]:
        """Count the calls made inside the block as "learn", "check", "console" or "test"."""
        return nullcontext()

    def purpose_counts(self) -> dict[str, dict[str, int]]:
        """Remote calls made so far, by purpose then tool (docs/performance.md section 4.6)."""
        return {}

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.flush()


def __getattr__(name: str) -> Any:
    """Re-export `LiveStore` lazily: live.py imports `Store` from this module."""
    if name == "LiveStore":
        from adapters.meko.live import LiveStore

        return LiveStore
    raise AttributeError(name)


def get_store() -> Store:
    """DV_ENV=test selects the fake (which still refuses to run outside pytest, I-14);
    anything else selects the live store."""
    if os.environ.get("DV_ENV") == "test":
        from adapters.meko.fake import FakeStore

        return FakeStore()
    from adapters.meko.live import LiveStore

    return LiveStore()
