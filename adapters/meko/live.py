"""The live Meko store (technical-doc section 7).

Privacy (U-01): Meko's private memory is per ACCOUNT, not per agent. All our agents share one
key, so Meko itself does not hide one decoy's private memory from another. The per-decoy
privacy of this store is our own status filter (`search`), nothing stronger. Saved
conversations are also readable by every member of a datapack.

Writes to tables are buffered: call `flush()` at the end of each agent run (or use the store
as a context manager). `close()`, also run at exit, flushes what is left.

A server should call `warm()` at start-up: the first read otherwise loads all state inside a
request, with the long learning-plane timeouts.

Raw text goes to Meko only as the transcript of a decoy session (`save_conversation`) and
inside artifacts the caller builds; never in memories, traces or table rows.
"""

from __future__ import annotations

import atexit
import copy
import hashlib
import json
import logging
import mimetypes
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

from adapters.meko._fake_tables import check_turn_moves, checked, validated
from adapters.meko._live_memory import LiveMemory
from adapters.meko._live_ns import Namespaced
from adapters.meko._live_tables import dumps, locked
from adapters.meko.client import MekoClient, MekoError
from adapters.meko.records import LearningGap, Marker, TraceRecord
from adapters.meko.store import Store
from core import config
from core.types import (
    SCHEMA_VERSION,
    Move,
    Session,
    check_schema_version,
    from_dict,
    to_dict,
)

log = logging.getLogger(__name__)

# VERIFY IN MEKO: the file types the knowledge base accepts
UPLOAD_TYPES = {"pdf", "txt", "text", "md", "json", "csv", "xml", "html", "htm"}
SESSION_TITLE = "dv-session "
# Confirmed by live call 2026-12-26: a turn `output` that is valid JSON comes back as a parsed
# object, with some integers above 2**53 turned into strings and 1.0 into 1. A prefix that is not
# JSON keeps it a string.
SESSION_MARK = "dv-json "
EVIDENCE_PREFIX = "evidence_"  # artifact names written by the tracer


def _has_banned_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            str(k).lower() in {"text", "raw"} or _has_banned_key(v) for k, v in value.items()
        )
    return isinstance(value, list | tuple) and any(_has_banned_key(v) for v in value)


class LiveStore(Namespaced, LiveMemory, Store):
    # The calls the benchmark ledger counts as metered: its column -> the `call_counts` name.
    # VERIFY IN MEKO: which calls are metered is taken from the portal figures and
    # scratch/meko-reference.md, not from a documented per-call meter
    metered_calls = {"turns": "conversation_add_message", "memory_adds": "memory_add"}

    def __init__(self, client: MekoClient | None = None) -> None:
        super().__init__(client)  # no network until the first operation
        self._sessions: dict[str, tuple[int, Session]] = {}
        self._sessions_loaded = False
        self._artifacts: dict[str, bytes] = {}
        # told after the save at exit, so that its calls can still be counted
        self.after_exit_save: Callable[[], None] | None = None
        atexit.register(self._close_at_exit)

    def close(self) -> None:
        if self._buffered():
            self.flush()
        for purpose, calls in sorted(self.purpose_counts().items()):
            log.info("Meko calls (%s): total=%d %s", purpose, sum(calls.values()), calls)

    def _close_at_exit(self) -> None:
        try:
            self.close()
        except Exception as error:  # nothing can catch it at exit; say what was lost
            log.error("%d unsaved rows lost: %s", self._buffered(), type(error).__name__)
        finally:
            if self.after_exit_save:
                self.after_exit_save()

    def warm(self) -> None:
        """Load table, observation and trace state now (long timeout, with retries)."""
        self._load()

    def deadline(self, seconds: float) -> AbstractContextManager[None]:
        return self.client.bounded(seconds)

    def refresh(self) -> None:
        """Lists every datapack's memories again (and, on the next conversation read, the
        conversation lists). Rows already applied are skipped; unsaved rows are kept.

        Under purpose "check" the whole refresh, waiting for the lock included, shares
        `config.CHECK_STORE_BUDGET_S` (or the caller's `deadline`) with no retries, and raises
        `MekoError` when it runs out. The read happens outside the lock, so concurrent checks do
        not queue behind it. A failed refresh leaves the earlier state loaded.
        """
        # No cheaper "has anything changed" call is documented: a memory count stays equal
        # when a promotion removes one memory and a write adds one.
        on_check = self.client.current_purpose == "check" and self.client.remaining() is None
        with self.client.bounded(config.CHECK_STORE_BUDGET_S) if on_check else nullcontext():
            asked = time.monotonic()
            rows = self._fetch()
            wait = self.client.remaining()
            if not self._lock.acquire(timeout=-1 if wait is None else wait):
                raise MekoError("out of time", "timeout")
            try:
                self._fold(rows)
                self._loaded, self._sessions_loaded = True, False
                self._read_at = max(asked, self._read_at or asked)
            finally:
                self._lock.release()

    def call_counts(self) -> dict[str, int]:
        return dict(self.client.calls)

    def purpose(self, name: str) -> AbstractContextManager[None]:
        return self.client.purpose(name)

    def purpose_counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for (purpose, tool), n in list(self.client.purpose_calls.items()):
            counts.setdefault(purpose, {})[tool] = n
        return counts

    def learning_gaps(self, datapack: str | None = None) -> list[LearningGap]:
        """Raises `MekoError` where self-learning is not available (not owner, free plan)."""
        return [
            LearningGap(pack, self.client.learning_status(pack, self._anchor(pack)))
            for pack in self._packs(datapack)
        ]

    # --- conversations ---
    def save_conversation(self, session: Session, agent_id: str) -> None:
        validated(session)  # before anything is sent
        self._load_sessions()  # an earlier process may have saved it: its copy wins
        if session.session_id in self._sessions:
            return
        pack = self._pack(session.family_hint or "ops")
        key = self._session_key(session.session_id)
        seq = self._next_seq()
        conversation = self.client.open_conversation(
            pack, key, self._title_prefix(SESSION_TITLE) + session.session_id, agent_id
        )
        # One turn for the whole session (turns are quota limited). The transcript sits in the
        # reply side, because Meko extracts memories from the input side.
        # VERIFY IN MEKO: size limit of one turn; nothing is extracted from the output side
        record = {"dv_session": SCHEMA_VERSION, "seq": seq, "session": to_dict(session)}
        body = SESSION_MARK + dumps(self._stamp(record))
        self.client.add_turn(
            pack, conversation, agent_id, f"decoy session {session.session_id}", body, key
        )
        self._sessions[session.session_id] = (seq, checked(session))

    def _load_sessions(self) -> None:
        if self._sessions_loaded:
            return
        prefix = self._title_prefix(SESSION_TITLE)
        for pack in self._all_packs():
            for row in self.client.conversations(pack):
                if not str(row.get("title", "")).startswith(prefix):
                    continue
                sid = row["title"].removeprefix(prefix)
                if sid in self._sessions or ("session", sid) in self._skipped:
                    continue  # already read: a session is written once
                conversation = row.get("id") or row["conversation_id"]
                turns = self.client.turns(pack, conversation, row.get("agent_id"))
                if not turns:
                    continue  # no turn (yet): the next refresh reads it
                body = turns[0]["output"]
                if isinstance(body, str):  # else: saved without the mark, parsed by Meko
                    body = json.loads(body.removeprefix(SESSION_MARK))
                if not self._visible(body):
                    continue
                check_schema_version(body["dv_session"])
                check_schema_version(body["session"]["schema_version"])
                try:
                    session = from_dict(Session, body["session"])
                except ValueError:
                    self._skip("session", sid)
                    continue
                self._sessions.setdefault(session.session_id, (int(body["seq"]), session))
        self._sessions_loaded = True

    def get_conversation(self, session_id: str) -> Session | None:
        if session_id not in self._sessions:
            self._load_sessions()
        if session_id not in self._sessions:
            return None
        self._load()
        session = checked(self._sessions[session_id][1])
        if session_id in self._moves:
            moves = copy.deepcopy(self._moves[session_id])
            turns = [replace(t, moves=m) for t, m in zip(session.turns, moves, strict=True)]
            session = replace(session, turns=turns)
        return session

    def list_conversations(
        self, family: str | None = None, missing_marker: Marker | None = None
    ) -> list[Session]:
        self._load_sessions()
        self._load()
        with self._lock:
            ordered = sorted(self._sessions.items(), key=lambda item: item[1][0])
        return [
            self.get_conversation(sid)
            for sid, (_, s) in ordered
            if family in (None, s.family_hint)
            and (missing_marker is None or missing_marker not in self._markers.get(sid, ()))
        ]

    def set_turn_moves(
        self, session_id: str, moves: list[dict[Move, float]], agent_id: str
    ) -> None:
        session = self.get_conversation(session_id)
        if session is None:
            raise KeyError(session_id)
        if len(moves) != len(session.turns):
            raise ValueError("set_turn_moves needs exactly one dict per turn")
        self._write(agent_id, "moves", "ops", "moves", session_id, session_id, moves)

    def set_marker(self, session_id: str, marker: Marker, agent_id: str) -> None:
        if marker not in get_args(Marker):
            raise ValueError(f"unknown marker {marker!r}")
        if self.get_conversation(session_id) is None:
            raise KeyError(session_id)
        self._write(agent_id, "marker", "ops", "marker", [session_id, marker], session_id, marker)

    def _do_moves(self, seq: int, session_id: str, moves: list) -> None:
        check_turn_moves(moves)
        self._moves.setdefault(session_id, moves)

    def _do_marker(self, seq: int, session_id: str, marker: str) -> None:
        self._markers.setdefault(session_id, set()).add(marker)

    # --- artifacts and knowledge ---
    def put_artifact(self, data: bytes, name: str, agent_id: str) -> str:
        if len(data) > config.MEKO_MAX_FILE_BYTES:
            raise ValueError("artifacts are limited to 5 MB")
        digest = hashlib.sha256(data).hexdigest()
        if digest in self._artifacts:
            return digest
        # U-06: on the free tier an artifact expires 30 days after its LAST ACCESS. Re-put the
        # playbooks before submission.
        # evidence holds payout values: it lives with the entities (env.template section 2.4)
        pack = self._pack("intel" if name.startswith(EVIDENCE_PREFIX) else "ops")
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        # Confirmed by live call 2026-12-26: content_hash is the SHA-256 of the bytes
        stored = self.client.put_artifact(pack, self._anchor(pack), agent_id, name, data, mime)
        self._artifacts[stored] = bytes(data)
        return stored

    def get_artifact(self, artifact_hash: str) -> bytes:
        if artifact_hash in self._artifacts:
            return self._artifacts[artifact_hash]
        # A hash does not say which pack holds it: ops first, then intel (evidence).
        # VERIFY IN MEKO: artifact_get is scoped to datapack_id and answers not_found for a
        # hash held by another pack
        for pack in dict.fromkeys([self._pack("ops"), self._pack("intel")]):
            try:
                data = self.client.get_artifact(pack, self._anchor(pack), artifact_hash)
            except KeyError:
                continue
            self._artifacts[artifact_hash] = data
            return data
        raise KeyError(artifact_hash)

    def upload_knowledge(self, path_or_bytes: str | Path | bytes, name: str, agent_id: str) -> str:
        """Uploaded to every family datapack, so that a default search finds it."""
        data = path_or_bytes
        suffix = ""
        if not isinstance(data, bytes):
            suffix = Path(data).suffix
            data = Path(data).read_bytes()
        if len(data) > config.MEKO_MAX_FILE_BYTES:
            raise ValueError("knowledge files are limited to 5 MB")
        if Path(name).suffix.lstrip(".").lower() not in UPLOAD_TYPES:
            name += suffix if suffix.lstrip(".").lower() in UPLOAD_TYPES else ".txt"
        digest = hashlib.sha256(data).hexdigest()
        keys = [
            self.client.upload_document(pack, self._anchor(pack), agent_id, name, data, digest)
            for pack in self._family_packs()
        ]
        if not keys:
            raise MekoError("no datapack to upload to", "no_datapack")
        # VERIFY IN MEKO: the returned key versus the `document_id` that search reports
        return keys[0]

    # --- decision traces ---
    def write_trace(self, trace_id: str, agent_id: str, payload: dict[str, Any]) -> None:
        if _has_banned_key(payload):
            raise ValueError("a trace never holds raw forwarded text (`text` / `raw` keys)")
        stored = json.loads(json.dumps(payload))
        # Anyone can submit a check, so its trace must not spend a metered conversation turn:
        # table "check_trace" gets no decision turn, and lives in the intel pack, which a
        # check refresh does not list. Learning-plane traces keep their turns (the demo).
        # VERIFY IN MEKO: U-07, a check trace is then one memory_add and no turn. That is still
        # a metered memory add; artifacts are unmetered but their REST list has no known shape
        on_check = self.client.current_purpose == "check"
        table, pack = ("check_trace", "intel") if on_check else ("trace", "ops")
        row = (trace_id, agent_id, stored, SCHEMA_VERSION)
        self._write(agent_id, table, pack, "trace", trace_id, *row)

    def _do_trace(
        self, seq: int, trace_id: str, agent_id: str, payload: dict, version: int
    ) -> None:
        self._traces[trace_id] = (seq, agent_id, payload, version)

    @locked
    def read_trace(self, trace_id: str) -> TraceRecord | None:
        """Answered from our own folded records, never a call per read: the REST
        decision-trace route needs Meko's message id and has no documented shape (U-07)."""
        self._load()
        found = self._traces.get(trace_id)
        if found is None:
            return None
        _, agent_id, payload, version = found
        check_schema_version(version)
        return TraceRecord(trace_id, agent_id, copy.deepcopy(payload), version)

    @locked
    def list_traces(self, prefix: str | None = None, limit: int | None = None) -> list[TraceRecord]:
        self._load()
        ids = sorted(
            (i for i in self._traces if i.startswith(prefix or "")),
            key=lambda i: -self._traces[i][0],
        )
        return [self.read_trace(i) for i in ids[:limit]]
