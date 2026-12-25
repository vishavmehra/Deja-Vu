"""In-memory stand-in for the live store. Unit tests only (I-14)."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

from adapters.meko._fake_tables import FakeTables, check_turn_moves, checked, validated
from adapters.meko.records import LearningGap, Marker, SearchHit, SearchMeta, TraceRecord
from adapters.meko.store import Store
from core import config
from core.types import Move, Observation, Session, check_schema_version

_BANNED_TRACE_KEYS = {"text", "raw"}


def _has_banned_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            str(k).lower() in _BANNED_TRACE_KEYS or _has_banned_key(v) for k, v in value.items()
        )
    return isinstance(value, list | tuple) and any(_has_banned_key(v) for v in value)


def _words(text: str) -> set[str]:
    # split on punctuation, not \w: Devanagari vowel signs are not word characters
    return set(re.findall(r"[^\s\W_]+|[\u0900-\u097f]+", text.lower()))


class FakeStore(FakeTables, Store):
    def __init__(self) -> None:
        if "PYTEST_CURRENT_TEST" not in os.environ:
            raise RuntimeError(
                "FakeStore runs only under pytest: the demo and benchmark never run on the fake "
                "(I-14). Set up the live store instead."
            )
        super().__init__()
        self._sessions: dict[str, Session] = {}
        self._moves: dict[str, list[dict[Move, float]]] = {}
        self._markers: dict[str, set[str]] = {}
        self._observations: dict[str, Observation] = {}
        self._writers: dict[str, str] = {}  # obs_id -> agent_id that wrote it
        self._superseded: dict[str, str] = {}  # old obs_id -> new obs_id
        self._artifacts: dict[str, bytes] = {}
        self._knowledge: dict[str, tuple[str, bytes]] = {}
        self._traces: dict[str, TraceRecord] = {}

    # --- conversations ---
    def save_conversation(self, session: Session, agent_id: str) -> None:
        self._sessions.setdefault(session.session_id, validated(session))

    def get_conversation(self, session_id: str) -> Session | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        session = checked(session)
        if session_id in self._moves:
            moves = copy.deepcopy(self._moves[session_id])
            turns = [replace(t, moves=m) for t, m in zip(session.turns, moves, strict=True)]
            session = replace(session, turns=turns)
        return session

    def list_conversations(
        self, family: str | None = None, missing_marker: Marker | None = None
    ) -> list[Session]:
        return [
            self.get_conversation(s.session_id)
            for s in self._sessions.values()
            if family in (None, s.family_hint)
            and (
                missing_marker is None or missing_marker not in self._markers.get(s.session_id, ())
            )
        ]

    def set_turn_moves(
        self, session_id: str, moves: list[dict[Move, float]], agent_id: str
    ) -> None:
        if len(moves) != len(self._sessions[session_id].turns):
            raise ValueError("set_turn_moves needs exactly one dict per turn")
        check_turn_moves(moves)
        self._moves.setdefault(session_id, copy.deepcopy(moves))

    def set_marker(self, session_id: str, marker: Marker, agent_id: str) -> None:
        if marker not in get_args(Marker):
            raise ValueError(f"unknown marker {marker!r}")
        if session_id not in self._sessions:
            raise KeyError(session_id)
        self._markers.setdefault(session_id, set()).add(marker)

    # --- memory ---
    def add_private(self, obs: Observation, agent_id: str) -> str:
        if obs.status != "private":
            raise ValueError("add_private takes private observations only (I-11)")
        obs = validated(obs)  # refused even when the id is already stored, as live does
        if obs.obs_id not in self._observations:
            self._observations[obs.obs_id] = obs
            self._writers[obs.obs_id] = agent_id
        return obs.obs_id

    def _current(self, obs_id: str) -> Observation:
        while obs_id in self._superseded:
            obs_id = self._superseded[obs_id]
        return self._observations[obs_id]

    def _supersede(self, old: Observation, status: str, agent_id: str) -> str:
        new_id = f"{old.obs_id.removesuffix(':shared')}:{status}"
        self._observations[new_id] = replace(old, obs_id=new_id, status=status)
        self._writers[new_id] = agent_id
        self._superseded[old.obs_id] = new_id
        return new_id

    def promote(self, obs_ids: list[str], agent_id: str) -> list[str]:
        done = []
        for obs in [self._current(i) for i in obs_ids]:  # all ids resolve before any write
            obs = self._current(obs.obs_id)  # the same id may appear twice
            if obs.status == "private":
                done.append(self._supersede(obs, "shared", agent_id))
            elif obs.status == "shared":
                done.append(obs.obs_id)
        return list(dict.fromkeys(done))

    def quarantine(self, obs_ids: list[str], agent_id: str) -> list[str]:
        done = []
        for obs in [self._current(i) for i in obs_ids]:
            obs = self._current(obs.obs_id)
            if obs.status != "quarantined":
                done.append(self._supersede(obs, "quarantined", agent_id))
            else:
                done.append(obs.obs_id)
        return list(dict.fromkeys(done))

    def list_observations(
        self,
        family: str | None = None,
        status: str | None = None,
        kind: str | None = None,
        include_superseded: bool = False,
    ) -> list[Observation]:
        return [
            checked(o)
            for o in self._observations.values()
            if (include_superseded or o.obs_id not in self._superseded)
            and family in (None, o.family_id)
            and status in (None, o.status)
            and kind in (None, o.kind)
        ]

    def search(
        self, query: str, datapack: str | None = None, agent_id: str | None = None
    ) -> list[SearchHit]:
        # ponytail: word-overlap score, ignores `datapack`; only the live store ranks for real
        wanted = _words(query)
        docs = [
            (
                o.obs_id,
                "observation",
                " ".join([o.family_id, o.kind, json.dumps(o.payload, ensure_ascii=False)]),
                o.family_id,
            )
            for o in self.list_observations()
            if o.status == "shared"
            or (o.status == "private" and self._writers[o.obs_id] == agent_id)
        ]
        hits = self._ranked(wanted, docs + self._documents())
        # Meko's documented bands: high 0.75 or more, mid 0.50 up to 0.75, otherwise low
        best = hits[0].score if hits else 0.0
        quality = "high" if best >= 0.75 else "mid" if best >= 0.5 else "low"
        self.last_search = (SearchMeta(datapack or "all", quality),)
        return hits

    def search_knowledge(
        self, query: str, datapack: str | None = None, agent_id: str | None = None
    ) -> list[SearchHit]:
        return self._ranked(_words(query), self._documents())

    def learning_gaps(self, datapack: str | None = None) -> list[LearningGap]:
        return []  # only Meko measures this; callers fall back to the edge table

    def _documents(self) -> list[tuple]:
        return [
            (doc_id, "knowledge", f"{name} {data.decode('utf-8', 'replace')}", None)
            for doc_id, (name, data) in self._knowledge.items()
        ]

    def _ranked(self, wanted: set[str], docs: list[tuple]) -> list[SearchHit]:
        hits = [
            SearchHit(ref_id, kind, text, len(wanted & _words(text)) / len(wanted), family)
            for ref_id, kind, text, family in docs
            if wanted & _words(text)
        ]
        return sorted(hits, key=lambda h: -h.score)

    # --- artifacts and knowledge ---
    def put_artifact(self, data: bytes, name: str, agent_id: str) -> str:
        if len(data) > config.MEKO_MAX_FILE_BYTES:
            raise ValueError("artifacts are limited to 5 MB")
        digest = hashlib.sha256(data).hexdigest()
        self._artifacts.setdefault(digest, bytes(data))
        return digest

    def get_artifact(self, artifact_hash: str) -> bytes:
        return self._artifacts[artifact_hash]

    def upload_knowledge(self, path_or_bytes: str | Path | bytes, name: str, agent_id: str) -> str:
        data = path_or_bytes
        if not isinstance(data, bytes):
            data = Path(data).read_bytes()
        if len(data) > config.MEKO_MAX_FILE_BYTES:
            raise ValueError("knowledge files are limited to 5 MB")
        doc_id = hashlib.sha256(data).hexdigest()
        self._knowledge.setdefault(doc_id, (name, data))
        return doc_id

    # --- decision traces ---
    def write_trace(self, trace_id: str, agent_id: str, payload: dict[str, Any]) -> None:
        if _has_banned_key(payload):
            raise ValueError("a trace never holds raw forwarded text (`text` / `raw` keys)")
        stored = json.loads(json.dumps(payload))  # JSON round trip, as the live store would
        self._traces.setdefault(trace_id, TraceRecord(trace_id, agent_id, stored))

    def read_trace(self, trace_id: str) -> TraceRecord | None:
        record = self._traces.get(trace_id)
        if record is None:
            return None
        check_schema_version(record.schema_version)
        return copy.deepcopy(record)

    def list_traces(self, prefix: str | None = None, limit: int | None = None) -> list[TraceRecord]:
        ids = [i for i in reversed(self._traces) if i.startswith(prefix or "")]
        return [self.read_trace(i) for i in ids[:limit]]
