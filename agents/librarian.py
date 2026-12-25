"""Librarian: versioned playbooks from shared memory (technical-doc sections 4 and 7.2).

A family gets version n+1 only when its shared observations or shared edge counts differ
from those in its latest playbook. Uncorroborated (private) counts never enter a playbook.
Free-tier artifacts expire 30 days after their last access (U-06), so every run reads every
version. A latest version that is already gone is re-put when it can be rebuilt byte for byte;
it never causes a new version while shared memory is unchanged.

A playbook is internal: stages with the observation ids behind them, and what is still
unexplored. No language model writes it (the PR-playbook summary of prompts.md 5.2 is not built).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from typing import Any

from adapters.meko.records import GraphVersionRow
from adapters.meko.store import Store
from core import config
from core.script_model import Counts, from_rows, predict_next
from core.taxonomy import MOVES, RESPONSE_CLASSES
from core.types import SCHEMA_VERSION, Observation

log = logging.getLogger(__name__)

AGENT_ID = "librarian"
RULE = "shared observations or shared edge counts changed"


def run(store: Store, *, now: str) -> dict[str, int]:
    """Write new playbook versions. Returns {family_id: version written}."""
    stored = _read_all(store)
    by_family: dict[str, list[Observation]] = {}
    for obs in store.list_observations(status="shared"):
        by_family.setdefault(obs.family_id, []).append(obs)
    if not by_family:
        return {}

    edges = store.list_edges()
    counts = from_rows(
        [asdict(e) for e in edges],
        [asdict(s) for s in store.list_starts()],
        {f.family_id: f.scam_class for f in store.list_families()},
    )
    labels = {f.family_id: f.label for f in store.list_families()}
    written: dict[str, int] = {}
    for family, shared in sorted(by_family.items()):
        rows = sorted(
            (e.from_move, e.to_move, e.response_class, e.shared_count)
            for e in edges
            if e.family_id == family and e.shared_count > 0
        )
        state = {
            "obs_ids": sorted(o.obs_id for o in shared),
            "edges": [
                {"from": a, "to": b, "response_class": rc, "shared_count": n}
                for a, b, rc, n in rows
            ],
        }
        label = labels.get(family, family)
        versions = store.list_graph_versions(family)
        if versions:
            last = versions[-1]
            data = stored[last.artifact_hash]
            if data is not None:
                playbook = json.loads(data)
                if all(playbook[key] == value for key, value in state.items()):
                    continue
            else:
                data = _encode(store, counts, family, last.version, shared, state, label)
                if hashlib.sha256(data).hexdigest() == last.artifact_hash:
                    store.put_artifact(data, _name(family, last.version), AGENT_ID)
                    continue
                # The trace does not expire: it still says what that version was built from.
                trace = store.read_trace(f"{AGENT_ID}:{family}:v{last.version}")
                if trace is not None and trace.payload["obs_ids"] == state["obs_ids"]:
                    log.warning("playbook %s v%d has expired", family, last.version)
                    continue
        version = versions[-1].version + 1 if versions else 1
        data = _encode(store, counts, family, version, shared, state, label)
        artifact_hash = store.put_artifact(data, _name(family, version), AGENT_ID)
        # Trace before the version row: a failed run then repeats and cannot lose the trace.
        store.write_trace(
            f"{AGENT_ID}:{family}:v{version}",
            AGENT_ID,
            {
                "action": "playbook",
                "rule": RULE,
                "family_id": family,
                "graph_version": version,
                "obs_ids": state["obs_ids"],
                "decoy_ids": sorted({o.decoy_id for o in shared}),
                "artifact_hash": artifact_hash,
            },
        )
        row = GraphVersionRow(family, version, now, artifact_hash)
        store.add_graph_version(row, AGENT_ID)
        written[family] = version
    return written


def _read_all(store: Store) -> dict[str, bytes | None]:
    """Every version's artifact by hash, None if gone. Reading restarts its expiry clock."""
    found: dict[str, bytes | None] = {}
    for row in store.list_graph_versions():
        try:
            found[row.artifact_hash] = store.get_artifact(row.artifact_hash)
        except KeyError:  # expired or deleted; any other store failure stops the run
            found[row.artifact_hash] = None
    return found


def _name(family: str, version: int) -> str:
    return f"playbook_{family}_v{version}.json"


def _encode(
    store: Store,
    counts: Counts,
    family: str,
    version: int,
    shared: list[Observation],
    state: dict[str, Any],
    label: str,
) -> bytes:
    playbook = _playbook(store, counts, family, version, shared, state)
    playbook["title"] = f"{label}: script seen so far"
    return json.dumps(playbook, sort_keys=True).encode()


def _playbook(
    store: Store,
    counts: Counts,
    family: str,
    version: int,
    shared: list[Observation],
    state: dict[str, Any],
) -> dict[str, Any]:
    seen = {move for edge in state["edges"] for move in (edge["from"], edge["to"])}
    moves = [m for m in MOVES if m in seen]
    session_ids = {o.session_id for o in shared}
    conversations = [store.get_conversation(sid) for sid in sorted(session_ids)]
    sources = {c.source for c in conversations if c is not None}
    return {
        **state,
        "schema_version": SCHEMA_VERSION,
        "family_id": family,
        "version": version,
        "moves": moves,
        **_reconstruction(moves, state["edges"], shared),
        "next_moves": {m: predict_next(counts, family, m) for m in moves},
        "sessions": len(session_ids),
        "decoys": len({o.decoy_id for o in shared}),
        # "mixed" is said out loud rather than passed off as either (I-8).
        "source": sources.pop() if len(sources) == 1 else "mixed" if sources else "unknown",
    }


def _reconstruction(
    moves: list[str], edges: list[dict[str, Any]], shared: list[Observation]
) -> dict[str, Any]:
    """The readable script: one stage per move, its branches, and the reactions never seen."""
    transitions = sorted((o for o in shared if o.kind == "transition"), key=lambda o: o.obs_id)
    stages = []
    for move in moves:
        branches = [
            {
                "to": e["to"],
                "response_class": e["response_class"],
                "shared_count": e["shared_count"],
                "unconfirmed": e["shared_count"] < config.CORROBORATION_MIN,
                "obs_ids": [
                    o.obs_id
                    for o in transitions
                    if (o.payload["from"], o.payload["to"], o.payload["given"])
                    == (move, e["to"], e["response_class"])
                ],
            }
            for e in edges
            if e["from"] == move
        ]
        cited = [o.obs_id for o in transitions if move in (o.payload["from"], o.payload["to"])]
        stages.append({"move": move, "obs_ids": cited, "branches": branches})
    explored = {(e["from"], e["response_class"]) for e in edges}
    unexplored = [
        {"move": m, "response_class": rc}
        for m in moves
        for rc in RESPONSE_CLASSES
        if (m, rc) not in explored
    ]
    return {"stages": stages, "unexplored": unexplored}
