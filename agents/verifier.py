"""Verifier: corroboration and promotion (technical-doc section 5.8, I-11).

A private observation is promoted when others with the same `family_id`, `kind` and
`payload` come from a different decoy AND a different scammer identity, until
`CORROBORATION_MIN` decoys agree. One identity gets at most `MAX_INFLUENCE` conversations
promoted per UTC day (all their observations); further conversations are quarantined.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime

from adapters.meko.records import EdgeRow
from adapters.meko.store import Store
from core.config import CORROBORATION_MIN, MAX_INFLUENCE
from core.types import Observation

AGENT_ID = "verifier"
RULE_PROMOTE = "same family, kind and payload; enough different decoys and scammer identities"
RULE_QUARANTINE = "scammer identity already at MAX_INFLUENCE conversations promoted for the day"


def run(store: Store, *, now: str, sharing_enabled: bool = True) -> dict[str, list[str]]:
    """Promote corroborated private observations; quarantine those over the influence cap.

    `now` is ISO 8601 UTC. `sharing_enabled=False` is the "shared memory off" ablation arm.
    Returns {"promoted": [new shared ids], "quarantined": [new quarantined ids]}.
    """
    result: dict[str, list[str]] = {"promoted": [], "quarantined": []}
    if not sharing_enabled:
        return result
    day = datetime.fromisoformat(now).date().isoformat()

    identity: dict[str, str] = {}  # obs_id -> scammer identity
    groups: dict[tuple[str, str, str], list[Observation]] = {}
    for obs in sorted(store.list_observations(), key=lambda o: o.obs_id):
        if obs.status == "quarantined":
            continue
        session = store.get_conversation(obs.session_id)
        if session is None:  # identity unknown, so it can neither promote nor corroborate
            continue
        identity[obs.obs_id] = session.scammer_id
        key = (obs.family_id, obs.kind, json.dumps(obs.payload, sort_keys=True))
        groups.setdefault(key, []).append(obs)

    # Conversations already promoted today, recovered from our own traces so re-runs keep the cap.
    used: defaultdict[str, set[str]] = defaultdict(set)  # identity -> session ids
    for members in groups.values():
        for obs in members:
            if obs.status == "shared":
                trace = store.read_trace(_trace_id("promote", obs.obs_id.removesuffix(":shared")))
                if trace is not None and trace.payload["day"] == day:
                    used[identity[obs.obs_id]].add(obs.session_id)

    for members in groups.values():
        for obs in members:
            if obs.status != "private":
                continue
            who = identity[obs.obs_id]
            backers = [
                o for o in members if o.decoy_id != obs.decoy_id and identity[o.obs_id] != who
            ]
            witnesses = min(
                len({o.decoy_id for o in backers}), len({identity[o.obs_id] for o in backers})
            )
            if witnesses + 1 < CORROBORATION_MIN:
                continue
            if obs.session_id not in used[who] and len(used[who]) >= MAX_INFLUENCE:
                _trace(store, "quarantine", RULE_QUARANTINE, day, obs, backers)
                result["quarantined"] += store.quarantine([obs.obs_id], AGENT_ID)
                continue
            used[who].add(obs.session_id)
            # promote() goes last: until it succeeds the record stays private, so a crashed
            # run is redone, and the two writes before it are idempotent.
            if obs.kind == "transition":
                _count_shared(store, obs)
            _trace(store, "promote", RULE_PROMOTE, day, obs, backers)
            # VERIFY IN MEKO: U-01, the record is the decoy's private memory and the verifier
            # promotes it; unknown whether promotion across agent ids is allowed. If Meko does
            # not find it, the live adapter writes a new shared memory instead.
            result["promoted"] += store.promote([obs.obs_id], AGENT_ID)
    return result


def _count_shared(store: Store, obs: Observation) -> None:
    edge = EdgeRow(
        obs.family_id,
        obs.payload["from"],
        obs.payload["to"],
        obs.payload["given"],
        shared_count=1,
    )
    store.upsert_edge(edge, obs.obs_id, AGENT_ID)


def _trace_id(action: str, obs_id: str) -> str:
    return f"{AGENT_ID}:{action}:{obs_id}"


def _trace(
    store: Store,
    action: str,
    rule: str,
    day: str,
    obs: Observation,
    backers: list[Observation],
) -> None:
    involved = [obs, *backers]
    store.write_trace(
        _trace_id(action, obs.obs_id),
        AGENT_ID,
        {
            "action": action,
            "rule": rule,
            "day": day,
            "obs_id": obs.obs_id,
            "obs_ids": [o.obs_id for o in involved],
            "decoy_ids": sorted({o.decoy_id for o in involved}),
        },
    )
