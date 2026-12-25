"""Verifier: corroboration and promotion (technical-doc section 5.8, I-11).

A private observation is promoted when others with the same `family_id`, `kind` and
`payload` come from a different decoy AND a different scammer identity, until
`CORROBORATION_MIN` decoys agree. One identity gets at most `MAX_INFLUENCE` conversations
promoted per UTC day (all their observations); further conversations are quarantined, and
they do not count as a witness for anyone else. Which conversations are over the cap is
decided for the whole run before anything is promoted. Quarantine applies only above the cap:
a repeat that nobody independent corroborates stays private. Promoted, quarantined and
held-back observations each get a trace with a reason that cites the sessions (flow.md
section 6). The store never overwrites a trace, so a hold's id ends in a digest of its
evidence (`verifier:hold:<obs_id>:<digest>`): new evidence is a new trace.

`edge.shared_count` is the number of distinct corroborating chats: each chat counts an edge
once, however often it repeats it, and is taken off again if its observations of that edge are
quarantined after promotion.
"""

from __future__ import annotations

import hashlib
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
RULE_HOLD = (
    "held private, not quarantined: not yet enough different decoys and scammer identities "
    "under the daily cap; repeats do not count, and quarantine applies only above the cap"
)

RULE_RETRACT = "promoted observation quarantined; this chat no longer backs the edge"


def run(store: Store, *, now: str, sharing_enabled: bool = True) -> dict[str, list[str]]:
    """Promote corroborated private observations; quarantine those over the influence cap.

    `now` is ISO 8601 UTC. `sharing_enabled=False` is the "shared memory off" ablation arm.
    Returns {"promoted": [new shared ids], "quarantined": [new quarantined ids]}.
    """
    result: dict[str, list[str]] = {"promoted": [], "quarantined": []}
    if not sharing_enabled:
        return result
    day = datetime.fromisoformat(now).date().isoformat()

    _retract(store)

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

    admitted = _admit(groups, identity, used)

    def under_cap(o: Observation) -> bool:
        sessions = admitted[identity[o.obs_id]]
        return o.session_id in sessions or len(sessions) < MAX_INFLUENCE

    for members in groups.values():
        for obs in members:
            if obs.status != "private":
                continue
            independent = _independent(obs, members, identity)
            if _enough(independent, identity) and not under_cap(obs):
                _trace(store, "quarantine", RULE_QUARANTINE, day, [obs, *independent], identity)
                result["quarantined"] += store.quarantine([obs.obs_id], AGENT_ID)
                continue
            backers = [o for o in independent if under_cap(o)]
            if not _enough(backers, identity):
                others = [o for o in members if o.session_id != obs.session_id]
                if others:  # a lone sighting needs no reason
                    _trace(store, "hold", RULE_HOLD, day, [obs, *others], identity)
                continue
            # promote() goes last: until it succeeds the record stays private, so a crashed
            # run is redone, and the two writes before it are idempotent.
            if obs.kind == "transition":
                # keyed by chat, apart from the cartographer's `count` key for the same chat
                store.upsert_edge(_shared_delta(obs, 1), f"shared:{obs.session_id}", AGENT_ID)
            _trace(store, "promote", RULE_PROMOTE, day, [obs, *backers], identity)
            # VERIFY IN MEKO: U-01, the record is the decoy's private memory and the verifier
            # promotes it; unknown whether promotion across agent ids is allowed. If Meko does
            # not find it, the live adapter writes a new shared memory instead.
            result["promoted"] += store.promote([obs.obs_id], AGENT_ID)
    return result


def _independent(
    obs: Observation, members: list[Observation], identity: dict[str, str]
) -> list[Observation]:
    """The members from another decoy AND another scammer identity."""
    who = identity[obs.obs_id]
    return [o for o in members if o.decoy_id != obs.decoy_id and identity[o.obs_id] != who]


def _enough(backers: list[Observation], identity: dict[str, str]) -> bool:
    witnesses = min(len({o.decoy_id for o in backers}), len({identity[o.obs_id] for o in backers}))
    return witnesses + 1 >= CORROBORATION_MIN


def _admit(
    groups: dict[tuple[str, str, str], list[Observation]],
    identity: dict[str, str],
    used: dict[str, set[str]],
) -> dict[str, set[str]]:
    """The conversations of each identity that are under the cap for this run.

    Decided before any promotion, so an over-cap conversation is never a witness and the
    result does not depend on processing order: those already promoted today, then the
    corroborated ones by session id, up to MAX_INFLUENCE.
    """
    wanted: defaultdict[str, set[str]] = defaultdict(set)
    for members in groups.values():
        for obs in members:
            if obs.status == "private" and _enough(_independent(obs, members, identity), identity):
                wanted[identity[obs.obs_id]].add(obs.session_id)
    admitted: dict[str, set[str]] = {}
    for who in set(identity.values()):
        have = used.get(who, set())
        room = max(MAX_INFLUENCE - len(have), 0)
        admitted[who] = have | set(sorted(wanted.get(who, set()) - have)[:room])
    return admitted


def _retract(store: Store) -> None:
    """Take back the shared count of promoted observations that were quarantined afterwards."""
    observations = store.list_observations()
    still_backed = {_chat_edge(o) for o in observations if o.status == "shared"}
    for obs in observations:
        if obs.status != "quarantined" or obs.kind != "transition":
            continue
        base = obs.obs_id.removesuffix(":quarantined")
        if (
            store.read_trace(_trace_id("promote", base)) is None  # never counted
            or store.read_trace(_trace_id("retract", base)) is not None  # already done
            or _chat_edge(obs) in still_backed
        ):
            continue
        edge = _shared_delta(obs, -1)
        if any(
            (e.from_move, e.to_move, e.response_class)
            == (edge.from_move, edge.to_move, edge.response_class)
            and e.shared_count > 0
            for e in store.list_edges(obs.family_id)
        ):
            store.upsert_edge(edge, f"retract:{obs.session_id}", AGENT_ID)
        store.write_trace(
            _trace_id("retract", base),
            AGENT_ID,
            {
                "action": "retract",
                "rule": RULE_RETRACT,
                "reason": f"Session {obs.session_id}: {RULE_RETRACT}.",
                "obs_id": obs.obs_id,
                "session_ids": [obs.session_id],
            },
        )


def _chat_edge(obs: Observation) -> tuple[str, str, str]:
    return obs.session_id, obs.family_id, json.dumps(obs.payload, sort_keys=True)


def _shared_delta(obs: Observation, amount: int) -> EdgeRow:
    return EdgeRow(
        obs.family_id,
        obs.payload["from"],
        obs.payload["to"],
        obs.payload["given"],
        shared_count=amount,
    )


def _trace_id(action: str, obs_id: str) -> str:
    return f"{AGENT_ID}:{action}:{obs_id}"


def _trace(
    store: Store,
    action: str,
    rule: str,
    day: str,
    involved: list[Observation],
    identity: dict[str, str],
) -> None:
    """`involved[0]` is the observation decided on; the rest are what it was compared with."""
    obs = involved[0]
    sessions = sorted({o.session_id for o in involved})
    decoys = sorted({o.decoy_id for o in involved})
    scammers = {identity[o.obs_id] for o in involved}
    reason = (
        f"Seen in {len(sessions)} session(s) by {len(decoys)} decoy(s) "
        f"against {len(scammers)} scammer identity(ies): {rule}."
    )
    trace_id = _trace_id(action, obs.obs_id)
    obs_ids = [o.obs_id for o in involved]
    if action == "hold":
        latest = store.list_traces(prefix=f"{trace_id}:", limit=1)
        if latest and sorted(latest[0].payload["obs_ids"]) == sorted(obs_ids):
            return  # still held for the same reason: do not spend a write on it every round
        digest = hashlib.sha256(json.dumps(sorted(obs_ids)).encode()).hexdigest()[:12]
        trace_id = first = f"{trace_id}:{digest}"
        repeat = 1
        while store.read_trace(trace_id) is not None:  # the evidence went back to an old set
            repeat += 1
            trace_id = f"{first}:{repeat}"
    store.write_trace(
        trace_id,
        AGENT_ID,
        {
            "action": action,
            "rule": rule,
            "reason": reason,
            "day": day,
            "obs_id": obs.obs_id,
            "obs_ids": obs_ids,
            "decoy_ids": decoys,
            "session_ids": sessions,
        },
    )
