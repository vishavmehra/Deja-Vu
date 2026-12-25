"""Tracer: payout details seen in scam scripts (technical-doc 5.9; constraints I-9, I-10).

Reacts to conversations without a `traced` marker. Extraction is `core.entities` only, from
scammer turns. Raw values go into the evidence artifact and nowhere else. An entry is an
observation ("seen in a scam script"), never a score or a judgement. Every entry is tier
"single"; higher tiers are P1.
"""

from __future__ import annotations

import json

from adapters.meko.store import Store
from core.entities import build_entity, extract_entities
from core.types import SCHEMA_VERSION, Entity, EntityHit, Session

AGENT_ID = "tracer"
RULE = "deterministic pattern match in a scammer turn"


def run(store: Store, *, salt: str, now: str) -> dict[str, int]:
    """Trace every untraced conversation. `now` is ISO 8601 UTC. Returns counts only."""
    if not salt:
        raise ValueError("salt must not be empty")
    summary = {"sessions": 0, "entity_links": 0}
    for session in store.list_conversations(missing_marker="traced"):
        for hit in extract_entities(session.turns):
            _record(store, session, hit, build_entity([hit], [session.session_id], salt, now))
            summary["entity_links"] += 1
        store.set_marker(session.session_id, "traced", AGENT_ID)  # last: a failed run repeats
        summary["sessions"] += 1
    return summary


def _record(store: Store, session: Session, hit: EntityHit, entity: Entity) -> None:
    evidence = {
        "schema_version": SCHEMA_VERSION,
        "entity_id": entity.entity_id,
        "kind": hit.kind,
        "value": hit.value,
        "session_id": session.session_id,
        "turn_index": hit.turn_index,
        "turn_text": session.turns[hit.turn_index].text,
        "source": session.source,
    }
    artifact_hash = store.put_artifact(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True).encode(),
        f"evidence_{entity.entity_id}_{session.session_id}.json",
        AGENT_ID,
    )
    # Evidence first (flow.md section 8): a failed run never leaves an entry without its proof.
    store.put_entity(entity, AGENT_ID)
    store.add_entity_session(entity.entity_id, session.session_id, AGENT_ID)
    store.write_trace(
        f"{AGENT_ID}:{entity.entity_id}:{session.session_id}",
        AGENT_ID,
        {
            "action": "entity",
            "rule": RULE,
            "entity_id": entity.entity_id,
            "session_id": session.session_id,
            "turn_index": hit.turn_index,
            "decoy_ids": [session.decoy_id],
            "artifact_hash": artifact_hash,
        },
    )
