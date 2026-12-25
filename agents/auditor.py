"""Auditor: "why was this flagged, promoted, held back or taken back?" (flow 6 and 10).
No model, no prose.

`run` publishes each explanation as a trace, `auditor:explain:<trace_id>`, which the API
serves; `api/` never imports this module. Explanations are structured data for the
operator-only console, so score and family are allowed here (I-5 covers the reply path).
Nothing that changes knowledge is written.

CLI: `python -m agents.auditor <id>` or `python -m agents.auditor --all`.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from typing import Any

from adapters.meko.records import TraceRecord
from adapters.meko.store import Store, get_store
from core.types import to_dict

AGENT_ID = "auditor"
PREFIX = f"{AGENT_ID}:explain:"
_DECISIONS = {"promote", "quarantine", "hold", "retract", "entity"}
_HOLD = "verifier:hold:"  # followed by <obs_id>:<digest of the evidence>


def run(store: Store, *, now: str, ids: list[str] | None = None) -> dict[str, list[str]]:
    """Publish the explanation of every decision trace that has none (or of `ids`).

    `now` is part of the agents' common signature; an explanation is timeless. KeyError on
    an unknown id. Returns {"written": [ids explained on this run]}.
    """
    written = []
    for trace_id in ids if ids is not None else [r.trace_id for r in _decisions(store)]:
        if store.read_trace(PREFIX + trace_id) is not None:  # published once, never rewritten
            continue
        explanation = explain(store, trace_id)
        key = PREFIX + explanation["trace_id"]
        if store.read_trace(key) is None:
            store.write_trace(key, AGENT_ID, explanation)
            written.append(explanation["trace_id"])
    return {"written": written}


def explain(store: Store, check_or_event_id: str) -> dict[str, Any]:
    """Explain a trace id (check or event) or an observation id. KeyError if neither.

    Keys follow the order of flow section 10.
    """
    record = store.read_trace(check_or_event_id) or _verifier_trace(store, check_or_event_id)
    if record is None and check_or_event_id.startswith(_HOLD):  # no digest: the latest hold
        record = _latest_hold(store, check_or_event_id.removeprefix(_HOLD))
    if record is None:
        raise KeyError(check_or_event_id)
    payload = record.payload
    fields = {**payload, **payload.get("verdict", {})}  # the checker nests its verdict
    wanted = fields.get("evidence_obs") or fields.get("obs_ids") or []
    if payload.get("action") == "retract":  # it names only the observation taken back
        wanted = [payload["obs_id"]]
    known = {o.obs_id: o for o in store.list_observations(include_superseded=True)}
    memories = [known[i] for i in wanted if i in known]

    decoys = {o.decoy_id for o in memories} | set(payload.get("decoy_ids", []))
    learned = {(o.decoy_id, o.session_id) for o in memories}
    for obs in memories:  # the decoys that corroborated a memory learned it too
        # the promotion itself, not a later retraction: an old check must still read the same
        promotion = store.read_trace(f"verifier:promote:{obs.obs_id.partition(':')[0]}")
        if promotion is not None:
            decoys |= set(promotion.payload.get("decoy_ids", []))
            sources = [known[i] for i in promotion.payload.get("obs_ids", []) if i in known]
            learned |= {(o.decoy_id, o.session_id) for o in sources}
    if "session_id" in payload:  # an entity trace cites its session directly, not a memory
        learned |= {(decoy, payload["session_id"]) for decoy in payload.get("decoy_ids", [])}

    kind = _kind(payload) or payload.get("action", "event")
    rule = payload.get("rule")
    if kind == "check":
        rule = {key: payload.get(key) for key in ("gate_match", "gate_near")}
    return {
        "trace_id": record.trace_id,
        "agent_id": record.agent_id,
        "kind": kind,
        "moves_found": sorted({move for turn in payload.get("moves", []) for move in turn}),
        "family_id": fields.get("family_id") or (memories[0].family_id if memories else None),
        "state": fields.get("state"),
        "score": fields.get("score"),
        "scam_scores": fields.get("scam_scores", {}),
        "genuine_scores": fields.get("genuine_scores", {}),
        "rule": rule,
        "memories": [to_dict(o) for o in memories],
        "missing_obs": [i for i in wanted if i not in known],
        "decoys": sorted(decoys),
        "learned_by": [_session(store, decoy, sid) for decoy, sid in sorted(learned)],
        "graph_version": fields.get("graph_version"),
        "reply_key": fields.get("reply_key"),
        "trace": payload,  # the store rejects raw forwarded text in traces
    }


def _session(store: Store, decoy_id: str, session_id: str) -> dict[str, Any]:
    """Which decoy learned it where; `source` keeps real and simulated apart."""
    session = store.get_conversation(session_id)
    return {
        "decoy_id": decoy_id,
        "session_id": session_id,
        "source": session.source if session else None,
    }


def list_recent(store: Store, limit: int = 20) -> list[dict[str, Any]]:
    """Latest decisions (checks, promotions, quarantines, holds, retractions, entities),
    newest first."""
    return [
        {
            "trace_id": r.trace_id,
            "kind": _kind(r.payload),
            "agent_id": r.agent_id,
        }
        for r in _decisions(store)[: max(limit, 0)]
    ]


def _kind(payload: dict[str, Any]) -> str | None:
    """Which decision a trace records; None for traces that are not explained."""
    if "verdict" in payload:
        return "check"
    action = payload.get("action")
    return action if action in _DECISIONS else None


def _decisions(store: Store) -> list[TraceRecord]:
    # our own explanations carry "kind", never "verdict" or "action", so they drop out
    return [r for r in store.list_traces() if _kind(r.payload)]


def _verifier_trace(store: Store, obs_id: str) -> TraceRecord | None:
    base = obs_id.partition(":")[0]
    # latest decision first: a held observation may be quarantined or promoted afterwards,
    # and a promoted one taken back
    for action in ("retract", "quarantine", "promote"):
        record = store.read_trace(f"verifier:{action}:{base}")
        if record is not None:
            return record
    return _latest_hold(store, base)


def _latest_hold(store: Store, obs_id: str) -> TraceRecord | None:
    """One observation has a hold trace per set of evidence; the store lists newest first."""
    holds = store.list_traces(prefix=f"{_HOLD}{obs_id}:", limit=1)
    return holds[0] if holds else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m agents.auditor")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("id", nargs="?", help="trace id or observation id to print")
    target.add_argument("--all", action="store_true", help="publish every missing explanation")
    args = parser.parse_args(argv)
    with get_store() as store:  # flushes buffered writes on the way out
        if args.all:
            result: dict[str, Any] = run(store, now=datetime.now(UTC).isoformat())
        else:
            result = explain(store, args.id)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
