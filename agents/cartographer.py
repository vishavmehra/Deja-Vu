"""Cartographer: turns ended conversations into tagged turns, counts and private notes.

Reacts to conversations without a `tagged` marker (technical-doc section 4). Scammer text is
only ever passed to the tagger. Every write is keyed by session_id and the marker is set
last, so a run that fails part way is safe to repeat.

`shared_count` is never written here: only the verifier's promotions change it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from adapters.meko.records import EdgeRow, Family, StartRow
from adapters.meko.store import Store
from core.script_model import Counts, session_transitions, to_rows, update_counts
from core.taxonomy import FAMILY_CLASS
from core.types import SCHEMA_VERSION, Move, Observation, Session
from tagger.model import get_tagger

AGENT_ID = "cartographer"


class Tagger(Protocol):
    def tag_many(self, texts: Sequence[str]) -> list[dict[Move, float]]:
        """One {move: probability} per text; normalises the text itself."""
        ...


def run(store: Store, *, tagger: Tagger | None = None, now: str) -> dict[str, int]:
    """Process every untagged conversation. `now` is ISO 8601 UTC. Returns counts only."""
    summary = dict.fromkeys(
        ("sessions", "skipped_no_family", "families_created", "edges", "starts", "observations"), 0
    )
    pending = store.list_conversations(missing_marker="tagged")
    if not pending:
        return summary
    tagger = tagger or get_tagger()
    families = {f.family_id for f in store.list_families()}

    for session in pending:
        family = session.family_hint
        if family is None:  # left unmarked: family discovery (P1) may claim it later
            summary["skipped_no_family"] += 1
            continue
        if family not in families:
            label = family.removeprefix("fam_").replace("_", " ")
            scam_class = FAMILY_CLASS.get(family, "unknown")
            store.upsert_family(Family(family, label, scam_class, now), AGENT_ID)
            families.add(family)
            summary["families_created"] += 1

        tagged = _tag(store, session, tagger)
        rows = to_rows(update_counts(Counts(), tagged))
        for row in rows["edge"]:
            store.upsert_edge(EdgeRow(**row), session.session_id, AGENT_ID)
        for row in rows["start"]:
            store.upsert_start(StartRow(**row), session.session_id, AGENT_ID)
        notes = _observations(tagged, family)
        for obs in notes:
            # The note is the decoy's own private memory; the trace says who derived it.
            # VERIFY IN MEKO: U-01, whether the verifier may later promote another agent's memory
            store.add_private(obs, obs.decoy_id)
            summary["observations"] += 1
        if notes:
            store.write_trace(
                f"{AGENT_ID}:derive:{session.session_id}",
                AGENT_ID,
                {
                    "action": "derive",
                    "session_id": session.session_id,
                    "decoy_id": session.decoy_id,
                    "obs_ids": [obs.obs_id for obs in notes],
                },
            )
        store.set_marker(session.session_id, "tagged", AGENT_ID)
        summary["edges"] += len(rows["edge"])
        summary["starts"] += len(rows["start"])
        summary["sessions"] += 1
    return summary


def _tag(store: Store, session: Session, tagger: Tagger) -> Session:
    """Tag the scammer turns, store the moves, and return the session as stored."""
    heard = [i for i, turn in enumerate(session.turns) if turn.speaker != "target"]
    moves: list[dict[Move, float]] = [{} for _ in session.turns]
    # One call per turn: the tagger's per-sentence budget (D-38) is per call, so a batched
    # session would tag the sentences of its later long turns not at all.
    for i in heard:
        moves[i] = tagger.tag_many([session.turns[i].text])[0]
    store.set_turn_moves(session.session_id, moves, AGENT_ID)
    # Count from what the store holds: on a retry the first tagging wins, so counts and
    # notes always match the stored moves.
    stored = store.get_conversation(session.session_id) or session
    return replace(session, turns=stored.turns)


def _observations(session: Session, family: str) -> list[Observation]:
    """One private note per transition, repeats kept."""
    stem = f"obs-{session.session_id}".replace(":", "_")  # ":" marks a superseding status
    return [
        Observation(
            schema_version=SCHEMA_VERSION,
            obs_id=f"{stem}-{n}",
            family_id=family,
            kind="transition",
            payload={"from": a, "to": b, "given": rc},
            decoy_id=session.decoy_id,
            session_id=session.session_id,
            status="private",
        )
        for n, (a, b, rc) in enumerate(session_transitions(session))
    ]
