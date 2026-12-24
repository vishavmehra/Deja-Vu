"""Load the genuine-contact (hard-negative) models into shared memory.

Run: python -m tools.make_negative_set, then python -m tools.seed_negatives

DOCUMENTED EXCEPTION to technical-doc 5.8: these models are curated reference data built
from labelled conversations, not decoy observations, so this tool writes `shared_count`
directly and does not go through the verifier. It only writes families whose id starts
with `neg_`, with scam class `genuine`.

By default the models come from the hand-written `moves` on each turn, so they do not
depend on what the tagger can find. `--labels tagger` tags the text instead.

Writes are keyed by conversation id, so a repeated run changes nothing. The store is first
write wins: changed labels or text under the same ids are not picked up, and seeding one
store with the other labelling is refused.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from adapters.meko.records import EdgeRow, Family, StartRow
from adapters.meko.store import Store, get_store
from agents.checker import GENUINE_CLASS, Tagger
from core import config
from core.script_model import Counts, to_rows, update_counts
from core.types import SCHEMA_VERSION, Session, Turn
from tagger.model import get_tagger

AGENT_ID = "seeder"
ID_PREFIX = "neg_"  # keeps a bad input file from writing into a scam family
PROVENANCE = "synthetic, self-authored"
_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_PATH = "data/negatives/seed.jsonl"

Labels = Literal["hand", "tagger"]


def _session(record: dict, labels: Labels, tagger: Tagger | None) -> Session:
    """The labelled sender turns. Response class and propensity have no meaning for a
    genuine contact; alignment marginalises the class away, so any fixed one will do."""
    sender = [t for t in record["turns"] if t["speaker"] == "sender"]
    if labels == "hand":
        probs = [dict.fromkeys(t["moves"], 1.0) for t in sender]
    else:
        probs = [
            {m: p for m, p in found.items() if p > config.TAG_MIN}
            for found in tagger.tag_many([t["text"] for t in sender])
        ]
    return Session(
        schema_version=SCHEMA_VERSION,
        session_id=record["conversation_id"],
        family_hint=record["negative_id"],
        decoy_id=AGENT_ID,
        response_class="rc_comply",
        propensity=1.0,
        turns=[Turn("unknown", "", record["lang"], p) for p in probs],
        ended="timeout",
        source="simulated",
        scammer_id=AGENT_ID,
        assign_id=None,
    )


def seed(
    store: Store,
    *,
    now: str,
    labels: Labels = "hand",
    tagger: Tagger | None = None,
    path: str | Path = _DEFAULT_PATH,
) -> dict:
    """Write family, edge and start rows for every negative model and one trace.

    `now` is ISO 8601 UTC. A relative `path` is taken from the repo root. `tagger` is
    needed only for `labels="tagger"`. Raises ValueError, before writing anything, if any
    model would have no edges: the checker would not see that model at all.
    """
    if labels == "tagger" and tagger is None:
        raise ValueError('labels="tagger" needs a tagger')
    lines = (_REPO / path).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    bad = sorted({r["negative_id"] for r in records if not r["negative_id"].startswith(ID_PREFIX)})
    if bad:
        raise ValueError(f"negative_id must start with {ID_PREFIX!r}: {bad}")

    built = []  # (record, session, rows)
    for record in records:
        session = _session(record, labels, tagger)
        built.append((record, session, to_rows(update_counts(Counts(), session, shared=True))))

    names = {r["negative_id"]: f"{r['label']} ({PROVENANCE}; {labels} labels)" for r in records}
    if not names:
        raise ValueError(f"no conversations in {path}")
    empty = sorted(set(names) - {r["negative_id"] for r, _, rows in built if rows["edge"]})
    if empty:
        raise ValueError(f"no edges for {empty} with {labels} labels; nothing was written")
    clash = sorted(
        f.family_id
        for f in store.list_families()
        if f.family_id in names and f.label != names[f.family_id]
    )
    if clash:
        raise ValueError(f"already seeded with a different labelling or label: {clash}")

    for record, _, rows in built:
        family_id, key = record["negative_id"], record["conversation_id"]
        store.upsert_family(Family(family_id, names[family_id], GENUINE_CLASS, now), AGENT_ID)
        for row in rows["edge"]:
            store.upsert_edge(EdgeRow(**row), key, AGENT_ID)
        for row in rows["start"]:
            store.upsert_start(StartRow(**row), key, AGENT_ID)

    models = {}
    for family_id in sorted(names):
        sessions = [s for r, s, _ in built if r["negative_id"] == family_id]
        turns = [t for s in sessions for t in s.turns]
        models[family_id] = {
            "conversations": len(sessions),
            "turns": len(turns),
            "labelled_turns": sum(bool(t.moves) for t in turns),
            "edges": len(store.list_edges(family_id)),
            "starts": len(store.list_starts(family_id)),
        }

    summary = {"labels": labels, "provenance": PROVENANCE, "models": models}
    ids = "\n".join([labels, *sorted(r["conversation_id"] for r in records)])
    trace_id = f"seed_negatives_{hashlib.sha256(ids.encode()).hexdigest()[:12]}"
    store.write_trace(
        trace_id,
        AGENT_ID,
        {
            "schema_version": SCHEMA_VERSION,
            "at": now,
            **summary,
            "seeded": [
                {
                    "conversation_id": r["conversation_id"],
                    "negative_id": r["negative_id"],
                    "moves": [t.moves for t in s.turns],
                }
                for r, s, _ in built
            ],
        },
    )
    return {**summary, "trace_id": trace_id}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Seed the genuine-contact models.")
    parser.add_argument("--labels", choices=("hand", "tagger"), default="hand")
    labels = parser.parse_args(argv).labels
    now = datetime.now(UTC).isoformat(timespec="seconds")
    tagger = get_tagger() if labels == "tagger" else None
    print(json.dumps(seed(get_store(), now=now, labels=labels, tagger=tagger), indent=2))


if __name__ == "__main__":
    main()
