"""AT-03 Coverage-guided strategist."""

import random

from adapters.meko.fake import FakeStore
from agents import cartographer, strategist
from tests.acceptance._support import FAMILY, NOW, KeywordTagger, script_session

DECOYS = [f"decoy_{n:02d}" for n in range(1, 7)]


def _seeded_store() -> FakeStore:
    store = FakeStore()
    session = script_session(1, ["mv_authority", "mv_threat", "mv_payment"])
    store.save_conversation(session, session.decoy_id)
    cartographer.run(store, tagger=KeywordTagger(), now=NOW)
    return store


def _ask(store: FakeStore) -> dict:
    return strategist.run(
        store,
        random.Random(7),
        n_assignments=6,
        decoy_ids=DECOYS,
        families=[FAMILY],
        round_id="at03",
    )


def test_at_03_same_seed_same_assignments_with_propensity_and_reason() -> None:
    """AT-03: "Seed, ask for 6 assignments twice -> Identical lists; each row has a
    propensity in (0, 1] and a reason"."""
    store = _seeded_store()
    first, second = _ask(_seeded_store()), _ask(store)
    again = _ask(store)
    assert first["assignments"] == second["assignments"] == again["assignments"]
    assert again["written"] == 0
    assert len(first["assignments"]) == 6
    for row in first["assignments"]:
        assert 0 < row["propensity"] <= 1
        assert row["reason"].strip()
