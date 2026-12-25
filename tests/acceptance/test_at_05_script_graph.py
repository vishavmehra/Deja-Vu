"""AT-05 Script graph."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from core import config
from core.script_model import from_rows, next_dist, predict_next
from core.taxonomy import MOVES
from orchestrate.runner import run_rounds
from tests.acceptance._support import NOW, SALT, KeywordTagger


def test_at_05_edges_match_the_sessions_and_distributions_sum_to_one(
    store: FakeStore, scripts: Path
) -> None:
    """AT-05: "Run 2 rounds; read edges; query next moves -> Counts match the sessions;
    distribution sums to 1"."""
    run_rounds(
        store,
        rounds=2,
        seed=7,
        scripts_dir=scripts,
        tagger=KeywordTagger(),
        salt=SALT,
        clock=lambda: NOW,
    )
    sessions = store.list_conversations()
    assert len(sessions) == 2 * config.DECOYS_PER_ROUND

    # Counted here by hand, independently of core.script_model.
    expected: Counter = Counter()
    for session in sessions:
        chain = [
            max(t.moves, key=t.moves.get)
            for t in session.turns
            if t.speaker != "target" and t.moves
        ]
        for a, b in zip(chain, chain[1:], strict=False):
            expected[session.family_hint, a, b, session.response_class] += 1
    edges = store.list_edges()
    assert expected
    assert {
        (e.family_id, e.from_move, e.to_move, e.response_class): e.count for e in edges
    } == dict(expected)

    # shared_count is the number of distinct corroborating chats, not of repeats.
    chats: dict = {}
    for obs in store.list_observations(status="shared"):
        step = (obs.family_id, obs.payload["from"], obs.payload["to"], obs.payload["given"])
        chats.setdefault(step, set()).add(obs.session_id)
    assert chats
    assert {
        (e.family_id, e.from_move, e.to_move, e.response_class): e.shared_count
        for e in edges
        if e.shared_count
    } == {step: len(sessions_seen) for step, sessions_seen in chats.items()}

    counts = from_rows([asdict(e) for e in edges], [asdict(s) for s in store.list_starts()])
    for family in {s.family_hint for s in sessions}:
        for move in MOVES:
            dist = next_dist(counts, family, move)
            assert sum(dist.values()) == pytest.approx(1.0)
            assert min(dist.values()) >= 0
        assert predict_next(counts, family, "mv_authority")  # corroborated edges exist
