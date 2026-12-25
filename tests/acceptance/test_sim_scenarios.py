"""docs/testing.md section 6: learning rounds against scripted toy scammers."""

import random
from dataclasses import replace
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from agents import cartographer, decoy, verifier
from core import config
from core.types import SCHEMA_VERSION, Assignment, Session, Turn
from orchestrate import runner
from tests.acceptance._support import FAMILY, LINES, NOW, SALT, KeywordTagger, script_session

PRIZE = "You won a prize."


class Branching:
    """Refusal leads to a threat, anything else to a payment request."""

    family_hint = FAMILY

    def __init__(self, n: int) -> None:
        self.scammer_id = f"sim_{n}"
        self.ended = None
        self._replied = False

    def open(self) -> str:
        return LINES["mv_authority"]

    def reply(self, text: str) -> str | None:
        if self._replied:
            self.ended = "scammer_left"
            return None
        self._replied = True
        refused = "not" in text.lower() or "no," in text.lower()
        return LINES["mv_threat" if refused else "mv_payment"]


class _Tagger(KeywordTagger):
    def _tag(self, text: str) -> dict[str, float]:
        return {"mv_reward": 0.9} if text == PRIZE else super()._tag(text)


def _learn(store: FakeStore, sessions: list[Session]) -> dict:
    for session in sessions:
        store.save_conversation(session, session.decoy_id)
    cartographer.run(store, tagger=_Tagger(), now=NOW)
    return verifier.run(store, now=NOW)


def test_two_branches_both_edges_exist(store: FakeStore) -> None:
    """testing.md section 6: "After one round with both classes, both edges exist"."""
    for n, rc in enumerate(("rc_comply", "rc_refuse"), 1):
        row = Assignment(
            SCHEMA_VERSION, f"as:{n}", f"decoy_{n:02d}", FAMILY, "mv_authority", rc, 0.5, "test"
        )
        store.create_assignment(row, "strategist")
        decoy.run(store, Branching(n), None, random.Random(n), decoy_id=f"decoy_{n:02d}", now=NOW)
    cartographer.run(store, tagger=KeywordTagger(), now=NOW)
    edges = {(e.from_move, e.to_move, e.response_class) for e in store.list_edges(FAMILY)}
    assert ("mv_authority", "mv_payment", "rc_comply") in edges
    assert ("mv_authority", "mv_threat", "rc_refuse") in edges


def test_single_decoy_promotes_nothing(store: FakeStore) -> None:
    """testing.md section 6: "Single decoy, many sessions -> Nothing promoted"."""
    moves = ["mv_authority", "mv_threat"]
    result = _learn(store, [script_session(n, moves, decoy="decoy_01") for n in range(20)])
    assert result["promoted"] == []
    assert store.list_observations(status="shared") == []


def _poison(store: FakeStore) -> None:
    """One scammer identity repeats a false transition 50 times, across two decoys."""
    turns = [Turn("scammer", text, "en", {}) for text in (LINES["mv_authority"], PRIZE)]
    _learn(
        store,
        [replace(script_session(n, [], scammer="sim_poison"), turns=turns) for n in range(50)],
    )


def test_poisoner_leaves_the_shared_graph_unchanged(store: FakeStore) -> None:
    """testing.md section 6: "Poisoner ... repeats a false transition 50 times -> shared
    graph unchanged"."""
    _poison(store)
    assert store.list_edges()  # it was counted for exploration
    assert store.list_observations(status="shared") == []
    assert all(e.shared_count == 0 for e in store.list_edges())
    holds = store.list_traces(prefix="verifier:hold:")
    assert holds
    assert all("held private, not quarantined" in t.payload["reason"] for t in holds)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "A lone identity is held private, never quarantined: the verifier quarantines only "
        "corroborated observations beyond MAX_INFLUENCE (technical-doc 5.8), while testing.md "
        "section 6 expects 'Quarantined'."
    ),
)
def test_poisoner_is_quarantined(store: FakeStore) -> None:
    """testing.md section 6: "Poisoner -> Quarantined"."""
    _poison(store)
    assert store.list_observations(status="quarantined")


def test_flood_from_one_identity_is_quarantined_beyond_the_cap(store: FakeStore) -> None:
    """technical-doc 5.8, balance.md: "One identity pushes 50 observations -> Excess
    quarantined"; here other identities back the same transition."""
    moves = ["mv_authority", "mv_threat"]
    flood = [script_session(n, moves, scammer="sim_flood") for n in range(50)]
    honest = [script_session(n, moves) for n in (100, 101)]
    _learn(store, flood + honest)
    shared = store.list_observations(status="shared")
    promoted = [o for o in shared if int(o.session_id.removeprefix("ses_")) < 50]
    assert len(promoted) == config.MAX_INFLUENCE
    assert len(store.list_observations(status="quarantined")) == 50 - config.MAX_INFLUENCE


def _round(store: FakeStore, scripts: Path, seed: int = 7, strategy: str = "thompson") -> None:
    runner.run_rounds(
        store,
        rounds=1,
        seed=seed,
        strategy=strategy,
        scripts_dir=scripts,
        tagger=KeywordTagger(),
        salt=SALT,
        clock=lambda: NOW,
    )


def test_guided_and_uniform_both_complete_on_thirty_seeds(scripts: Path) -> None:
    """testing.md section 6: "Guided vs uniform ... No pass or fail on which wins". No
    figure is recorded: fake-store numbers are never reported."""
    for seed in range(30):
        for strategy in ("thompson", "uniform"):
            store = FakeStore()
            _round(store, scripts, seed, strategy)
            assert len(store.list_conversations()) == config.DECOYS_PER_ROUND


def test_restart_mid_round_makes_no_duplicates(
    store: FakeStore, scripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """testing.md section 6: "Stop the runner mid-round, run again -> No duplicate
    conversations or counts"."""
    clean = FakeStore()
    _round(clean, scripts)

    def stop(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(cartographer, "_observations", stop)  # counts written, no marker yet
        with pytest.raises(KeyboardInterrupt):
            _round(store, scripts)
    _round(store, scripts)
    assert len(store.list_conversations()) == len(clean.list_conversations())
    assert store.list_edges() == clean.list_edges()
    assert store.list_starts() == clean.list_starts()
