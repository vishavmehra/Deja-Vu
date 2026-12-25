"""AT-01 Text decoys."""

import random
from pathlib import Path

from adapters.llm.base import LLM, get_llm
from adapters.meko.fake import FakeStore
from adapters.meko.store import LiveStore, Store
from agents import decoy, strategist
from sim.scammer import Scammer, load_scripts
from tests.acceptance._support import FAMILY, NOW, live, live_llm_vars, write_scripts


def _one_chat(store: Store, scripts_dir: Path, llm: LLM | None, round_id: str) -> str:
    strategist.run(
        store,
        random.Random(1),
        n_assignments=1,
        decoy_ids=["decoy_01"],
        families=[FAMILY],
        round_id=round_id,
    )
    script = next(s for s in load_scripts(scripts_dir) if s.family_hint == FAMILY)
    scammer = Scammer(script, llm, random.Random(2), f"sim_{round_id}")
    session_id = decoy.run(store, scammer, llm, random.Random(3), decoy_id="decoy_01", now=NOW)
    assert session_id is not None
    return session_id


def _assert_conversation(store: Store, session_id: str) -> None:
    session = store.get_conversation(session_id)
    assert session is not None
    assert session.decoy_id == "decoy_01"
    assert {t.speaker for t in session.turns} == {"scammer", "target"}
    assert all(t.text for t in session.turns)


def test_at_01_conversation_holds_both_speakers(store: FakeStore, scripts: Path) -> None:
    """AT-01: "A conversation with both speakers exists in Meko with the decoy's id"."""
    _assert_conversation(store, _one_chat(store, scripts, None, "at01"))


class TestLive:
    """AT-01 in Meko itself. Point MEKO_DATAPACK_* at throwaway datapacks."""

    pytestmark = live(*live_llm_vars())

    def test_at_01_conversation_is_in_meko(self, tmp_path: Path) -> None:
        """AT-01: "A conversation with both speakers exists in Meko with the decoy's id"."""
        round_id = f"at01-{random.SystemRandom().randrange(10**9)}"
        with LiveStore() as first:
            session_id = _one_chat(first, write_scripts(tmp_path), get_llm(), round_id)
        _assert_conversation(LiveStore(), session_id)  # read back by a fresh store
