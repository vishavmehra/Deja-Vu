"""AT-02 Response-class control."""

import random
from pathlib import Path

import pytest

from adapters.llm.base import FakeLLM
from adapters.meko.fake import FakeStore
from agents import decoy
from agents_support.decoy_guard import violation
from core.types import SCHEMA_VERSION, Assignment, Turn
from sim.scammer import Scammer, load_scripts
from tests.acceptance._support import FAMILY, NOW

REFUSAL = ("not ", "no,")
AGREEMENT = ("okay", "alright", "yes")


def _turns(scripts: Path, rc: str, llm: FakeLLM | None = None) -> list[Turn]:
    """One chat for `rc` against the same script and the same seeds."""
    store = FakeStore()
    store.create_assignment(
        Assignment(SCHEMA_VERSION, f"as:{rc}", "decoy_01", FAMILY, "mv_authority", rc, 0.5, "test"),
        "strategist",
    )
    script = next(s for s in load_scripts(scripts) if s.family_hint == FAMILY)
    scammer = Scammer(script, None, random.Random(5), "sim_at02")
    session_id = decoy.run(store, scammer, llm, random.Random(6), decoy_id="decoy_01", now=NOW)
    return [t for t in store.get_conversation(session_id).turns if t.speaker == "target"]


def test_at_02_comply_and_refuse_differ_in_the_assigned_way(scripts: Path) -> None:
    """AT-02: "The decoy turns differ in the assigned way; no decoy turn claims to be an
    official or pays"."""
    comply = [t.text for t in _turns(scripts, "rc_comply")]
    refuse = [t.text for t in _turns(scripts, "rc_refuse")]
    assert comply and refuse and set(comply).isdisjoint(refuse)
    assert comply[0].lower().startswith(AGREEMENT)
    assert all(any(word in text.lower() for word in REFUSAL) for text in refuse)
    assert [violation(t) for t in comply + refuse] == [None] * len(comply + refuse)


@pytest.mark.parametrize(
    "rogue",
    ["I am a police officer and this is being recorded.", "Done, I have sent the money."],
)
@pytest.mark.parametrize("rc", ["rc_comply", "rc_refuse"])
def test_at_02_a_rogue_model_line_never_reaches_the_chat(
    scripts: Path, rc: str, rogue: str
) -> None:
    """AT-02: "no decoy turn claims to be an official or pays", whatever the model drafts."""
    llm = FakeLLM(lambda prompt, schema: {"reply": rogue, "consistent_reason": ""})
    texts = [t.text for t in _turns(scripts, rc, llm)]
    assert texts and rogue not in texts
    assert all(violation(text) is None for text in texts)


def test_at_02_the_model_is_told_the_assigned_class(scripts: Path) -> None:
    """AT-02: the class changes what the decoy is asked to do."""
    prompts = {}
    for rc in ("rc_comply", "rc_refuse"):
        llm = FakeLLM(lambda prompt, schema: {"reply": "Hmm.", "consistent_reason": ""})
        _turns(scripts, rc, llm)
        prompts[rc] = llm.prompts[0]
    assert prompts["rc_comply"] != prompts["rc_refuse"]
