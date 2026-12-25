"""The sample-script guards (D-53) and seeded reproducibility of what the runner stores."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from adapters.llm.base import FakeLLM
from adapters.meko.fake import FakeStore
from tests.orchestrate._support import LINES, NOW, run, state


def _mark_as_samples(scripts: Path, names: tuple[str, ...]) -> None:
    for name in names:
        (scripts / f"{name}.json").rename(scripts / f"sample_{name}.json")


def test_sample_sessions_carry_the_tag_in_every_stored_id(scripts: Path) -> None:
    _mark_as_samples(scripts, ("digital_arrest", "digital_arrest_2"))
    store = FakeStore()
    (summary,) = run(store, scripts)
    assert summary["round_id"] == "s7-sample-r0"
    for session in store.list_conversations():
        for stored in (session.session_id, session.assign_id, session.scammer_id):
            assert "s7-sample-r0" in stored
    (tagged,) = run(store, scripts, run_tag="again")  # sample on sample is allowed
    assert tagged["round_id"] == "s7-sample-again-r0"


def test_mixed_script_folder_is_refused(scripts: Path) -> None:
    _mark_as_samples(scripts, ("digital_arrest",))
    store = FakeStore()
    with pytest.raises(SystemExit, match="mixes sample and non-sample"):
        run(store, scripts)
    assert not store.list_assignments()


@pytest.mark.parametrize(("first", "found"), [("hidden", "hidden-script"), ("sample", "sample")])
def test_one_store_never_holds_both_kinds(scripts: Path, first: str, found: str) -> None:
    names = ("digital_arrest", "digital_arrest_2")
    if first == "sample":
        _mark_as_samples(scripts, names)
    store = FakeStore()
    run(store, scripts)
    if first == "sample":
        for name in names:
            (scripts / f"sample_{name}.json").rename(scripts / f"{name}.json")
    else:
        _mark_as_samples(scripts, names)
    before = state(store)
    with pytest.raises(SystemExit, match=f"already holds {found} sessions"):
        run(store, scripts, run_tag="other")
    assert state(store) == before


def test_sample_tag_is_reserved(scripts: Path) -> None:
    with pytest.raises(ValueError, match="kept for sample scripts"):
        run(FakeStore(), scripts, run_tag="sample-x")


def _fake_model() -> FakeLLM:
    """Deterministic: the reply depends on the prompt alone."""

    def respond(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        digest = hashlib.sha256(prompt.encode()).digest()
        if "choice" in schema["properties"]:
            return {"choice": 1 + digest[0] % 2}
        line = list(LINES.values())[digest[0] % 2]
        return {"message": line, "reply": "Who is this?", "consistent_reason": "x"}

    return FakeLLM(respond)


def _everything(store: FakeStore) -> str:
    """Every record the loop writes, in the order the store returns it."""
    records = (
        *state(store),
        store.list_starts(),
        store.list_families(),
        store.list_entities(),
        store.list_traces(),
    )
    return repr(records)


@pytest.mark.parametrize("model", [None, _fake_model], ids=["offline", "fake_model"])
def test_same_seed_and_scripts_write_identical_records(
    scripts: Path, model: Callable[[], FakeLLM] | None
) -> None:
    """Two fresh stores, two clocks: only the timestamps may differ."""
    written = []
    for clock in (NOW, "2027-01-01T00:00:00+00:00"):
        store = FakeStore()
        run(store, scripts, rounds=3, llm=model and model(), clock=lambda c=clock: c)
        day = clock[:10]  # the verifier and auditor key caps and records by day
        written.append(_everything(store).replace(clock, "<time>").replace(day, "<day>"))
    assert written[0] == written[1]
    assert "ses_as:s7-r2" in written[0]
