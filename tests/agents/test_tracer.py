import json

import pytest

from adapters.meko.fake import FakeStore
from agents import tracer
from core.entities import hash_value
from core.types import Session, Turn

NOW = "2026-12-24T10:00:00+00:00"
SALT = "test-salt"
UPI = "payhere@dvtest"  # test-only handle, belongs to nobody


def session():
    turns = [
        Turn("target", "my number is 9000000001", "en", {}),
        Turn("scammer", "your order id is 123456789012, we have 9000000001", "en", {}),
        Turn("scammer", f"send it to {UPI} now", "en", {}),
    ]
    return Session(
        1, "s1", "fam_digital_arrest", "decoy_01", "rc_comply", 0.5, turns,
        "timeout", "simulated", "scam_1", None,
    )  # fmt: skip


def test_extracts_hashes_and_is_idempotent():
    store = FakeStore()
    store.save_conversation(session(), "decoy_01")

    assert tracer.run(store, salt=SALT, now=NOW) == {"sessions": 1, "entity_links": 1}

    [entity] = store.list_entities()
    assert (entity.kind, entity.tier, entity.sessions) == ("upi", "single", ["s1"])
    assert entity.value_hash == hash_value(UPI, SALT)
    assert UPI not in repr(entity)

    trace = store.read_trace(f"tracer:{entity.entity_id}:s1").payload
    assert UPI not in json.dumps(trace)
    evidence = json.loads(store.get_artifact(trace["artifact_hash"]))
    assert (evidence["value"], evidence["session_id"], evidence["turn_index"]) == (UPI, "s1", 2)
    assert evidence["turn_text"] == f"send it to {UPI} now"
    assert not {"score", "risk", "verdict"} & (set(trace) | set(evidence))

    assert tracer.run(store, salt=SALT, now=NOW) == {"sessions": 0, "entity_links": 0}
    assert store.list_entities() == [entity]


def test_empty_salt_is_refused():
    with pytest.raises(ValueError):
        tracer.run(FakeStore(), salt="", now=NOW)
