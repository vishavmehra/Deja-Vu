import inspect
import json

import pytest

from adapters.meko.fake import FakeStore
from adapters.meko.store import Store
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


def record_writers(store):
    """The agent_id of every store write made from here on, by method name."""
    seen = []

    def wrap(name, method):
        def spy(*args, **kwargs):
            bound = inspect.signature(method).bind(*args, **kwargs)
            seen.append((name, bound.arguments["agent_id"]))
            return method(*args, **kwargs)

        return spy

    for name, declared in vars(Store).items():
        if not name.startswith("search") and callable(declared):
            if "agent_id" in inspect.signature(declared).parameters:
                setattr(store, name, wrap(name, getattr(store, name)))
    return seen


def test_every_write_carries_the_tracers_agent_id() -> None:
    store = FakeStore()
    store.save_conversation(session(), "decoy_01")
    seen = record_writers(store)
    tracer.run(store, salt=SALT, now=NOW)
    wrote = {name for name, _ in seen}
    assert {"put_artifact", "put_entity", "write_trace", "set_marker"} <= wrote
    assert {agent for _, agent in seen} == {"tracer"}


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


# One invented value of every kind technical-doc 5.9 names.
EVERY_KIND = {
    "upi": "desk@dvtest",
    "ifsc": "ZZZZ0000001",
    "account": "000011112222",
    "phone": "9000000002",
    "url": "http://fake-kyc.example.in/verify",
    "wallet": "0x" + "ab12" * 10,
}
DICTATED = (
    "pay desk@dvtest IFSC ZZZZ0000001 account number 000011112222 call 9000000002 "
    "open http://fake-kyc.example.in/verify or send to " + "0x" + "ab12" * 10
)


def dictated(session_id: str, decoy_id: str) -> Session:
    return Session(
        1, session_id, "fam_digital_arrest", decoy_id, "rc_comply", 0.5,
        [Turn("scammer", DICTATED, "en", {})], "timeout", "simulated", f"scam-{decoy_id}", None,
    )  # fmt: skip


def test_no_kind_keeps_a_raw_value_outside_its_evidence_packet() -> None:
    store = FakeStore()
    store.save_conversation(dictated("s1", "decoy_01"), "decoy_01")
    assert tracer.run(store, salt=SALT, now=NOW)["entity_links"] == len(EVERY_KIND)

    entities = store.list_entities()
    assert {e.kind: e.value_hash for e in entities} == {
        kind: hash_value(value, SALT) for kind, value in EVERY_KIND.items()
    }
    traces = store.list_traces("tracer:")
    outside = repr(entities) + repr(traces)
    assert not [v for v in EVERY_KIND.values() if v in outside]
    evidence = [json.loads(store.get_artifact(t.payload["artifact_hash"])) for t in traces]
    assert {e["kind"]: e["value"] for e in evidence} == EVERY_KIND


def test_dictating_a_value_to_two_decoys_marks_and_shares_nothing() -> None:
    store = FakeStore()
    for session_id, decoy_id in (("s1", "decoy_01"), ("s2", "decoy_02")):
        store.save_conversation(dictated(session_id, decoy_id), decoy_id)
    tracer.run(store, salt=SALT, now=NOW)

    entities = store.list_entities()
    assert len(entities) == len(EVERY_KIND)
    # one entry per value with both sightings; tier rules and review are P1
    assert all((e.tier, e.sessions) == ("single", ["s1", "s2"]) for e in entities)
    assert store.list_observations() == []


def test_a_failed_evidence_write_leaves_no_entry_and_is_retried() -> None:
    class Down(FakeStore):
        down = True

        def put_artifact(self, data: bytes, name: str, agent_id: str) -> str:
            if self.down:
                raise RuntimeError("store down")
            return super().put_artifact(data, name, agent_id)

    store = Down()
    store.save_conversation(dictated("s1", "decoy_01"), "decoy_01")
    with pytest.raises(RuntimeError):
        tracer.run(store, salt=SALT, now=NOW)
    assert store.list_entities() == []
    store.down = False
    assert tracer.run(store, salt=SALT, now=NOW)["sessions"] == 1
