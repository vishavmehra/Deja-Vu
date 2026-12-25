import inspect
import json

from adapters.meko.fake import FakeStore
from adapters.meko.records import EdgeRow
from adapters.meko.store import Store
from agents import librarian
from core.types import Observation, Session, Turn

NOW = "2026-12-24T10:00:00+00:00"
FAMILY = "fam_digital_arrest"


def learn(store, obs_id, decoy, source, dest):
    sid = f"s-{obs_id}"
    store.save_conversation(
        Session(
            1, sid, FAMILY, decoy, "rc_comply", 0.5, [Turn("scammer", "x", "en", {})],
            "timeout", "simulated", f"scam-{decoy}", None,
        ),
        decoy,
    )  # fmt: skip
    payload = {"from": source, "to": dest, "given": "rc_comply"}
    store.add_private(
        Observation(1, obs_id, FAMILY, "transition", payload, decoy, sid, "private"), decoy
    )
    store.promote([obs_id], "verifier")
    store.upsert_edge(
        EdgeRow(FAMILY, source, dest, "rc_comply", 1, 1, weighted_count=2.0), obs_id, "verifier"
    )


def latest(store):
    row = store.list_graph_versions(FAMILY)[-1]
    return row.version, json.loads(store.get_artifact(row.artifact_hash))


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


def test_every_write_carries_the_librarians_agent_id() -> None:
    store = FakeStore()
    learn(store, "o1", "decoy_01", "mv_isolate", "mv_payment")
    seen = record_writers(store)
    librarian.run(store, now=NOW)
    assert {"put_artifact", "add_graph_version", "write_trace"} <= {name for name, _ in seen}
    assert {agent for _, agent in seen} == {"librarian"}


def test_versions_follow_shared_memory():
    store = FakeStore()
    assert librarian.run(store, now=NOW) == {}

    learn(store, "o1", "decoy_01", "mv_isolate", "mv_payment")
    # an uncorroborated edge must not show up
    store.upsert_edge(
        EdgeRow(FAMILY, "mv_reward", "mv_install", "rc_comply", count=5), "p", "cartographer"
    )
    assert librarian.run(store, now=NOW) == {FAMILY: 1}
    version, playbook = latest(store)
    assert version == 1
    assert playbook["moves"] == ["mv_isolate", "mv_payment"]
    assert playbook["edges"] == [
        {"from": "mv_isolate", "to": "mv_payment", "response_class": "rc_comply", "shared_count": 1}
    ]
    assert playbook["next_moves"]["mv_isolate"][0][0] == "mv_payment"
    assert (playbook["sessions"], playbook["decoys"], playbook["source"]) == (1, 1, "simulated")

    assert playbook["title"] == f"{FAMILY}: script seen so far"
    first, last = playbook["stages"]
    assert (first["move"], first["obs_ids"]) == ("mv_isolate", ["o1:shared"])
    assert first["branches"] == [
        {
            "to": "mv_payment",
            "response_class": "rc_comply",
            "shared_count": 1,
            "unconfirmed": True,
            "obs_ids": ["o1:shared"],
        }
    ]
    assert (last["move"], last["branches"]) == ("mv_payment", [])
    assert {"move": "mv_isolate", "response_class": "rc_refuse"} in playbook["unexplored"]
    assert {"move": "mv_isolate", "response_class": "rc_comply"} not in playbook["unexplored"]

    trace = store.read_trace(f"librarian:{FAMILY}:v1").payload
    assert (trace["obs_ids"], trace["decoy_ids"]) == (["o1:shared"], ["decoy_01"])
    assert trace["artifact_hash"] == store.list_graph_versions(FAMILY)[0].artifact_hash

    assert librarian.run(store, now=NOW) == {}
    assert len(store.list_graph_versions(FAMILY)) == 1

    learn(store, "o2", "decoy_02", "mv_payment", "mv_urgency")
    assert librarian.run(store, now=NOW) == {FAMILY: 2}
    version, playbook = latest(store)
    assert (version, playbook["sessions"], playbook["decoys"]) == (2, 2, 2)


def test_playbook_holds_no_raw_entity_value_or_chat_text():
    store = FakeStore()
    learn(store, "o1", "decoy_01", "mv_isolate", "mv_payment")
    payload = {"value": "payhere@dvtest"}
    store.add_private(
        Observation(1, "e1", FAMILY, "entity", payload, "decoy_01", "s-o1", "private"), "decoy_01"
    )
    store.promote(["e1"], "verifier")
    librarian.run(store, now=NOW)
    assert "payhere" not in json.dumps(latest(store)[1])


class _ExpiringStore(FakeStore):
    """Artifacts can expire; reads are recorded (each one restarts Meko's clock, U-06)."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[str] = []

    def get_artifact(self, artifact_hash: str) -> bytes:
        self.reads.append(artifact_hash)
        return super().get_artifact(artifact_hash)

    def expire(self, artifact_hash: str) -> None:
        del self._artifacts[artifact_hash]


def test_every_run_reads_every_version_and_restores_an_expired_latest() -> None:
    store = _ExpiringStore()
    learn(store, "o1", "decoy_01", "mv_isolate", "mv_payment")
    librarian.run(store, now=NOW)
    learn(store, "o2", "decoy_02", "mv_payment", "mv_urgency")
    librarian.run(store, now=NOW)
    hashes = [r.artifact_hash for r in store.list_graph_versions(FAMILY)]

    store.reads.clear()
    assert librarian.run(store, now=NOW) == {}
    assert set(store.reads) == set(hashes)

    store.expire(hashes[-1])
    assert librarian.run(store, now=NOW) == {}
    assert latest(store)[0] == 2  # same bytes put back, so the row's hash resolves again


def test_expired_version_that_cannot_be_rebuilt_waits_for_new_shared_memory() -> None:
    store = _ExpiringStore()
    learn(store, "o1", "decoy_01", "mv_isolate", "mv_payment")
    librarian.run(store, now=NOW)
    store.expire(store.list_graph_versions(FAMILY)[-1].artifact_hash)
    # a private edge elsewhere moves the predictions, not this family's shared memory
    store.upsert_edge(
        EdgeRow("fam_other", "mv_isolate", "mv_install", "rc_comply", shared_count=3),
        "x",
        "verifier",
    )
    assert librarian.run(store, now=NOW) == {}
    assert len(store.list_graph_versions(FAMILY)) == 1

    learn(store, "o2", "decoy_02", "mv_payment", "mv_urgency")
    assert librarian.run(store, now=NOW) == {FAMILY: 2}
