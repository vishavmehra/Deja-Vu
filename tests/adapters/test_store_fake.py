from dataclasses import replace

import pytest

from adapters.meko.fake import FakeStore
from adapters.meko.records import BenchmarkRow, EdgeRow, Family, StartRow
from adapters.meko.store import LiveStore, Store, get_store
from core.types import Assignment, Entity, Observation, Session, Turn


def session(sid="s1", version=1):
    turns = [Turn("scammer", "pay now", "en", {})]
    return Session(
        version, sid, "fam_x", "decoy_01", "rc_comply", 0.5, turns,
        "timeout", "simulated", "scam_1", "a1",
    )  # fmt: skip


def obs(oid="o1"):
    payload = {"from": "mv_isolate", "to": "mv_payment"}
    return Observation(1, oid, "fam_x", "transition", payload, "decoy_01", "s1", "private")


def bench(source):
    return BenchmarkRow(
        run_id="r", seed=7, condition="shared", metric="top1", value=0.5, n=10,
        ci_low=0.4, ci_high=0.6, source=source,
    )  # fmt: skip


@pytest.fixture
def store():
    return FakeStore()


def test_get_store_selects_by_env(monkeypatch):
    monkeypatch.setenv("DV_ENV", "test")
    assert isinstance(get_store(), FakeStore)
    monkeypatch.setenv("DV_ENV", "dev")
    assert isinstance(get_store(), LiveStore)  # construction makes no network call


def test_fake_refuses_outside_pytest(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    with pytest.raises(RuntimeError, match="never run on the fake"):
        FakeStore()


def test_stores_cover_the_interface_and_nothing_deletes():
    for cls in (FakeStore, LiveStore):
        assert issubclass(cls, Store) and not cls.__abstractmethods__
        assert not [n for n in dir(cls) if "delete" in n or "remove" in n]


def test_conversations_markers_and_moves(store):
    store.save_conversation(session(), "decoy_01")
    store.save_conversation(replace(session(), decoy_id="other"), "decoy_01")
    assert store.get_conversation("s1") == session()
    assert store.get_conversation("nope") is None
    store.set_turn_moves("s1", [{"mv_payment": 0.9}], "cartographer")
    store.set_turn_moves("s1", [{}], "cartographer")
    assert store.get_conversation("s1").turns[0].moves == {"mv_payment": 0.9}
    assert len(store.list_conversations("fam_x", missing_marker="tagged")) == 1
    store.set_marker("s1", "tagged", "cartographer")
    store.set_marker("s1", "tagged", "cartographer")
    assert store.list_conversations(missing_marker="tagged") == []
    assert len(store.list_conversations(missing_marker="traced")) == 1
    with pytest.raises(ValueError):
        store.set_marker("s1", "done", "cartographer")


def test_returned_records_are_copies(store):
    store.save_conversation(session(), "decoy_01")
    store.get_conversation("s1").turns.clear()
    assert len(store.get_conversation("s1").turns) == 1


def test_higher_schema_version_is_refused(store):
    with pytest.raises(ValueError):
        store.save_conversation(session(version=99), "decoy_01")
    store._sessions["s1"] = session(version=99)  # written by newer code
    with pytest.raises(ValueError):
        store.get_conversation("s1")


def test_promotion_supersedes_and_search_respects_privacy(store):
    store.add_private(obs(), "decoy_01")
    store.add_private(obs(), "decoy_01")
    assert store.search("mv_payment", agent_id="decoy_02") == []
    assert store.search("mv_payment", agent_id="decoy_01")[0].score == 1.0
    assert store.promote(["o1", "o1"], "verifier") == ["o1:shared"]
    assert store.promote(["o1"], "verifier") == ["o1:shared"]
    assert [o.status for o in store.list_observations()] == ["shared"]
    everything = store.list_observations(include_superseded=True)
    assert [o.status for o in everything] == ["private", "shared"]
    assert store.search("mv_payment", agent_id="decoy_02")[0].family_id == "fam_x"
    with pytest.raises(ValueError):
        store.add_private(replace(obs("o2"), status="shared"), "decoy_01")


def test_quarantine_blocks_promotion(store):
    store.add_private(obs(), "decoy_01")
    assert store.quarantine(["o1"], "verifier") == ["o1:quarantined"]
    assert store.quarantine(["o1"], "verifier") == ["o1:quarantined"]
    assert store.promote(["o1"], "verifier") == []
    assert store.list_observations(status="shared") == []


def test_counts_apply_once_per_key(store):
    delta = EdgeRow("fam_x", "mv_isolate", "mv_payment", "rc_comply", count=2, weighted_count=4.0)
    store.upsert_edge(delta, "s1", "cartographer")
    store.upsert_edge(delta, "s1", "cartographer")
    store.upsert_edge(delta, "s2", "cartographer")
    store.upsert_edge(replace(delta, count=0, weighted_count=0, shared_count=1), "o1", "verifier")
    (edge,) = store.list_edges("fam_x")
    assert (edge.count, edge.shared_count, edge.weighted_count) == (4, 1, 8.0)
    start = StartRow("fam_x", "mv_authority", 1)
    store.upsert_start(start, "s1", "cartographer")
    store.upsert_start(start, "s1", "cartographer")
    assert store.list_starts()[0].count == 1


def test_families_entities_assignments(store):
    family = Family("fam_x", "X", "impersonation", "2026-12-24T00:00:00Z")
    store.upsert_family(family, "cartographer")
    store.upsert_family(family, "cartographer")
    assert store.list_families() == [family]

    entity = Entity(1, "e1", "upi", "hash", "2026-12-24T00:00:00Z", ["s1"], "single")
    store.put_entity(entity, "tracer")
    store.put_entity(entity, "tracer")
    store.add_entity_session("e1", "s2", "tracer")
    store.add_entity_session("e1", "s2", "tracer")
    assert store.list_entities()[0].sessions == ["s1", "s2"]

    a = Assignment(1, "a1", "decoy_01", "fam_x", "mv_isolate", "rc_refuse", 0.3, "gap")
    store.create_assignment(a, "strategist")
    store.create_assignment(a, "strategist")
    assert store.list_open_assignments("decoy_01") == [a]
    assert store.take_assignment("a1", "s1", "decoy_01")
    assert store.take_assignment("a1", "s1", "decoy_01")
    assert not store.take_assignment("a1", "s2", "decoy_01")
    assert store.list_open_assignments() == []


def test_benchmark_rows_need_a_source(store):
    store.add_benchmark_row(bench("simulated"), "bench")
    store.add_benchmark_row(bench("simulated"), "bench")
    assert len(store.list_benchmark_rows(source="simulated")) == 1
    assert store.list_benchmark_rows(source="real") == []
    for bad in ("", "mixed", None):
        with pytest.raises(ValueError):
            store.add_benchmark_row(bench(bad), "bench")


def test_artifacts_and_knowledge(store, tmp_path):
    digest = store.put_artifact(b"v1", "playbook", "librarian")
    assert store.put_artifact(b"v1", "playbook", "librarian") == digest
    assert store.get_artifact(digest) == b"v1"
    path = tmp_path / "advisory.txt"
    path.write_text("police never arrest by video call", encoding="utf-8")
    store.upload_knowledge(path, "advisory", "setup")
    assert store.search("video arrest")[0].kind == "knowledge"


def test_trace_rejects_raw_text(store):
    for payload in ({"text": "hi"}, {"evidence": [{"Raw": "hi"}]}):
        with pytest.raises(ValueError):
            store.write_trace("c1", "checker", payload)
    store.write_trace("c1", "checker", {"state": "match"})
    store.write_trace("c1", "checker", {"state": "no_match"})
    record = store.read_trace("c1")
    assert (record.agent_id, record.payload, record.schema_version) == (
        "checker", {"state": "match"}, 1,
    )  # fmt: skip
    assert store.read_trace("c2") is None


def test_ids_with_colons_survive_supersession(store):
    store.add_private(obs("s1:3"), "decoy_01")
    assert store.promote(["s1:3"], "verifier") == ["s1:3:shared"]
    assert store.quarantine(["s1:3"], "verifier") == ["s1:3:quarantined"]


def test_list_traces_newest_first_with_prefix_and_limit(store):
    for trace_id in ("checker:1", "verifier:promote:o1", "checker:2"):
        store.write_trace(trace_id, "a", {"n": trace_id})
    store.write_trace("checker:1", "a", {"n": "again"})
    assert [t.trace_id for t in store.list_traces()] == [
        "checker:2", "verifier:promote:o1", "checker:1",
    ]  # fmt: skip
    assert [t.trace_id for t in store.list_traces("checker:", limit=1)] == ["checker:2"]
    assert store.list_traces("nope") == []
    with store as same:  # batching hooks are no-ops on the fake
        assert same is store and store.call_counts() == {}
