"""One contract, three stores (docs/checklist.md D-5): FakeStore, LiveStore, and LiveStore
flushed and rebuilt from Meko after every call. "Meko" is the in-test imitation of the
documented replies, so this proves our semantics agree, not that Meko behaves that way.

Not covered, because Meko decides it: which rows `search` returns for a query and their scores,
the `datapack` argument (the fake ignores it), and the id `upload_knowledge` returns versus the
`ref_id` a knowledge hit carries (the fake uses one id for both; live is unconfirmed).
"""

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from adapters.meko.client import MekoClient
from adapters.meko.fake import FakeStore
from adapters.meko.records import BenchmarkRow, EdgeRow, Family, GraphVersionRow, StartRow
from adapters.meko.store import LiveStore, Store
from core.types import Assignment, Entity
from tests.adapters.test_live_store import Server, assignment, obs, session
from tests.adapters.test_live_store import server as server  # noqa: F401  (fixture)


class KnowledgeServer(Server):
    def __init__(self):
        super().__init__()
        self.documents = {}  # (pack, content hash) -> text

    def __call__(self, request):
        if request.url.host == "upload.test":
            body = request.read().split(b"\r\n\r\n")[-1].split(b"\r\n--")[0]
            pack, digest = request.url.path.strip("/").split("/")
            self.documents[pack, digest] = body.decode()
            return httpx.Response(204)
        return super().__call__(request)

    def knowledgebase_upload_document(self, content_hash, datapack_id, **args):
        url = f"https://upload.test/{datapack_id}/{content_hash}"
        return {"url": url, "fields": {}, "key": f"key-{content_hash}", "already_uploaded": False}

    def knowledgebase_search(self, datapack_id, **args):
        rows = [
            {"id": f"chunk-{h}", "document_id": h, "chunk_text": text, "distance": 0.1}
            for (pack, h), text in self.documents.items()
            if pack == datapack_id
        ]
        rows += super().knowledgebase_search(datapack_id, **args)["results"]  # promoted
        return {"results": rows, "count": len(rows)}

    def context_search(self, datapack_id, **args):
        reply = super().context_search(datapack_id, **args)
        reply["results"]["knowledge_base"] += [
            {"id": f"chunk-{h}", "document_id": h, "chunk_text": text, "distance": 0.1}
            for (pack, h), text in self.documents.items()
            if pack == datapack_id
        ]
        return reply


def live(backend):
    return LiveStore(MekoClient(httpx.MockTransport(backend), sleep=lambda _: None))


class Reloading:
    """Every call is followed by a flush and a brand new LiveStore on the same backend."""

    def __init__(self, backend):
        self.backend, self.store = backend, live(backend)

    def __getattr__(self, name):
        def call(*args, **kwargs):
            result = getattr(self.store, name)(*args, **kwargs)
            self.last_search = self.store.last_search  # a new store has searched nothing
            self.store.flush()
            self.store = live(self.backend)
            return result

        return call


@pytest.fixture(params=["fake", "live", "live-reloaded"])
def store(request, server):  # noqa: F811
    if request.param == "fake":
        yield FakeStore()
        return
    backend = KnowledgeServer()
    made = live(backend) if request.param == "live" else Reloading(backend)
    yield made
    made.flush()  # nothing left for the exit hook


def test_suite_names_every_store_method():
    source = Path(__file__).read_text(encoding="utf-8")
    assert [m for m in Store.__abstractmethods__ if f"store.{m}(" not in source] == []


def test_conversations(store):
    store.save_conversation(session("s1"), "decoy_01")
    store.save_conversation(replace(session("s1"), decoy_id="second"), "decoy_01")
    store.save_conversation(session("s2"), "decoy_01")
    assert store.get_conversation("s1") == session("s1")
    assert store.get_conversation("nope") is None
    store.set_turn_moves("s1", [{"mv_payment": 0.9}], "cartographer")
    store.set_turn_moves("s1", [{}], "cartographer")
    assert store.get_conversation("s1").turns[0].moves == {"mv_payment": 0.9}
    store.set_marker("s1", "tagged", "cartographer")
    store.set_marker("s1", "tagged", "cartographer")
    assert [s.session_id for s in store.list_conversations("fam_x")] == ["s1", "s2"]
    assert [s.session_id for s in store.list_conversations(missing_marker="tagged")] == ["s2"]
    assert store.list_conversations("fam_other") == []
    for bad, error in [
        (lambda: store.set_marker("nope", "tagged", "a"), KeyError),
        (lambda: store.set_marker("s1", "done", "a"), ValueError),
        (lambda: store.set_turn_moves("s1", [], "a"), ValueError),
        (lambda: store.set_turn_moves("nope", [{}], "a"), KeyError),
        (
            lambda: store.save_conversation(replace(session("s9"), schema_version=99), "a"),
            ValueError,
        ),
    ]:
        with pytest.raises(error):
            bad()


def test_observations_and_search(store):
    assert store.add_private(obs(), "decoy_01") == "o1"
    store.add_private(replace(obs(), decoy_id="second"), "decoy_01")
    store.add_private(obs("o2"), "decoy_01")
    assert [o.decoy_id for o in store.list_observations(status="private")] == ["decoy_01"] * 2
    assert store.search("mv_payment", agent_id="decoy_02") == []
    assert {h.ref_id for h in store.search("mv_payment", agent_id="decoy_01")} == {"o1", "o2"}
    assert store.promote(["o1", "o1"], "verifier") == ["o1:shared"]
    assert store.promote(["o1"], "verifier") == ["o1:shared"]
    assert store.quarantine(["o2"], "verifier") == ["o2:quarantined"]
    assert store.quarantine(["o2"], "verifier") == ["o2:quarantined"]
    assert store.promote(["o2"], "verifier") == []
    (hit,) = store.search("mv_payment", agent_id="decoy_02")
    assert (hit.ref_id, hit.kind, hit.family_id) == ("o1:shared", "observation", "fam_x")
    assert [o.obs_id for o in store.list_observations()] == ["o1:shared", "o2:quarantined"]
    assert len(store.list_observations(include_superseded=True)) == 4
    assert store.list_observations(family="fam_other") == []
    assert store.list_observations(kind="entity") == []
    with pytest.raises(ValueError):
        store.add_private(replace(obs("o3"), status="shared"), "decoy_01")
    for unknown in (lambda: store.promote(["zz"], "v"), lambda: store.quarantine(["zz"], "v")):
        with pytest.raises(KeyError):
            unknown()


def test_families_edges_starts(store):
    family = Family("fam_x", "X", "impersonation", "2026-12-25T00:00:00Z")
    store.upsert_family(family, "c")
    store.upsert_family(replace(family, label="second"), "c")
    assert store.list_families() == [family]
    delta = EdgeRow("fam_x", "mv_isolate", "mv_payment", "rc_comply", count=2, weighted_count=4.0)
    for key in ("s1", "s1", "s2"):
        store.upsert_edge(delta, key, "c")
    (edge,) = store.list_edges("fam_x")
    assert (edge.count, edge.shared_count, edge.weighted_count) == (4, 0, 8.0)
    start = StartRow("fam_x", "mv_authority", 1)
    store.upsert_start(start, "s1", "c")
    store.upsert_start(start, "s1", "c")
    assert store.list_starts("fam_x") == [start]
    assert store.list_edges("fam_other") == store.list_starts("fam_other") == []


def test_entities_and_graph_versions(store):
    entity = Entity(1, "e1", "upi", "hash", "2026-12-25T00:00:00Z", ["s1"], "single")
    store.put_entity(entity, "tracer")
    store.put_entity(replace(entity, sessions=["s2"], tier="confirmed"), "tracer")
    store.add_entity_session("e1", "s3", "tracer")
    store.add_entity_session("e1", "s3", "tracer")
    (got,) = store.list_entities("s2")
    assert (got.sessions, got.tier) == (["s1", "s2", "s3"], "single")
    assert store.list_entities("s9") == []
    with pytest.raises(KeyError):
        store.add_entity_session("nope", "s1", "tracer")
    for version in (2, 1):
        store.add_graph_version(GraphVersionRow("fam_x", version, "t", "h"), "librarian")
    store.add_graph_version(GraphVersionRow("fam_x", 1, "t", "other"), "librarian")
    assert [(v.version, v.artifact_hash) for v in store.list_graph_versions("fam_x")] == [
        (1, "h"), (2, "h"),
    ]  # fmt: skip


def test_assignments_and_benchmark_rows(store):
    for aid in ("z", "a"):
        store.create_assignment(assignment(aid), "strategist")
    store.create_assignment(replace(assignment("z"), reason="second"), "strategist")
    assert [a.assign_id for a in store.list_assignments("fam_x")] == ["z", "a"]
    assert store.take_assignment("z", "s1", "d")
    assert store.take_assignment("z", "s1", "d")
    assert not store.take_assignment("z", "s2", "d")
    assert store.list_open_assignments("decoy_01") == [assignment("a")]
    assert isinstance(store.list_open_assignments()[0], Assignment)
    with pytest.raises(KeyError):
        store.take_assignment("nope", "s1", "d")
    row = BenchmarkRow(
        run_id="r", seed=7, condition="c", metric="m", value=1.0, n=1,
        ci_low=0, ci_high=1, source="simulated",
    )  # fmt: skip
    store.add_benchmark_row(row, "bench")
    store.add_benchmark_row(replace(row, value=2.0), "bench")
    assert store.list_benchmark_rows("simulated", "r") == [row]
    assert store.list_benchmark_rows("real") == []
    with pytest.raises(ValueError):
        store.add_benchmark_row(replace(row, source="mixed"), "bench")


def test_artifacts_and_knowledge(store):
    digest = store.put_artifact(b"v1", "playbook.json", "librarian")
    assert store.put_artifact(b"v1", "playbook.json", "librarian") == digest
    assert store.get_artifact(digest) == b"v1"
    with pytest.raises(KeyError):
        store.get_artifact("unknown")
    assert store.upload_knowledge(b"police never arrest by video", "advisory", "setup")
    assert [h.kind for h in store.search("video arrest")] == ["knowledge"]
    assert store.last_search[0].match_quality
    assert [h.kind for h in store.search_knowledge("video arrest")] == ["knowledge"]
    # Meko's report is opaque and may be absent: only the shape is shared
    assert all(isinstance(g.report, dict) and g.datapack for g in store.learning_gaps())
    big = b"x" * (5 * 1024 * 1024 + 1)
    with pytest.raises(ValueError):
        store.put_artifact(big, "big.txt", "librarian")
    with pytest.raises(ValueError):
        store.upload_knowledge(big, "big.txt", "setup")


def test_refresh_and_purpose_keep_state(store):
    store.create_assignment(assignment("a"), "strategist")
    with store.purpose("console"):
        store.refresh()
        assert [x.assign_id for x in store.list_assignments()] == ["a"]
    assert all(isinstance(v, dict) for v in store.purpose_counts().values())


def test_traces(store):
    for trace_id in ("checker:1", "verifier:promote:o1", "checker:2"):
        store.write_trace(trace_id, "a", {"n": trace_id})
    store.write_trace("checker:1", "b", {"n": "second"})
    record = store.read_trace("checker:1")
    assert (record.agent_id, record.payload) == ("a", {"n": "checker:1"})
    assert store.read_trace("nope") is None
    assert [t.trace_id for t in store.list_traces()] == [
        "checker:2", "verifier:promote:o1", "checker:1",
    ]  # fmt: skip
    assert [t.trace_id for t in store.list_traces("checker:", 1)] == ["checker:2"]
    with pytest.raises(ValueError):
        store.write_trace("c", "a", {"evidence": [{"Text": "hi"}]})


def test_shared_count_retraction_applies_once_and_stops_at_zero(store):
    def delta(shared: int) -> EdgeRow:
        return EdgeRow("fam_x", "mv_isolate", "mv_payment", "rc_comply", shared_count=shared)

    def shared() -> int:
        (edge,) = store.list_edges("fam_x")
        return edge.shared_count

    for key in ("shared:s1", "shared:s2", "shared:s1"):
        store.upsert_edge(delta(1), key, "verifier")
    assert shared() == 2
    for _ in range(2):  # the repeat changes nothing
        store.upsert_edge(delta(-1), "retract:s1", "verifier")
    assert shared() == 1
    store.upsert_edge(delta(-5), "retract:s2", "verifier")
    assert shared() == 0
    store.upsert_edge(delta(1), "shared:s3", "verifier")
    assert shared() == 1  # no hidden debt below zero


def test_unknown_move_names_are_refused(store):
    store.save_conversation(session("s1"), "decoy_01")
    bad_turns = [replace(session("s2").turns[0], moves={"mv_bogus": 1.0})]
    for bad in [
        lambda: store.save_conversation(replace(session("s2"), turns=bad_turns), "decoy_01"),
        lambda: store.set_turn_moves("s1", [{"mv_bogus": 1.0}], "cartographer"),
        lambda: store.upsert_start(StartRow("fam_x", "mv_bogus", 1), "k", "cartographer"),
        lambda: store.add_private(replace(obs(), payload={"from": "mv_bogus"}), "decoy_01"),
        lambda: store.add_private(replace(obs(), payload={"to": "mv_bogus"}), "decoy_01"),
        lambda: store.upsert_edge(
            EdgeRow("fam_x", "mv_bogus", "mv_payment", "rc_comply", count=1), "k", "c"
        ),
        lambda: store.upsert_edge(
            EdgeRow("fam_x", "mv_payment", "mv_bogus", "rc_comply", count=1), "k", "c"
        ),
    ]:
        with pytest.raises(ValueError):
            bad()
    assert store.get_conversation("s2") is None
    assert store.list_starts() == []
    assert store.list_observations(include_superseded=True) == []
    assert store.list_edges() == []


def test_stored_observation_and_edge_with_unknown_moves_are_skipped_and_counted(server):  # noqa: F811
    """Load path: only the live store reads back records it did not check itself."""
    with live(server) as made:
        made.add_private(obs("good"), "decoy_01")
        made.add_private(replace(obs("bad"), payload={"from": "mv_threat"}), "decoy_01")
        made.upsert_edge(EdgeRow("fam_x", "mv_isolate", "mv_payment", "rc_comply"), "k1", "c")
        made.upsert_edge(EdgeRow("fam_x", "mv_threat", "mv_payment", "rc_comply"), "k2", "c")
    server.memories = [(p, i, t.replace("mv_threat", "mv_bogus")) for p, i, t in server.memories]
    fresh = live(server)
    assert [o.obs_id for o in fresh.list_observations()] == ["good"]
    assert [e.from_move for e in fresh.list_edges()] == ["mv_isolate"]
    assert fresh.skipped_counts() == {"observation": 1, "edge": 1}
