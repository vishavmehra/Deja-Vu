"""LiveStore against an in-memory imitation of the DOCUMENTED Meko replies. No network.

It proves our batching and folding, not Meko's behaviour.
"""

import base64
import hashlib
import json
import threading
from dataclasses import replace

import httpx
import pytest

from adapters.meko.client import MekoClient, MekoError
from adapters.meko.live import SESSION_MARK
from adapters.meko.records import BenchmarkRow, EdgeRow, Family, GraphVersionRow, StartRow
from adapters.meko.store import LiveStore
from core.types import Assignment, Entity, Observation, Session, Turn
from tests.live_guard import refused_packs


class Server:
    def __init__(self):
        self.memories = []  # (pack, id, text)
        self.conversations = {}  # session key -> dict (live: not per datapack)
        self.artifacts = {}
        self.promoted = []
        self.writers = []  # agent_id of each memory_add

    def __call__(self, request):
        body = json.loads(request.content)
        if body["method"] != "tools/call":
            if body["method"] == "initialize":
                return httpx.Response(200, json={"id": body["id"], "result": {}})
            return httpx.Response(202)
        name, args = body["params"]["name"], body["params"]["arguments"]
        data = getattr(self, name)(**args)
        result = {"content": [{"type": "text", "text": json.dumps(data)}]}
        return httpx.Response(200, json={"id": body["id"], "result": result})

    def conversation_create(self, session_id, title, agent_id, datapack_id):
        row = self.conversations.setdefault(
            session_id,
            {"id": f"c{len(self.conversations)}", "title": title, "agent_id": agent_id,
             "pack": datapack_id, "messages": {}},
        )  # fmt: skip
        return {"id": row["id"]}

    def conversation_add_message(self, conversation_id, seed, **args):
        row = next(c for c in self.conversations.values() if c["id"] == conversation_id)
        row["messages"].setdefault(seed, args)
        return {"status": "accepted"}

    def conversation_list(self, datapack_id, limit, offset):
        rows = [c for c in self.conversations.values() if c["pack"] == datapack_id]
        rows = [c for c in rows if c["messages"]]  # live Meko lists no empty conversation
        return {"conversations": rows[::-1][offset : offset + limit], "has_more": False}

    def conversation_get(self, conversation_id, **args):
        row = next(c for c in self.conversations.values() if c["id"] == conversation_id)
        # live Meko hands a JSON `output` back parsed
        messages = []
        for message in row["messages"].values():
            try:
                message = {**message, "output": json.loads(message["output"])}
            except ValueError:
                pass
            messages.append(message)
        return {"messages": messages}

    def memory_add(self, text, datapack_id, **args):
        self.writers.append(args.get("agent_id"))
        memory_id = f"m{len(self.memories)}"
        self.memories.append((datapack_id, memory_id, text))
        return {"results": [{"id": memory_id, "memory": text}]}

    def memory_get_all(self, datapack_id, page=1, page_size=100, promoted=False, **args):
        rows = [{"id": i, "data": t} for p, i, t in self.memories if p == datapack_id]
        if promoted:
            rows = [r for r in rows if r["id"] in self.promoted]
            return {"promoted_memories": rows, "total_pages": 1}
        rows.reverse()  # order is not documented, so the store must not rely on it
        pages = max(1, -(-len(rows) // page_size))
        return {"memories": rows[(page - 1) * page_size : page * page_size], "total_pages": pages}

    def memory_promote(self, memory_ids, **args):
        self.promoted += memory_ids
        return {"inserted_ids": memory_ids, "not_found_ids": []}

    def context_search(self, datapack_id, **args):
        rows = [(i, t) for p, i, t in self.memories if p == datapack_id]
        private = [{"id": i, "memory": t, "score": 0.5} for i, t in rows if i not in self.promoted]
        # live Meko left this bucket empty for promoted memories (2026-12-26)
        return {"results": {"memory": private, "knowledge_base": []}, "match_quality": "mid"}

    def knowledgebase_search(self, datapack_id, **args):
        rows = [
            {"id": f"k{i}", "chunk_text": t, "distance": 0.2,
             "metadata_filters": {"source": "memory", "memory_id": i}}
            for p, i, t in self.memories if p == datapack_id and i in self.promoted
        ]  # fmt: skip
        return {"results": rows, "count": len(rows)}

    def selflearning_status(self, datapack_id, **args):
        return {"quality": "low", "datapack": datapack_id}

    def artifact_put(self, content_base64, **args):
        digest = hashlib.sha256(base64.b64decode(content_base64)).hexdigest()
        self.artifacts[args["datapack_id"], digest] = content_base64
        return {"content_hash": digest}

    def artifact_get(self, content_hash, datapack_id, **args):
        if (datapack_id, content_hash) not in self.artifacts:
            return {"error": "not_found"}
        return {"content_base64": self.artifacts[datapack_id, content_hash]}


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("MEKO_API_KEY", "mko_tkn_test")
    for name in ("OPS", "INTEL", "FAM_X"):
        monkeypatch.setenv(f"MEKO_DATAPACK_{name}", f"pack-{name.lower()}")
    for name in ("FAM_DIGITAL_ARREST", "FAM_INVESTMENT"):
        monkeypatch.delenv(f"MEKO_DATAPACK_{name}", raising=False)
    return Server()


def make(server):
    return LiveStore(MekoClient(httpx.MockTransport(server), sleep=lambda _: None))


def session(sid="s1"):
    turns = [Turn("scammer", "pay now", "en", {})]
    return Session(
        1, sid, "fam_x", "decoy_01", "rc_comply", 0.5, turns,
        "timeout", "simulated", "scam_1", "a1",
    )  # fmt: skip


def obs(oid="o1"):
    payload = {"from": "mv_isolate", "to": "mv_payment"}
    return Observation(1, oid, "fam_x", "transition", payload, "decoy_01", "s1", "private")


def assignment(aid):
    return Assignment(1, aid, "decoy_01", "fam_x", "mv_isolate", "rc_refuse", 0.3, "gap")


def test_tables_batch_on_flush_and_reload(server):
    store = make(server)
    delta = EdgeRow("fam_x", "mv_isolate", "mv_payment", "rc_comply", count=2, weighted_count=4.0)
    family = Family("fam_x", "X", "impersonation", "2026-12-24T00:00:00Z")
    with store:
        store.upsert_family(family, "cartographer")
        for key in ("s1", "s1", "s2"):
            store.upsert_edge(delta, key, "cartographer")
        store.upsert_start(StartRow("fam_x", "mv_authority", 1), "s1", "cartographer")
        for aid in ("z", "a", "m"):
            store.create_assignment(assignment(aid), "strategist")
        for version in (2, 1):
            store.add_graph_version(GraphVersionRow("fam_x", version, "t", "h"), "librarian")
        assert store.take_assignment("a", "s1", "decoy_01")
        assert not store.take_assignment("a", "s2", "decoy_01")
        store.put_entity(Entity(1, "e1", "upi", "h", "t", ["s1"], "single"), "tracer")
        store.add_entity_session("e1", "s2", "tracer")
        store.add_benchmark_row(
            BenchmarkRow(
                run_id="r", seed=7, condition="c", metric="m", value=1.0, n=1,
                ci_low=0, ci_high=1, source="simulated",
            ),
            "bench",
        )  # fmt: skip
        assert server.memories == []  # nothing is sent before flush
    # one memory per (pack, table, agent): family, edge, start, assignment x2 (strategist and
    # decoy), graph, entity x2, bench
    assert len(server.memories) == 9
    assert set(server.writers) == {
        "cartographer", "strategist", "decoy_01", "librarian", "tracer", "bench",
    }  # fmt: skip

    fresh = make(server)
    assert fresh.list_families() == [family]
    (edge,) = fresh.list_edges("fam_x")
    assert (edge.count, edge.weighted_count) == (4, 8.0)
    assert fresh.list_starts()[0].count == 1
    assert [a.assign_id for a in fresh.list_assignments()] == ["z", "a", "m"]
    assert [a.assign_id for a in fresh.list_open_assignments("decoy_01")] == ["z", "m"]
    assert [v.version for v in fresh.list_graph_versions("fam_x")] == [1, 2]
    assert fresh.list_entities()[0].sessions == ["s1", "s2"]
    assert len(fresh.list_benchmark_rows("simulated")) == 1
    fresh.upsert_edge(delta, "s1", "cartographer")  # already counted: nothing to flush
    fresh.flush()
    assert len(server.memories) == 9
    assert "context_search" not in fresh.call_counts()
    assert fresh.call_counts()["memory_get_all"] == 3


def test_conversations_one_turn_each_moves_and_markers(server):
    store = make(server)
    store.save_conversation(session(), "decoy_01")
    store.save_conversation(replace(session(), decoy_id="other"), "decoy_01")
    store.save_conversation(session("s2"), "decoy_01")
    assert store.call_counts()["conversation_add_message"] == 2
    store.set_turn_moves("s1", [{"mv_payment": 0.9}], "cartographer")
    store.set_turn_moves("s1", [{}], "cartographer")
    store.set_marker("s1", "tagged", "cartographer")
    with pytest.raises(KeyError):
        store.set_marker("nope", "tagged", "cartographer")
    store.flush()
    assert json.loads(server.memories[-1][2])["dv_table"] == "marker"  # markers go last
    assert "pay now" not in "".join(text for _, _, text in server.memories)

    fresh = make(server)
    assert [s.session_id for s in fresh.list_conversations("fam_x")] == ["s1", "s2"]
    assert fresh.get_conversation("s1").turns[0].moves == {"mv_payment": 0.9}
    assert fresh.get_conversation("s1").decoy_id == "decoy_01"
    assert [s.session_id for s in fresh.list_conversations(missing_marker="tagged")] == ["s2"]
    assert fresh.get_conversation("nope") is None
    with pytest.raises(ValueError):
        fresh.save_conversation(replace(session("s9"), schema_version=99), "decoy_01")


def test_promotion_privacy_and_search(server):
    store = make(server)
    store.add_private(obs(), "decoy_01")
    store.add_private(obs(), "decoy_01")
    assert len(server.memories) == 1
    store.add_private(obs("o2"), "decoy_02")
    store.quarantine(["o2"], "verifier")
    assert [h.ref_id for h in store.search("mv_payment", agent_id="decoy_01")] == ["o1"]
    assert store.search("mv_payment", agent_id="decoy_02") == []
    assert store.promote(["o1", "o1"], "verifier") == ["o1:shared"]
    assert store.promote(["o1"], "verifier") == ["o1:shared"]
    assert store.promote(["o2"], "verifier") == []
    assert server.promoted == ["m0"]
    store.flush()

    fresh = make(server)
    assert [o.status for o in fresh.list_observations()] == ["quarantined", "shared"]
    assert len(fresh.list_observations(include_superseded=True)) == 4
    (hit,) = fresh.search("mv_payment", agent_id="decoy_03")
    assert (hit.ref_id, hit.family_id, hit.kind) == ("o1:shared", "fam_x", "observation")
    assert fresh.quarantine(["o1"], "verifier") == ["o1:quarantined"]
    fresh.flush()


def test_traces_read_locally_newest_first_one_turn_per_flush(server):
    store = make(server)
    with pytest.raises(ValueError):
        store.write_trace("c0", "checker", {"evidence": [{"Raw": "hi"}]})
    with store:
        store.write_trace("checker:1", "checker", {"state": "match"})
        store.write_trace("checker:1", "checker", {"state": "no_match"})
        store.write_trace("checker:2", "checker", {"state": "no_match"})
    assert store.call_counts()["conversation_add_message"] == 1

    fresh = make(server)
    assert fresh.read_trace("checker:1").payload == {"state": "match"}
    before = fresh.call_counts()
    assert fresh.read_trace("verifier:promote:o9") is None
    assert [t.trace_id for t in fresh.list_traces("checker:")] == ["checker:2", "checker:1"]
    assert len(fresh.list_traces(limit=1)) == 1
    assert fresh.call_counts() == before  # no call per read


def test_artifacts(server):
    store = make(server)
    digest = store.put_artifact(b"v1", "playbook.json", "librarian")
    assert store.put_artifact(b"v1", "playbook.json", "librarian") == digest
    assert store.call_counts()["artifact_put"] == 1
    assert make(server).get_artifact(digest) == b"v1"
    with pytest.raises(KeyError):
        store.get_artifact("unknown")
    with pytest.raises(ValueError):
        store.put_artifact(b"x" * (5 * 1024 * 1024 + 1), "big", "librarian")
    with pytest.raises(ValueError):
        store.upload_knowledge(b"x" * (5 * 1024 * 1024 + 1), "big.txt", "setup")


def test_evidence_artifacts_live_in_the_intel_pack(server):
    store = make(server)
    playbook = store.put_artifact(b"p", "playbook_fam_x_v1.json", "librarian")
    evidence = store.put_artifact(b"e", "evidence_ent_s1.json", "tracer")
    assert set(server.artifacts) == {("pack-ops", playbook), ("pack-intel", evidence)}
    fresh = make(server)
    assert (fresh.get_artifact(playbook), fresh.get_artifact(evidence)) == (b"p", b"e")


def test_trace_turn_body_carries_the_schema_version(server):
    with make(server) as store:
        store.write_trace("tracer:1", "tracer", {"action": "entity"})
    (turn,) = [t for c in server.conversations.values() for t in c["messages"].values()]
    assert json.loads(turn["output"]) == {"schema_version": 1, "trace_ids": ["tracer:1"]}


def test_large_batches_are_split(server):
    store = make(server)
    for i in range(200):
        store.create_assignment(assignment(f"a{i}"), "strategist")
    store.flush()
    assert 1 < len(server.memories) < 10
    assert [a.assign_id for a in make(server).list_assignments()] == [f"a{i}" for i in range(200)]


def test_rows_written_during_a_flush_are_kept_and_not_blocked(server):
    store = make(server)
    store.write_trace("checker:1", "checker", {"state": "match"})
    plain = server.memory_add
    finished = []

    def memory_add(**args):
        if not finished:  # another request writes while this upload is in flight
            other = threading.Thread(
                target=store.write_trace, args=("checker:2", "checker", {"state": "match"})
            )
            other.start()
            other.join(timeout=5)
            finished.append(not other.is_alive())
        return plain(**args)

    server.memory_add = memory_add
    store.flush()
    assert finished == [True]
    store.flush()
    assert [t.trace_id for t in make(server).list_traces()] == ["checker:2", "checker:1"]


def test_failed_flush_keeps_the_rows(server):
    store = make(server)
    store.create_assignment(assignment("a"), "strategist")
    plain = server.memory_add
    server.memory_add = lambda **args: {"error": "boom"}
    with pytest.raises(MekoError):
        store.flush()
    server.memory_add = plain
    store.flush()
    assert [a.assign_id for a in make(server).list_assignments()] == ["a"]


def test_search_timeout_raises_and_warm_store_reads_stay_local(server):
    store = make(server)
    store.warm()
    before = store.call_counts()
    store.list_families()
    store.list_edges("fam_x")
    store.write_trace("checker:1", "checker", {"state": "no_match"})
    assert store.call_counts() == before

    def slow(**args):
        raise httpx.ReadTimeout("slow")

    server.context_search = slow
    with pytest.raises(MekoError) as raised:
        store.search("mv_payment")
    assert raised.value.code == "timeout"
    assert store.call_counts()["context_search"] == 1
    store.flush()


def test_genuine_contact_families_use_the_negatives_pack(server, monkeypatch):
    family = Family("neg_bank_fraud_desk", "Bank desk", "genuine", "2026-12-25T00:00:00Z")
    start = StartRow("neg_bank_fraud_desk", "mv_authority", 1)
    monkeypatch.delenv("MEKO_DATAPACK_NEGATIVES", raising=False)
    with pytest.raises(MekoError, match="MEKO_DATAPACK_NEGATIVES"):
        make(server).upsert_family(family, "seeder")
    monkeypatch.setenv("MEKO_DATAPACK_NEGATIVES", "pack-neg")
    with make(server) as store:
        store.upsert_family(family, "seeder")
        store.upsert_start(start, "c1", "seeder")
    assert {pack for pack, _, _ in server.memories} == {"pack-neg"}
    fresh = make(server)  # the pack is read back on start-up
    assert (fresh.list_families(), fresh.list_starts()) == ([family], [start])


def test_first_save_wins_in_a_new_process(server):
    make(server).save_conversation(session(), "decoy_01")
    later = make(server)
    later.save_conversation(replace(session(), decoy_id="second"), "decoy_01")
    assert later.get_conversation("s1") == session()


def test_calls_are_counted_by_purpose(server):
    store = make(server)
    store.search("mv_payment")
    with store.purpose("console"):
        store.search("mv_payment")
        store.list_families()
    counts = store.purpose_counts()
    assert counts["check"]["context_search"] == 1
    # an empty knowledge bucket costs one knowledge search per pack (the fixture has one)
    assert counts["console"] == {"context_search": 1, "knowledgebase_search": 1}
    assert sum(sum(c.values()) for c in counts.values()) == sum(store.call_counts().values())
    with pytest.raises(ValueError), store.purpose("other"):
        pass


def test_refused_promotion_writes_a_shared_memory(server):
    store = make(server)
    store.add_private(obs(), "decoy_01")
    server.memory_promote = lambda **args: {"error": "datapack_access_denied"}
    assert store.promote(["o1"], "verifier") == ["o1:shared"]
    assert any('"status":"shared"' in text for _, _, text in server.memories)
    store.add_private(obs("o2"), "decoy_02")
    server.memory_promote = lambda **args: {"error": "free_tier_limit_reached"}
    with pytest.raises(MekoError):
        store.promote(["o2"], "verifier")
    store.flush()


def test_search_keeps_meko_quality_and_token_savings(server):
    plain = server.context_search

    def context_search(**args):
        return {**plain(**args), "agent_hint": "hint", "token_savings": {"tokens_saved": 5}}

    server.context_search = context_search
    store = make(server)
    store.search("mv_payment")
    (meta,) = store.last_search
    assert (meta.match_quality, meta.agent_hint) == ("mid", "hint")
    assert meta.token_savings == {"tokens_saved": 5}


def test_live_tests_run_only_on_declared_test_datapacks():
    env = {
        "DV_LIVE_TEST_DATAPACKS": "id-test-a, id-test-b,",
        "MEKO_DATAPACK_OPS": "id-test-a",
        "MEKO_DATAPACK_INTEL": " id-test-b ",
        "MEKO_DATAPACK_NEGATIVES": "",
        "MEKO_API_KEY": "x",
    }
    assert refused_packs(env) == []
    env["MEKO_DATAPACK_FAM_INVESTMENT"] = "id-real"
    env["DV_AT10_DATAPACK_ON"] = "id-real"
    assert refused_packs(env) == ["DV_AT10_DATAPACK_ON", "MEKO_DATAPACK_FAM_INVESTMENT"]
    # nothing declared: every set pack is refused, a "dv-test-" name included
    assert refused_packs({"MEKO_DATAPACK_OPS": "dv-test-x"}) == ["MEKO_DATAPACK_OPS"]


def test_same_key_in_two_datapacks_is_two_conversations(server):
    client = MekoClient(httpx.MockTransport(server), sleep=lambda _: None)
    first = client.open_conversation("pack-a", "k", "t", "agent")
    assert client.open_conversation("pack-a", "k", "t", "agent") == first
    assert client.open_conversation("pack-b", "k", "t", "agent") != first


def test_a_session_output_meko_parsed_and_stringified_still_loads(server):
    with make(server) as store:
        store.save_conversation(session("s1"), "decoy_01")
        store.save_conversation(session("s2"), "decoy_01")
    (first, _) = [c for c in server.conversations.values() if c["title"].startswith("dv-session")]
    ((_, message),) = first["messages"].items()
    body = json.loads(message["output"].removeprefix(SESSION_MARK))
    # as live Meko returned a JSON output on 2026-12-26: an object, the large integer a string
    message["output"] = json.dumps({**body, "seq": str(body["seq"])})
    assert [s.session_id for s in make(server).list_conversations()] == ["s1", "s2"]


def test_one_bad_record_is_skipped_and_the_rest_load(server, caplog):
    with make(server) as store:
        store.save_conversation(session("good"), "decoy_01")
        store.save_conversation(session("bad"), "decoy_01")
        store.set_turn_moves("good", [{"mv_payment": 0.9}], "cartographer")
        store.upsert_start(StartRow("fam_x", "mv_authority", 1), "k1", "cartographer")
        store.upsert_start(StartRow("fam_x", "mv_threat", 1), "k2", "cartographer")
    # corrupt what Meko holds: one start row, one moves row, one saved session
    server.memories = [
        (p, i, t.replace("mv_threat", "mv_bogus").replace("mv_payment", "mv_odd"))
        for p, i, t in server.memories
    ]
    for conversation in server.conversations.values():
        if conversation["title"] == "dv-session bad":
            (turn,) = conversation["messages"].values()
            body = json.loads(turn["output"].removeprefix(SESSION_MARK))
            body["session"]["turns"][0]["moves"] = {"mv_bogus": 1.0}
            turn["output"] = SESSION_MARK + json.dumps(body)
    fresh = make(server)
    fresh.refresh()
    fresh.refresh()  # a row is reported once, however often it is read
    assert [s.move for s in fresh.list_starts()] == ["mv_authority"]
    assert [s.session_id for s in fresh.list_conversations()] == ["good"]
    assert fresh.get_conversation("good").turns[0].moves == {}
    assert fresh.skipped_counts() == {"start": 1, "moves": 1, "session": 1}
    assert "pay now" not in caplog.text


def test_live_refuses_an_unknown_move_before_sending_the_memory(server):
    store = make(server)
    with pytest.raises(ValueError):
        store.add_private(replace(obs(), payload={"from": "mv_bogus"}), "decoy_01")
    edge = EdgeRow("fam_x", "mv_bogus", "mv_payment", "rc_comply", count=1)
    with pytest.raises(ValueError):
        store.upsert_edge(edge, "k", "cartographer")
    assert server.memories == [] and store.list_edges() == []


def test_a_memory_promoted_before_is_not_written_again(server):
    """A run that stopped between the promotion and its own save: Meko answers not_found."""
    store = make(server)
    store.add_private(obs(), "decoy_01")
    server.promoted.append(server.memories[-1][1])  # the earlier run's promotion
    server.memory_promote = lambda memory_ids, **args: {"not_found_ids": memory_ids}
    added = store.call_counts()["memory_add"]
    assert store.promote(["o1"], "verifier") == ["o1:shared"]
    assert store.call_counts()["memory_add"] == added
    store.flush()
