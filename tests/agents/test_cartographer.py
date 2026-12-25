from dataclasses import replace

from adapters.meko.fake import FakeStore
from agents import cartographer, verifier
from core.types import SCHEMA_VERSION, Session, Turn

NOW = "2026-12-24T00:00:00Z"
A, T, P = "mv_authority", "mv_threat", "mv_payment"


class FakeTagger:
    """The text names the move; "noise" is below TAG_MIN."""

    def tag_many(self, texts):
        return [{t: 0.9} if t.startswith("mv_") else {A: 0.2} for t in texts]


def session(sid, decoy, texts, family="fam_digital_arrest", propensity=0.5):
    turns = [
        Turn(speaker, text, "en", {})
        for move in texts
        for speaker, text in (("scammer", move), ("target", P))  # target text is never counted
    ]
    return Session(
        SCHEMA_VERSION, sid, family, decoy, "rc_refuse", propensity, turns,
        "scammer_left", "simulated", "scammer_1", None,
    )  # fmt: skip


def seeded():
    store = FakeStore()
    store.save_conversation(session("s1", "decoy_01", [A, T, P]), "decoy_01")
    store.save_conversation(session("s2", "decoy_02", [A, "noise", T]), "decoy_02")
    store.save_conversation(session("s3", "decoy_03", [T, P], propensity=0.25), "decoy_03")
    return store


def run(store):
    return cartographer.run(store, tagger=FakeTagger(), now=NOW)


def snapshot(store):
    return (
        store.list_families(),
        store.list_edges(),
        store.list_starts(),
        store.list_observations(include_superseded=True),
        store.list_conversations(),
    )


def test_three_sessions_change_edge_counts():
    store = seeded()
    assert run(store) == {
        "sessions": 3,
        "skipped_no_family": 0,
        "families_created": 1,
        "edges": 4,
        "starts": 3,
        "observations": 4,
    }
    edges = {(e.from_move, e.to_move): e for e in store.list_edges()}
    # s2's unconfident turn does not advance the chain: it still counts authority -> threat
    assert {k: (e.count, e.shared_count, e.weighted_count) for k, e in edges.items()} == {
        (A, T): (2, 0, 4.0),
        (T, P): (2, 0, 6.0),
    }
    assert {(s.move, s.count) for s in store.list_starts()} == {(A, 2), (T, 1)}
    assert store.list_families()[0].scam_class == "impersonation"
    assert store.list_conversations(missing_marker="tagged") == []
    assert store.get_conversation("s1").turns[0].moves == {A: 0.9}
    assert store.get_conversation("s1").turns[1].moves == {}


def test_observations_are_the_decoys_private_memory():
    store = seeded()
    run(store)
    notes = store.list_observations()
    assert {o.status for o in notes} == {"private"}
    assert {(o.session_id, o.decoy_id) for o in notes} == {
        ("s1", "decoy_01"),
        ("s2", "decoy_02"),
        ("s3", "decoy_03"),
    }
    assert notes[0].payload.keys() == {"from", "to", "given"}
    assert notes[0].payload["given"] == "rc_refuse"
    for note in notes:
        assert store._writers[note.obs_id] == note.decoy_id
    trace = store.read_trace("cartographer:derive:s1")
    assert trace is not None and trace.agent_id == "cartographer"
    assert trace.payload["decoy_id"] == "decoy_01"
    assert trace.payload["obs_ids"] == [o.obs_id for o in notes if o.session_id == "s1"]
    query = "fam_digital_arrest mv_authority"
    own = {h.ref_id for h in store.search(query, agent_id="decoy_01")}
    assert own == {o.obs_id for o in notes if o.decoy_id == "decoy_01"}
    assert store.search(query, agent_id="cartographer") == []


def test_verifier_promotes_across_decoys_private_memory():
    store = FakeStore()
    for n in (1, 2):
        chat = replace(session(f"s{n}", f"decoy_0{n}", [A, T]), scammer_id=f"sim_{n}")
        store.save_conversation(chat, chat.decoy_id)
    run(store)
    assert len(verifier.run(store, now=NOW)["promoted"]) == 2
    assert {o.decoy_id for o in store.list_observations(status="shared")} == {
        "decoy_01",
        "decoy_02",
    }


def test_repeated_transition_gives_one_note_each_time():
    store = FakeStore()
    store.save_conversation(session("s:1", "decoy_01", [A, A, A]), "decoy_01")
    run(store)
    assert [e.count for e in store.list_edges()] == [2]
    ids = [o.obs_id for o in store.list_observations()]
    assert len(set(ids)) == 2 and not any(":" in i for i in ids)


def test_each_turn_is_tagged_with_its_own_sentence_budget():
    batches = []

    class Recording(FakeTagger):
        def tag_many(self, texts):
            batches.append(len(texts))
            return super().tag_many(texts)

    cartographer.run(seeded(), tagger=Recording(), now=NOW)
    assert batches == [1] * 8  # the eight scammer turns, never the target's


def test_second_run_adds_nothing():
    store = seeded()
    run(store)
    before = snapshot(store)
    assert set(run(store).values()) == {0}
    assert snapshot(store) == before


def test_retry_after_a_failed_marker_adds_nothing(monkeypatch):
    store = seeded()
    with monkeypatch.context() as patch:
        patch.setattr(store, "set_marker", lambda *args: None)
        run(store)
    before = snapshot(store)[:4]
    run(store)
    assert snapshot(store)[:4] == before


def test_session_without_family_is_left_untagged():
    store = FakeStore()
    store.save_conversation(session("s1", "decoy_01", [A, T], family=None), "decoy_01")
    assert run(store)["skipped_no_family"] == 1
    assert store.list_edges() == []
    assert len(store.list_conversations(missing_marker="tagged")) == 1
