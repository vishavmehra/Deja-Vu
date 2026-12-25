"""Corroboration and promotion (technical-doc section 5.8, I-11)."""

from __future__ import annotations

from adapters.meko.fake import FakeStore
from agents import verifier
from core.config import MAX_INFLUENCE
from core.types import Observation, Session

NOW = "2026-12-24T10:00:00+00:00"
PAYLOAD = {"from": "mv_isolate", "to": "mv_handoff", "given": "rc_refuse"}


def add(store: FakeStore, obs_id: str, decoy: str, scammer: str) -> None:
    sid = f"s_{obs_id}"
    session = Session(
        1, sid, "fam_x", decoy, "rc_refuse", 0.5, [], "timeout", "simulated", scammer, None
    )
    store.save_conversation(session, decoy)
    obs = Observation(1, obs_id, "fam_x", "transition", PAYLOAD, decoy, sid, "private")
    store.add_private(obs, decoy)


def shared_count(store: FakeStore) -> int:
    return sum(e.shared_count for e in store.list_edges())


def test_single_decoy_repeating_never_promotes() -> None:
    store = FakeStore()
    add(store, "o1", "decoy_01", "sc_a")
    add(store, "o2", "decoy_01", "sc_b")
    assert verifier.run(store, now=NOW) == {"promoted": [], "quarantined": []}
    assert shared_count(store) == 0


def test_a_lone_sighting_gets_no_trace() -> None:
    store = FakeStore()
    add(store, "o1", "decoy_01", "sc_a")
    verifier.run(store, now=NOW)
    assert store.list_traces(prefix="verifier:") == []


def test_same_scammer_through_two_decoys_does_not_promote() -> None:
    store = FakeStore()
    add(store, "o1", "decoy_01", "sc_a")
    add(store, "o2", "decoy_02", "sc_a")
    assert verifier.run(store, now=NOW) == {"promoted": [], "quarantined": []}
    trace = store.read_trace("verifier:hold:o1")  # left private, with a reason
    assert trace is not None and trace.payload["session_ids"] == ["s_o1", "s_o2"]
    assert "against 1 scammer" in trace.payload["reason"]


def test_corroborated_pair_promotes_once_and_is_idempotent() -> None:
    store = FakeStore()
    add(store, "o1", "decoy_01", "sc_a")
    add(store, "o2", "decoy_02", "sc_b")
    assert verifier.run(store, now=NOW)["promoted"] == ["o1:shared", "o2:shared"]
    assert verifier.run(store, now=NOW) == {"promoted": [], "quarantined": []}
    assert shared_count(store) == 2  # one per promoted observation, not doubled by the re-run
    trace = store.read_trace("verifier:promote:o1")
    assert trace is not None and trace.agent_id == "verifier"
    assert trace.payload["obs_ids"] == ["o1", "o2"]
    assert trace.payload["decoy_ids"] == ["decoy_01", "decoy_02"]
    assert trace.payload["session_ids"] == ["s_o1", "s_o2"]
    assert trace.payload["reason"].startswith(
        "Seen in 2 session(s) by 2 decoy(s) against 2 scammer identity(ies)"
    )


def test_flood_from_one_identity_is_quarantined_past_the_cap() -> None:
    store = FakeStore()
    add(store, "honest", "decoy_00", "sc_honest")
    for i in range(MAX_INFLUENCE):
        add(store, f"bad{i:02}", f"decoy_{i + 1:02}", "sc_bad")
    verifier.run(store, now=NOW)
    for i in range(3):  # a later run the same day must remember the cap
        add(store, f"late{i}", f"decoy_{i + 50}", "sc_bad")
    result = verifier.run(store, now=NOW)
    assert result == {"promoted": [], "quarantined": [f"late{i}:quarantined" for i in range(3)]}
    assert shared_count(store) == MAX_INFLUENCE + 1
    assert store.read_trace("verifier:quarantine:late0") is not None
    add(store, "tomorrow", "decoy_60", "sc_bad")
    next_day = verifier.run(store, now="2026-12-25T00:00:00+00:00")
    assert next_day["promoted"] == ["tomorrow:shared"]


def test_identity_over_the_cap_cannot_witness_and_quarantine_is_final() -> None:
    store = FakeStore()
    add(store, "honest", "decoy_00", "sc_honest")
    for i in range(MAX_INFLUENCE):
        add(store, f"bad{i:02}", f"decoy_{i + 1:02}", "sc_bad")
    verifier.run(store, now=NOW)  # sc_bad has now used up the day
    for name, decoy, scammer in (("x", "decoy_50", "sc_bad"), ("y", "decoy_51", "sc_new")):
        sid = f"s_{name}"
        session = Session(
            1, sid, "fam_x", decoy, "rc_refuse", 0.5, [], "timeout", "simulated", scammer, None
        )
        store.save_conversation(session, decoy)
        payload = {**PAYLOAD, "from": "mv_reward"}  # a finding only these two report
        store.add_private(
            Observation(1, name, "fam_x", "transition", payload, decoy, sid, "private"), decoy
        )
    result = verifier.run(store, now=NOW)
    assert result == {"promoted": [], "quarantined": ["x:quarantined"]}
    assert verifier.run(store, now="2026-12-25T00:00:00+00:00")["promoted"] == []
    assert [o.status for o in store.list_observations() if o.obs_id.startswith("x")] == [
        "quarantined"
    ]


def add_chat(store: FakeStore, sid: str, decoy: str, scammer: str, transitions: int) -> None:
    """One conversation with `transitions` different observations."""
    session = Session(
        1, sid, "fam_x", decoy, "rc_refuse", 0.5, [], "timeout", "simulated", scammer, None
    )
    store.save_conversation(session, decoy)
    for n in range(transitions):
        payload = {**PAYLOAD, "from": f"mv_{n}"}
        obs = Observation(1, f"{sid}-{n:02}", "fam_x", "transition", payload, decoy, sid, "private")
        store.add_private(obs, decoy)


def test_two_honest_long_conversations_lose_nothing() -> None:
    store = FakeStore()
    add_chat(store, "s1", "decoy_01", "sc_a", 12)
    add_chat(store, "s2", "decoy_02", "sc_b", 12)
    result = verifier.run(store, now=NOW)
    assert len(result["promoted"]) == 24 and result["quarantined"] == []


def test_one_identity_reused_past_the_cap_in_conversations_is_capped() -> None:
    store = FakeStore()
    add_chat(store, "honest", "decoy_00", "sc_honest", 2)
    for i in range(MAX_INFLUENCE + 1):
        add_chat(store, f"s{i:02}", f"decoy_{i + 1:02}", "sc_bad", 2)
    result = verifier.run(store, now=NOW)
    over = f"s{MAX_INFLUENCE:02}"
    assert result["quarantined"] == [f"{over}-00:quarantined", f"{over}-01:quarantined"]
    assert len(result["promoted"]) == 2 * (MAX_INFLUENCE + 1)


def test_corroboration_min_sets_how_many_decoys_are_needed(monkeypatch) -> None:
    monkeypatch.setattr(verifier, "CORROBORATION_MIN", 3, raising=False)
    store = FakeStore()
    add(store, "o1", "decoy_01", "sc_a")
    add(store, "o2", "decoy_02", "sc_b")
    assert verifier.run(store, now=NOW)["promoted"] == []
    add(store, "o3", "decoy_03", "sc_c")
    assert len(verifier.run(store, now=NOW)["promoted"]) == 3


def test_sharing_disabled_promotes_nothing() -> None:
    store = FakeStore()
    add(store, "o1", "decoy_01", "sc_a")
    add(store, "o2", "decoy_02", "sc_b")
    assert verifier.run(store, now=NOW, sharing_enabled=False) == {
        "promoted": [],
        "quarantined": [],
    }
    assert store.list_observations(status="shared") == []
    assert shared_count(store) == 0
