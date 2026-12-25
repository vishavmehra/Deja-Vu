import json
from dataclasses import replace

import pytest

from adapters.meko.fake import FakeStore
from agents import auditor, verifier
from core.types import Observation, Session, Turn

NOW = "2026-12-24T10:00:00+00:00"


def promoted_store(scammers=("scam_1", "scam_2")):
    store = FakeStore()
    for n in ("1", "2"):
        decoy = f"decoy_0{n}"
        store.save_conversation(
            Session(
                1, f"s{n}", "fam_digital_arrest", decoy, "rc_refuse", 0.5,
                [Turn("scammer", "x", "en", {})], "timeout", "simulated",
                scammers[int(n) - 1], None,
            ),
            decoy,
        )  # fmt: skip
        payload = {"from": "mv_isolate", "to": "mv_payment", "given": "rc_refuse"}
        obs = Observation(
            1, f"o{n}", "fam_digital_arrest", "transition", payload, decoy, f"s{n}", "private"
        )
        store.add_private(obs, "cartographer")
    verifier.run(store, now=NOW)
    return store


def write_check(store):
    """The shape agents/checker.py writes."""
    verdict = {
        "state": "match",
        "score": 1.5,
        "family_id": "fam_digital_arrest",
        "graph_version": 3,
        "evidence_obs": ["o1:shared"],
        "reply_key": "reply_match",
    }
    verdict["scam_scores"] = {"fam_digital_arrest": -1.0}
    verdict["genuine_scores"] = {"gen_bank": -4.0}
    moves = [{"mv_payment": 0.9, "mv_isolate": 0.8}]
    payload = {"verdict": verdict, "moves": moves, "gate_match": 1.2, "gate_near": 0.8}
    store.write_trace("c1", "checker", payload)


def test_explains_a_check():
    store = promoted_store()
    write_check(store)
    out = auditor.explain(store, "c1")
    assert out["kind"] == "check"
    assert [m["obs_id"] for m in out["memories"]] == ["o1:shared"]
    assert out["decoys"] == ["decoy_01", "decoy_02"]  # the corroborating decoy too
    assert (out["graph_version"], out["score"], out["family_id"]) == (3, 1.5, "fam_digital_arrest")
    assert out["rule"] == {"gate_match": 1.2, "gate_near": 0.8}
    assert out["moves_found"] == ["mv_isolate", "mv_payment"]
    assert out["genuine_scores"] == {"gen_bank": -4.0}
    assert out["reply_key"] == "reply_match"
    assert out["learned_by"] == [
        {"decoy_id": f"decoy_0{n}", "session_id": f"s{n}", "source": "simulated"} for n in "12"
    ]


def test_run_publishes_each_explanation_once():
    store = promoted_store()
    write_check(store)
    written = auditor.run(store, now=NOW)["written"]
    assert sorted(written) == ["c1", "verifier:promote:o1", "verifier:promote:o2"]
    published = store.read_trace("auditor:explain:c1")
    assert published.agent_id == "auditor"
    assert published.payload == auditor.explain(store, "c1")
    assert auditor.run(store, now=NOW) == {"written": []}
    assert auditor.run(store, now=NOW, ids=["c1"]) == {"written": []}


def test_cli_prints_an_explanation(monkeypatch, capsys):
    store = promoted_store()
    write_check(store)
    monkeypatch.setattr(auditor, "get_store", lambda: store)
    auditor.main(["c1"])
    assert json.loads(capsys.readouterr().out)["kind"] == "check"
    auditor.main(["--all"])
    assert "c1" in json.loads(capsys.readouterr().out)["written"]


def test_explains_a_promotion_and_lists_recent():
    store = promoted_store()
    out = auditor.explain(store, "o1:shared")
    assert (out["kind"], out["rule"]) == ("promote", verifier.RULE_PROMOTE)
    assert {m["obs_id"] for m in out["memories"]} == {"o1", "o2"}
    assert out["decoys"] == ["decoy_01", "decoy_02"]

    write_check(store)
    recent = auditor.list_recent(store)
    assert [e["trace_id"] for e in recent] == ["c1", "verifier:promote:o2", "verifier:promote:o1"]
    assert auditor.list_recent(store, limit=1) == recent[:1]


def test_explains_a_held_observation_once(monkeypatch):
    store = promoted_store(scammers=("scam_1", "scam_1"))  # same identity: not independent
    written = auditor.run(store, now=NOW)["written"]
    assert [i.rpartition(":")[0] for i in sorted(written)] == [
        "verifier:hold:o1",
        "verifier:hold:o2",
    ]
    out = auditor.explain(store, "o1")
    assert (out["kind"], out["rule"]) == ("hold", verifier.RULE_HOLD)
    assert out["trace"]["reason"]
    assert [e["session_id"] for e in out["learned_by"]] == ["s1", "s2"]
    assert auditor.list_recent(store)[0]["kind"] == "hold"

    def rewrite(*args):
        raise AssertionError("an explained decision must not be written again")

    monkeypatch.setattr(store, "write_trace", rewrite)
    assert auditor.run(store, now=NOW) == {"written": []}


def test_a_retraction_is_explained_and_no_longer_reads_as_promoted(monkeypatch):
    store = promoted_store()
    write_check(store)
    auditor.run(store, now=NOW)
    before = auditor.explain(store, "c1")
    store.quarantine(["o1:shared"], "verifier")
    verifier.run(store, now=NOW)

    assert auditor.run(store, now=NOW) == {"written": ["verifier:retract:o1"]}
    out = store.read_trace("auditor:explain:verifier:retract:o1").payload
    assert (out["kind"], out["rule"]) == ("retract", verifier.RULE_RETRACT)
    assert [(m["obs_id"], m["status"]) for m in out["memories"]] == [
        ("o1:quarantined", "quarantined")
    ]
    assert "s1" in [e["session_id"] for e in out["learned_by"]]
    assert auditor.explain(store, "o1")["kind"] == "retract"
    assert auditor.explain(store, "o1:shared")["kind"] == "retract"
    assert auditor.list_recent(store)[0]["kind"] == "retract"
    after = auditor.explain(store, "c1")  # the old check keeps the decoys that corroborated it
    assert after["decoys"] == before["decoys"]

    def rewrite(*args):
        raise AssertionError("nothing changed, so nothing is written")

    monkeypatch.setattr(store, "write_trace", rewrite)
    assert auditor.run(store, now=NOW) == {"written": []}


def test_unknown_id():
    with pytest.raises(KeyError):
        auditor.explain(FakeStore(), "nope")


def test_later_knowledge_does_not_change_the_explanation_of_an_old_check():
    store = promoted_store()
    write_check(store)
    before = auditor.explain(store, "c1")
    payload = {"from": "mv_isolate", "to": "mv_payment", "given": "rc_refuse"}
    store.save_conversation(
        Session(
            1, "s3", "fam_digital_arrest", "decoy_03", "rc_refuse", 0.5,
            [Turn("scammer", "x", "en", {})], "timeout", "simulated", "scam_3", None,
        ),
        "decoy_03",
    )  # fmt: skip
    late = Observation(
        1, "o3", "fam_digital_arrest", "transition", payload, "decoy_03", "s3", "private"
    )
    store.add_private(late, "cartographer")
    verifier.run(store, now="2026-12-26T10:00:00+00:00")
    assert auditor.explain(store, "c1") == before


def _session(session_id, decoy, source):
    turns = [Turn("scammer", "x", "en", {})]
    return Session(
        1, session_id, "fam_digital_arrest", decoy, "rc_refuse", 0.5,
        turns, "timeout", source, f"scam_{session_id}", None,
    )  # fmt: skip


def test_each_cited_session_keeps_its_own_source():
    store = FakeStore()
    for n, source in (("1", "real"), ("2", "simulated")):
        store.save_conversation(_session(f"s{n}", f"decoy_0{n}", source), f"decoy_0{n}")
        payload = {"from": "mv_isolate", "to": "mv_payment", "given": "rc_refuse"}
        obs = Observation(
            1, f"o{n}", "fam_digital_arrest", "transition", payload,
            f"decoy_0{n}", f"s{n}", "private",
        )  # fmt: skip
        store.add_private(obs, "cartographer")
    verifier.run(store, now=NOW)
    out = auditor.explain(store, "o1:shared")
    assert [(e["session_id"], e["source"]) for e in out["learned_by"]] == [
        ("s1", "real"),
        ("s2", "simulated"),
    ]


def test_an_entity_decision_names_and_labels_its_session():
    store = FakeStore()
    store.save_conversation(_session("s1", "decoy_01", "simulated"), "decoy_01")
    entity = {"action": "entity", "session_id": "s1", "decoy_ids": ["decoy_01"]}  # as tracer writes
    store.write_trace("tracer:e1:s1", "tracer", entity)
    out = auditor.explain(store, "tracer:e1:s1")
    assert out["learned_by"] == [
        {"decoy_id": "decoy_01", "session_id": "s1", "source": "simulated"}
    ]


def test_the_latest_hold_is_explained_until_a_promotion_or_retraction():
    store = promoted_store(scammers=("scam_1", "scam_1"))
    auditor.run(store, now=NOW)
    first = auditor.explain(store, "o1")

    def add(n, scammer):
        decoy = f"decoy_0{n}"
        session = _session(f"s{n}", decoy, "simulated")
        store.save_conversation(replace(session, scammer_id=scammer), decoy)
        payload = {"from": "mv_isolate", "to": "mv_payment", "given": "rc_refuse"}
        obs = Observation(
            1, f"o{n}", "fam_digital_arrest", "transition", payload, decoy, f"s{n}", "private"
        )
        store.add_private(obs, "cartographer")
        verifier.run(store, now=NOW)

    add(3, "scam_1")
    written = auditor.run(store, now=NOW)["written"]
    out = auditor.explain(store, "o1")
    assert out["trace_id"] != first["trace_id"] and out["trace_id"] in written
    assert [m["obs_id"] for m in out["memories"]] == ["o1", "o2", "o3"]
    assert store.read_trace(f"auditor:explain:{out['trace_id']}").payload == out
    assert auditor.explain(store, "verifier:hold:o1") == out
    assert auditor.run(store, now=NOW) == {"written": []}

    add(4, "scam_2")  # an independent witness
    assert auditor.explain(store, "o1")["kind"] == "promote"
    store.quarantine(["o1:shared"], "verifier")
    verifier.run(store, now=NOW)
    assert auditor.explain(store, "o1")["kind"] == "retract"
