import json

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
    assert sorted(written) == ["verifier:hold:o1", "verifier:hold:o2"]
    out = auditor.explain(store, "o1")
    assert (out["kind"], out["rule"]) == ("hold", verifier.RULE_HOLD)
    assert out["trace"]["reason"]
    assert [e["session_id"] for e in out["learned_by"]] == ["s1", "s2"]
    assert auditor.list_recent(store)[0]["kind"] == "hold"

    def rewrite(*args):
        raise AssertionError("an explained decision must not be written again")

    monkeypatch.setattr(store, "write_trace", rewrite)
    assert auditor.run(store, now=NOW) == {"written": []}


def test_unknown_id():
    with pytest.raises(KeyError):
        auditor.explain(FakeStore(), "nope")
