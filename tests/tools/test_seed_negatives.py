"""Seeding the genuine-contact models, and what the checker then does with them.

The tagger is a fake with hand-set probabilities and the scam family is a small one built
here from design-doc Appendix A moves, so this shows the wiring, not tagger accuracy.
"""

import json
import random
import re
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from adapters.meko.records import EdgeRow, Family, StartRow
from agents.checker import GENUINE_CLASS, check
from core.script_model import Counts, to_rows, update_counts
from core.types import Session, Turn
from tagger.normalise import normalise
from tools.make_negative_set import PER_TYPE, SEED, records
from tools.seed_negatives import seed

NOW = "2026-12-24T00:00:00Z"
NEGATIVES = ["neg_bank_fraud_desk", "neg_courier_delivery", "neg_kyc_reminder"]
SCAM = "fam_digital_arrest"

ARREST = (
    "Madam this is Inspector Sharma, Mumbai Cyber Cell. Your Aadhaar is used in money "
    "laundering case. Do not disconnect and do not tell anyone, you are under digital arrest."
)
BANK = (
    "Dear customer, we noticed an unusual transaction on your card ending 4417. If this was "
    "not you, call the number on the back of your card."
)
ARREST_CHAIN = [
    "mv_authority",
    "mv_accusation",
    "mv_block_verify",
    "mv_isolate",
    "mv_threat",
    "mv_handoff",
    "mv_proof_prop",
    "mv_payment",
]


def _records() -> list[dict]:
    return records(random.Random(SEED))


class FakeTagger:
    def __init__(self) -> None:
        self.table = {
            normalise(t["text"]): dict.fromkeys(t["moves"], 0.9)
            for r in _records()
            for t in r["turns"]
        }
        self.table[normalise(ARREST)] = {
            "mv_authority": 0.97,
            "mv_accusation": 0.94,
            "mv_block_verify": 0.88,
            "mv_isolate": 0.91,
            "mv_threat": 0.83,
        }
        self.table[normalise(BANK)] = {"mv_authority": 0.95, "mv_urgency": 0.9}

    def tag_many(self, texts, max_sentences=0):
        return [dict(self.table.get(normalise(t), {"mv_authority": 0.1})) for t in texts]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    file = tmp_path / "seed.jsonl"
    file.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _records()), encoding="utf-8"
    )
    return file


def _add_scam_family(store: FakeStore, sessions: int = 20) -> None:
    store.upsert_family(Family(SCAM, SCAM, "impersonation", NOW), "test")
    turns = [Turn("scammer", "", "en", {m: 0.9}) for m in ARREST_CHAIN]
    session = Session(
        1, "s", SCAM, "decoy_01", "rc_comply", 0.5, turns, "timeout", "simulated", "sim_1", None
    )
    counts = Counts()
    for _ in range(sessions):
        counts = update_counts(counts, session, shared=True)
    rows = to_rows(counts)
    for row in rows["edge"]:
        store.upsert_edge(EdgeRow(**row), "scam", "test")
    for row in rows["start"]:
        store.upsert_start(StartRow(**row), "scam", "test")


def test_set_is_deterministic_labelled_and_keeps_the_lacks_of_content_4_3():
    rows = _records()
    assert rows == _records()
    never = {
        "neg_bank_fraud_desk": {"mv_isolate", "mv_block_verify", "mv_payment"},
        "neg_courier_delivery": {"mv_accusation", "mv_threat", "mv_isolate", "mv_block_verify"},
        "neg_kyc_reminder": {"mv_isolate", "mv_block_verify"},
    }
    for negative_id in NEGATIVES:
        mine = [r for r in rows if r["negative_id"] == negative_id]
        assert len(mine) >= PER_TYPE >= 12
        assert {r["lang"] for r in mine} == {"en", "hi", "hi-Latn"}
        for record in mine:
            moves = [t["moves"] for t in record["turns"]]
            assert record["source"] == "synthetic_seed"
            assert 4 <= len(moves) <= 8 and sum(map(bool, moves)) >= 2
            assert not never[negative_id] & {m for turn in moves for m in turn}
    text = " ".join(t["text"] for r in rows for t in r["turns"])
    assert set(re.findall(r"\S*@\S+", text)) == set(re.findall(r"courier\d\d@dvtest", text))
    assert all(n.startswith("90000 0") for n in re.findall(r"\d{5} \d{5}", text))


def test_seed_writes_genuine_models_with_shared_counts_and_is_idempotent(path):
    store = FakeStore()
    summary = seed(store, now=NOW, path=path)  # hand labels need no tagger

    assert summary["labels"] == "hand"
    assert sorted(summary["models"]) == NEGATIVES
    for row in summary["models"].values():
        assert row["conversations"] == PER_TYPE
        assert row["turns"] >= row["labelled_turns"] >= 2 * PER_TYPE
        assert row["edges"] > 0 and row["starts"] > 0
    families = store.list_families()
    assert {f.scam_class for f in families} == {GENUINE_CLASS}
    assert all("synthetic, self-authored; hand labels" in f.label for f in families)
    edges, starts = store.list_edges(), store.list_starts()
    assert edges and all(e.shared_count == e.count > 0 for e in edges)
    assert starts

    seed(store, now=NOW, path=path)
    assert (store.list_edges(), store.list_starts()) == (edges, starts)

    trace = store.read_trace(summary["trace_id"])
    assert trace.agent_id == "seeder"
    dumped = json.dumps(trace.payload, ensure_ascii=False)
    assert all(t["text"] not in dumped for r in _records() for t in r["turns"])


def test_tagger_labels_are_optional_and_never_mixed_with_hand_labels(path):
    store = FakeStore()
    summary = seed(store, now=NOW, path=path, labels="tagger", tagger=FakeTagger())
    assert all("tagger labels" in f.label for f in store.list_families())
    assert summary["labels"] == "tagger"
    with pytest.raises(ValueError, match="different labelling"):
        seed(store, now=NOW, path=path)


def test_seed_fails_loudly_and_writes_nothing_if_a_model_has_no_edges(path):
    class Blind:
        def tag_many(self, texts, max_sentences=0):
            return [{} for _ in texts]

    store = FakeStore()
    with pytest.raises(ValueError, match="no edges"):
        seed(store, now=NOW, path=path, labels="tagger", tagger=Blind())
    assert store.list_families() == [] and store.list_edges() == []


def test_seed_leaves_scam_rows_alone_and_refuses_a_non_negative_id(path, tmp_path):
    store = FakeStore()
    _add_scam_family(store)
    before = (store.list_edges(SCAM), store.list_starts(SCAM))
    seed(store, now=NOW, path=path)
    assert (store.list_edges(SCAM), store.list_starts(SCAM)) == before

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**_records()[0], "negative_id": SCAM}), encoding="utf-8")
    with pytest.raises(ValueError, match="neg_"):
        seed(store, now=NOW, path=bad)


@pytest.mark.parametrize(
    ("text", "state"),
    [
        pytest.param(ARREST, "match", id="scam"),
        pytest.param(BANK, "no_match", id="bank"),
        pytest.param("Hello sir", "no_match", id="hello"),
    ],
)
def test_checker_states_with_the_seeded_negatives(path, text, state):
    store = FakeStore()
    _add_scam_family(store)
    seed(store, now=NOW, path=path)

    check(text, "en", store, check_id="c1", tagger=FakeTagger())

    payload = store.read_trace("c1").payload
    assert "degraded" not in payload
    verdict = payload["verdict"]
    assert verdict["state"] == state, verdict["score"]
