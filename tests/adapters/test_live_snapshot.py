"""LiveStore snapshot age and concurrent candidate search. No network."""

import threading
import time

import httpx
import pytest

from adapters.meko.client import MekoError
from adapters.meko.fake import FakeStore
from tests.adapters.test_live_store import make
from tests.adapters.test_live_store import server as server  # noqa: F401  (fixture)


@pytest.fixture
def two_families(server, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MEKO_DATAPACK_FAM_Y", "pack-fam_y")
    return server


def test_snapshot_age_counts_from_the_last_read(server, monkeypatch):  # noqa: F811
    now = [100.0]
    monkeypatch.setattr("adapters.meko._live_tables.time.monotonic", lambda: now[0])
    store = make(server)
    assert store.snapshot_age() == float("inf")  # never loaded
    store.warm()
    now[0] = 130.0
    assert store.snapshot_age() == 30.0
    store.refresh()
    assert store.snapshot_age() == 0.0
    assert FakeStore().snapshot_age() == 0.0  # in memory: always current


def test_a_failed_refresh_does_not_make_the_snapshot_younger(server):  # noqa: F811
    store = make(server)
    store.warm()
    before = store.snapshot_age()

    def down(**args):
        raise httpx.ReadTimeout("slow")

    server.memory_get_all = down
    with store.purpose("check"), pytest.raises(MekoError):
        store.refresh()
    assert store.snapshot_age() >= before


def test_family_searches_overlap_and_keep_deadline_and_purpose(two_families):
    store = make(two_families)
    store.warm()
    plain, both = two_families.context_search, threading.Barrier(2)

    def together(**args):
        both.wait(timeout=5)  # breaks unless the two packs are searched at the same time
        return plain(**args)

    two_families.context_search = together
    with store.purpose("console"):
        store.search("mv_payment")
    assert store.purpose_counts()["console"] == {"context_search": 2, "knowledgebase_search": 2}
    assert [meta.datapack for meta in store.last_search] == ["pack-fam_x", "pack-fam_y"]


def test_one_slow_family_does_not_sink_the_others(two_families, monkeypatch):
    monkeypatch.setattr("core.config.CHECK_STORE_BUDGET_S", 0.5)
    store = make(two_families)
    store.warm()
    plain, release = two_families.context_search, threading.Event()

    def slow_y(**args):
        if args["datapack_id"] == "pack-fam_y":
            release.wait(timeout=5)
        return plain(**args)

    two_families.context_search = slow_y
    started = time.monotonic()
    try:
        store.search("mv_payment")
        assert time.monotonic() - started < 2.0
        assert [meta.datapack for meta in store.last_search] == ["pack-fam_x"]
    finally:
        release.set()


def test_search_fails_when_every_family_fails(two_families):
    store = make(two_families)
    store.warm()

    def down(**args):
        raise httpx.ReadTimeout("slow")

    two_families.context_search = down
    with pytest.raises(MekoError) as raised:
        store.search("mv_payment")
    assert raised.value.code == "timeout"


@pytest.mark.parametrize(
    ("fields", "score"),
    [({"distance": 0.999, "rerank_score": 0.5}, 0.5), ({"distance": 0.25}, 0.75)],
)
def test_knowledge_rows_are_ranked_by_rerank_score_when_meko_sends_one(server, fields, score):  # noqa: F811
    row = {"id": "k1", "document_id": "d1", "chunk_text": "an advisory", **fields}
    server.knowledgebase_search = lambda **args: {"results": [row]}
    store = make(server)
    assert [h.score for h in store.search("police") if h.ref_id == "d1"] == [score]
    assert [h.score for h in store.search_knowledge("police")] == [score]
