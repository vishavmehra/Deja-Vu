"""LiveStore refresh and deadlines, against the same imitation of Meko. No network."""

import threading
import time

import httpx
import pytest

from adapters.meko.client import MekoClient, MekoError
from adapters.meko.fake import FakeStore
from tests.adapters.test_live_store import assignment, make, session
from tests.adapters.test_live_store import server as server  # noqa: F401  (fixture)


def test_refresh_sees_what_another_process_wrote(server):
    reader, writer = make(server), make(server)
    assert reader.list_assignments() == []
    assert reader.list_conversations() == []
    with writer:
        writer.save_conversation(session(), "decoy_01")
        writer.create_assignment(assignment("a"), "strategist")
    assert reader.list_assignments() == []  # loaded once until asked
    reader.create_assignment(assignment("mine"), "strategist")  # unsaved rows survive
    reader.refresh()
    assert [a.assign_id for a in reader.list_assignments()] == ["mine", "a"]
    assert [s.session_id for s in reader.list_conversations()] == ["s1"]
    reader.flush()


def test_refresh_on_the_check_path_retries_once_and_keeps_the_old_state(server):
    store = make(server)
    with make(server) as writer:
        writer.create_assignment(assignment("a"), "strategist")
    store.warm()
    seen = []

    def down(**args):
        seen.append(args)
        raise httpx.ReadTimeout("slow")

    plain, server.memory_get_all = server.memory_get_all, down
    with store.purpose("check"), pytest.raises(MekoError) as raised:
        store.refresh()
    assert (raised.value.code, len(seen)) == ("timeout", 2)
    assert [a.assign_id for a in store.list_assignments()] == ["a"]  # no reload on read
    assert len(seen) == 2
    with pytest.raises(MekoError):
        store.refresh()  # any other purpose keeps the transport's retries
    assert len(seen) == 5
    server.memory_get_all = plain
    store.refresh()


def test_the_check_deadline_covers_the_whole_refresh(server, monkeypatch):
    monkeypatch.setattr("core.config.CHECK_STORE_BUDGET_S", 0.2)
    store = make(server)
    plain, seen = server.memory_get_all, []

    def slow(**args):
        seen.append(args)
        time.sleep(0.3)  # one reply uses up the budget of all datapacks
        return plain(**args)

    server.memory_get_all = slow
    with store.purpose("check"), pytest.raises(MekoError, match="out of time"):
        store.refresh()
    assert len(seen) == 1
    server.memory_get_all = plain


def test_a_check_refresh_does_not_wait_for_a_busy_store(server, monkeypatch):
    monkeypatch.setattr("core.config.CHECK_STORE_BUDGET_S", 0.05)
    store = make(server)
    held, release = threading.Event(), threading.Event()

    def hold():
        with store._lock:
            held.set()
            release.wait(timeout=5)

    other = threading.Thread(target=hold)
    other.start()
    held.wait(timeout=5)
    try:
        with store.purpose("check"), pytest.raises(MekoError, match="out of time"):
            store.refresh()
    finally:
        release.set()
        other.join()


def test_one_deadline_covers_refresh_and_search(server):
    store = make(server)
    store.warm()
    plain = server.memory_get_all

    def slow(**args):
        time.sleep(0.5)  # the first reply alone is past the 0.3 s deadline
        return plain(**args)

    server.memory_get_all = slow
    with store.purpose("check"), pytest.raises(MekoError, match="out of time"):
        with store.deadline(0.3):
            store.refresh()
            store.search("mv_payment")
    assert "context_search" not in store.call_counts()
    assert store.client.remaining() is None  # nothing leaks out of the block
    server.memory_get_all = plain
    # time spent after a refresh that fitted also counts against the search. `call_counts`
    # includes refused calls, so look at what reached the server.
    searched = []
    server.context_search = lambda **args: searched.append(args)
    with store.purpose("check"), store.deadline(1.0):
        store.refresh()
        time.sleep(1.1)
        with pytest.raises(MekoError, match="out of time"):
            store.search("mv_payment")
    assert searched == []
    with FakeStore().deadline(1):  # the fake takes the same call
        pass


def test_an_inner_limit_never_extends_the_deadline(server):
    client = make(server).client
    with client.bounded(1.0), client.bounded(60.0):
        assert client.remaining() <= 1.0


def test_concurrent_refreshes_do_not_queue_on_the_store(server):
    store = make(server)
    with make(server) as writer:
        writer.create_assignment(assignment("a"), "strategist")
    store.warm()
    plain, both = server.memory_get_all, threading.Barrier(2)

    def together(**args):
        if args["datapack_id"] == "pack-ops":
            both.wait(timeout=5)  # breaks if the second refresh waits for the first
        assert not store._lock._is_owned()  # read outside the lock
        return plain(**args)

    server.memory_get_all = together
    errors = []

    def check_refresh():
        try:
            with store.purpose("check"):
                store.refresh()
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=check_refresh) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == []
    assert [a.assign_id for a in store.list_assignments()] == ["a"]  # folded once


@pytest.mark.parametrize("reply", [{"detail": "search broke"}, {"count": 0}])
def test_a_reply_without_its_list_is_a_failure_not_an_empty_result(server, reply):
    store = make(server)
    server.memory_get_all = lambda **args: reply
    with pytest.raises(MekoError):
        store.warm()
    server.knowledgebase_search = lambda **args: reply
    with pytest.raises(MekoError):
        store.search_knowledge("police")


def test_check_traces_cost_no_turn_and_a_check_refresh_skips_them(server):
    store = make(server)
    store.warm()
    listed = []
    plain = server.memory_get_all

    def memory_get_all(**args):
        listed.append(args["datapack_id"])
        return plain(**args)

    server.memory_get_all = memory_get_all
    with store.purpose("check"):
        store.write_trace("chk1", "checker", {"state": "no_match"})
        store.flush()
    assert "conversation_add_message" not in store.call_counts()
    assert [pack for pack, _, _ in server.memories] == ["pack-intel"]
    with store.purpose("check"):
        store.refresh()
    assert sorted(listed) == ["pack-fam_x", "pack-ops"]
    assert store.read_trace("chk1").payload == {"state": "no_match"}
    # another process (console, auditor) still reads it
    other = make(server)
    with other.purpose("console"):
        assert other.read_trace("chk1").agent_id == "checker"
    # a learning-plane trace keeps its visible decision turn
    store.write_trace("verifier:promote:o1", "verifier", {"action": "promote"})
    store.flush()
    assert store.call_counts()["conversation_add_message"] == 1


def test_a_first_load_on_the_check_path_reads_every_pack(server):
    with make(server) as writer, writer.purpose("check"):
        writer.write_trace("chk1", "checker", {"state": "no_match"})
    store = make(server)
    with store.purpose("check"):
        store.refresh()
    assert store.read_trace("chk1") is not None


def test_an_oversized_reply_is_refused(server, monkeypatch):
    monkeypatch.setattr("core.config.MEKO_MAX_RESPONSE_BYTES", 1000)
    client = MekoClient(httpx.MockTransport(server), sleep=lambda _: None)
    assert client.call("selflearning_status", {"datapack_id": "p"})["quality"] == "low"
    server.selflearning_status = lambda **args: {"quality": "x" * 2000}
    with pytest.raises(MekoError) as raised:
        client.call("selflearning_status", {"datapack_id": "p"})
    assert raised.value.code == "too_large"
