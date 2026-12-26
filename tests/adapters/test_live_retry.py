"""A refresh under a deadline retries one failed listing once, if the failure is transient."""

import time

import httpx
import pytest

from adapters.meko.client import MekoError
from tests.adapters.test_live_store import assignment, make
from tests.adapters.test_live_store import server as server  # noqa: F401  (fixture)


def _loaded(server):  # noqa: F811
    """A warm store, then something new that only a successful refresh can show."""
    store = make(server)
    store.warm()
    with make(server) as writer:
        writer.create_assignment(assignment("a"), "strategist")
    return store


def _failing(server, times, answer):  # noqa: F811
    """`memory_get_all` answers with `answer()` the first `times` times; returns the tries."""
    plain, tries = server.memory_get_all, []

    def memory_get_all(**args):
        tries.append(args["datapack_id"])
        return answer() if len(tries) <= times else plain(**args)

    server.memory_get_all = memory_get_all
    return tries


def _drop():
    raise httpx.ConnectError("dropped")


def _refresh(store):
    with store.purpose("check"):
        store.refresh()


def test_one_transient_failure_is_retried(server):  # noqa: F811
    store = _loaded(server)
    tries = _failing(server, 1, _drop)
    _refresh(store)
    assert tries[0] == tries[1]  # the same listing again
    assert len(tries) == len(set(tries)) + 1
    assert [a.assign_id for a in store.list_assignments()] == ["a"]


def test_two_failures_of_one_listing_fail_the_refresh(server):  # noqa: F811
    store = _loaded(server)
    tries = _failing(server, 2, _drop)
    with pytest.raises(MekoError) as raised:
        _refresh(store)
    assert (raised.value.code, len(tries)) == ("network", 2)
    assert store.list_assignments() == []


def test_a_refusal_is_not_retried(server):  # noqa: F811
    store = _loaded(server)
    tries = _failing(server, 1, lambda: {"error": "datapack_access_denied"})
    with pytest.raises(MekoError) as raised:
        _refresh(store)
    assert (raised.value.code, len(tries)) == ("datapack_access_denied", 1)


def test_no_retry_without_the_time_for_one(server):  # noqa: F811
    store = _loaded(server)

    def slow_drop():
        time.sleep(0.3)
        _drop()

    tries = _failing(server, 1, slow_drop)
    with store.purpose("check"), store.deadline(0.5), pytest.raises(MekoError) as raised:
        store.refresh()  # 0.2 s left, the failed try took 0.3 s
    assert (raised.value.code, len(tries)) == ("network", 1)
