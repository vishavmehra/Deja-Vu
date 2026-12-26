"""`POST /check` reads the warm snapshot. An old one is refreshed in the background, on demand;
a too-old one is refreshed before the check answers, inside the check's store budget."""

import threading
import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

import api.main
from core import config, replies
from tests.agents.test_checker import ARREST, GENUINE, SCAM, FakeTagger, _seed
from tests.api.conftest import _assert_not_degraded, _unreachable


class Snapshot:
    """A fake clock on the fake store: its age, and a refresh that can be slow or fail."""

    def __init__(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        self.store = client.app.state.store
        self.age = 0.0
        self.calls = 0
        self.release = threading.Event()
        self.release.set()
        self.on_refresh = lambda: None
        monkeypatch.setattr(self.store, "snapshot_age", lambda: self.age)
        monkeypatch.setattr(self.store, "refresh", self.refresh)

    def refresh(self) -> None:
        self.calls += 1
        self.release.wait(timeout=5)
        self.on_refresh()
        self.age = 0.0


@pytest.fixture
def snapshot(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Iterator[Snapshot]:
    state = Snapshot(client, monkeypatch)
    yield state
    state.release.set()
    _finish(client)


def _finish(client: TestClient) -> None:
    if client.app.state.refresh:
        client.app.state.refresh.join(timeout=5)


def _payload(client: TestClient, response: object) -> dict:
    return client.app.state.store.read_trace(response.json()["check_id"]).payload


def test_a_fresh_snapshot_triggers_no_refresh(client: TestClient, snapshot: Snapshot) -> None:
    snapshot.age = config.STORE_REFRESH_S - 1
    _assert_not_degraded(client, client.post("/check", json={"text": "hello sir"}))
    assert snapshot.calls == 0


def test_an_old_snapshot_answers_at_once_and_starts_one_refresh(
    client: TestClient, snapshot: Snapshot
) -> None:
    snapshot.age = config.STORE_REFRESH_S + 1
    snapshot.release.clear()  # the refresh stays in flight
    started = time.monotonic()
    for _ in range(3):
        _assert_not_degraded(client, client.post("/check", json={"text": "hello sir"}))
    assert time.monotonic() - started < 2.0  # none of them waited for it
    assert snapshot.calls == 1


def test_a_too_old_snapshot_is_refreshed_and_judged_on_the_fresh_data(
    client: TestClient, snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agents.checker.get_tagger", FakeTagger)

    def learn() -> None:  # what another process wrote since the last read
        scam = ["mv_authority", "mv_accusation", "mv_block_verify", "mv_isolate", "mv_threat",
                "mv_handoff", "mv_payment", "mv_authority"]  # fmt: skip
        _seed(snapshot.store, SCAM, "impersonation", scam, True)
        _seed(snapshot.store, GENUINE, "genuine", ["mv_authority", "mv_urgency"] * 2, True)

    snapshot.on_refresh = learn
    snapshot.age = config.STORE_MAX_AGE_S + 1
    response = client.post("/check", json={"text": ARREST})
    _assert_not_degraded(client, response)
    assert _payload(client, response)["verdict"]["state"] == "match"
    assert snapshot.calls == 1


@pytest.mark.parametrize("problem", ["fails", "too slow"])
def test_a_too_old_snapshot_that_cannot_be_refreshed_degrades(
    client: TestClient, snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    monkeypatch.setattr(config, "CHECK_STORE_BUDGET_S", 0.2)
    if problem == "fails":
        snapshot.on_refresh = _unreachable
    else:
        snapshot.release.clear()
    snapshot.age = config.STORE_MAX_AGE_S + 1
    monkeypatch.setattr(api.main, "check", lambda *a, **k: pytest.fail("judged on stale memory"))
    started = time.monotonic()
    response = client.post("/check", json={"text": "hello sir"})
    assert time.monotonic() - started < 2.0
    assert response.json()["reply"] == replies.reply("no_match", None, [], "en")
    payload = _payload(client, response)
    assert (payload["degraded"], payload["verdict"]["state"]) == (True, "no_match")
    assert snapshot.calls == 1

    if problem == "too slow":  # the late result is kept for the next check
        snapshot.release.set()
        _finish(client)
        monkeypatch.undo()
        assert snapshot.age == 0.0
    else:  # and a failure leaves the next check free to try again
        client.post("/check", json={"text": "hello sir"})
        assert snapshot.calls == 2


def test_a_too_old_check_waits_for_the_refresh_already_running(
    client: TestClient, snapshot: Snapshot
) -> None:
    snapshot.release.clear()
    snapshot.age = config.STORE_REFRESH_S + 1
    client.post("/check", json={"text": "hello sir"})  # starts the background refresh
    snapshot.age = config.STORE_MAX_AGE_S + 1
    threading.Timer(0.2, snapshot.release.set).start()
    _assert_not_degraded(client, client.post("/check", json={"text": "hello sir"}))
    assert snapshot.calls == 1


def test_the_age_that_starts_a_refresh_is_not_its_time_limit(
    client: TestClient, snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits: list[float] = []
    real = snapshot.store.deadline
    monkeypatch.setattr(snapshot.store, "deadline", lambda s: limits.append(s) or real(s))
    monkeypatch.setattr(config, "STORE_REFRESH_S", 1.0)
    snapshot.age = 2.0
    client.post("/check", json={"text": "hello sir"})
    _finish(client)
    assert config.STORE_REFRESH_DEADLINE_S in limits and 1.0 not in limits
