import asyncio
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

import api.deps
import api.main
from core import config, replies

ORIGIN = "http://console.test"
NO_MATCH = replies.reply("no_match", None, [], "en")


class SilentTagger:
    def tag_many(self, texts: list[str], max_sentences: int = 0) -> list[dict]:
        return [{} for _ in texts]


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.setenv("DV_ALLOWED_ORIGINS", ORIGIN)
    monkeypatch.delenv("DV_CHECK_PER_MINUTE", raising=False)
    monkeypatch.delenv("DV_CHECK_PER_DAY", raising=False)
    monkeypatch.setattr("agents.checker.get_tagger", SilentTagger)
    return monkeypatch


@pytest.fixture
def client(env: pytest.MonkeyPatch) -> Iterator[TestClient]:
    with TestClient(api.main.create_app()) as test_client:
        yield test_client


def _assert_not_degraded(client: TestClient, response: object) -> None:
    trace = client.app.state.store.read_trace(response.json()["check_id"])
    assert "degraded" not in trace.payload


@pytest.mark.parametrize("name", ["DV_CHECK_PER_MINUTE", "DV_CHECK_PER_DAY"])
def test_global_cap_answers_without_touching_the_store(env: pytest.MonkeyPatch, name: str) -> None:
    env.setenv(name, "2")
    with TestClient(api.main.create_app()) as client:
        for _ in range(3):  # invalid requests cost nothing and use none of the cap
            assert client.post("/check", json={"text": ""}).status_code == 422
        for _ in range(2):
            response = client.post("/check", json={"text": "hi"})
            assert response.status_code == 200
            _assert_not_degraded(client, response)

        calls: list[str] = []
        for method in ("refresh", "list_families", "search", "write_trace", "flush"):
            env.setattr(client.app.state.store, method, lambda *a, _m=method: calls.append(_m))
        response = client.post("/check", json={"text": "hi", "lang": "hi"})
    assert response.status_code == 429
    assert response.json() == {
        "reply": replies.reply("no_match", None, [], "hi"),
        "code": "rate_limited",
    }
    assert calls == []


def test_minute_cap_frees_up_but_day_cap_does_not(env: pytest.MonkeyPatch) -> None:
    env.setenv("DV_CHECK_PER_MINUTE", "1")
    env.setenv("DV_CHECK_PER_DAY", "2")
    now = [0.0]
    env.setattr(api.deps.time, "monotonic", lambda: now[0])
    cap = api.deps.GlobalCap()
    taken = []
    for now[0] in (0.0, 1.0, 61.0, 200.0, api.deps.DAY_S + 1):
        taken.append(cap.take())
    assert taken == [True, False, True, False, True]


def test_save_is_skipped_while_another_is_running(
    client: TestClient, env: pytest.MonkeyPatch
) -> None:
    flushed: list[bool] = []
    env.setattr(client.app.state.store, "flush", lambda: flushed.append(True))
    with api.main._flush_lock:
        response = client.post("/check", json={"text": "hi"})
    assert response.status_code == 200
    _assert_not_degraded(client, response)
    assert flushed == []
    _assert_not_degraded(client, client.post("/check", json={"text": "hi"}))
    assert flushed == [True]


@pytest.mark.parametrize("streamed", [False, True])
def test_large_body_is_refused_with_the_fixed_reply(client: TestClient, streamed: bool) -> None:
    body = b'{"text": "' + b"x" * config.API_MAX_BODY_BYTES + b'"}'
    response = client.post(
        "/check",
        content=iter([body[:1000], body[1000:]]) if streamed else body,
        headers={"Content-Type": "application/json", "Origin": ORIGIN},
    )
    assert response.status_code == 413
    assert response.json() == {"reply": NO_MATCH, "code": "too_large"}
    assert response.headers["access-control-allow-origin"] == ORIGIN


def test_body_limit_counts_streamed_chunks() -> None:
    chunk = {"type": "http.request", "body": b"x" * 40_000, "more_body": True}
    received, sent = [], []

    async def receive() -> dict:
        received.append(1)
        return chunk

    async def send(message: dict) -> None:
        sent.append(message)

    async def inner(*args: object) -> None:
        raise AssertionError

    limit = api.deps.BodyLimit(inner, api.main._too_large)
    asyncio.run(limit({"type": "http", "path": "/x", "headers": []}, receive, send))
    assert (len(received), sent[0]["status"]) == (2, 413)


def test_longest_text_fits_under_the_body_limit(client: TestClient) -> None:
    response = client.post("/check", json={"text": "क" * 10_000})
    assert response.status_code == 200
    _assert_not_degraded(client, response)


def test_oldest_client_is_evicted_not_everyone(env: pytest.MonkeyPatch) -> None:
    env.setattr(config, "API_MAX_CLIENTS", 2)
    app = api.main.create_app()
    with TestClient(app) as client:
        clients = app.state.clients
        clients.update({"old": api.deps.Cap(1, 1), "busy": api.deps.Cap(1, 1)})
        _assert_not_degraded(client, client.post("/check", json={"text": "hi"}))
    assert list(clients) == ["busy", "testclient"]


def test_default_caps_come_from_config(env: pytest.MonkeyPatch) -> None:
    env.setattr(api.deps.config, "DV_CHECK_PER_MINUTE", 3)
    env.setattr(api.deps.config, "DV_CHECK_PER_DAY", 5)
    cap = api.deps.GlobalCap()
    assert (cap.per_minute, cap.per_day) == (3, 5)
