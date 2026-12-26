"""The API labels its calls by purpose; console reads refresh the store first."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import api.main
from adapters.meko.client import MekoError
from core import replies

AUTH = {"X-Console-Key": "test-console-key"}
CONSOLE_PATHS = (
    "/check/c1/trace",
    "/families",
    "/families/fam_x/graph",
    "/memory",
    "/bench/latest",
)


class SilentTagger:
    def tag_many(self, texts: list[str], max_sentences: int = 0) -> list[dict]:
        return [{} for _ in texts]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.setenv("DV_CONSOLE_KEY", AUTH["X-Console-Key"])
    monkeypatch.setattr("agents.checker.get_tagger", SilentTagger)
    with TestClient(api.main.create_app()) as test_client:
        yield test_client


def _record(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """(method, purpose it ran under) for the calls made from now on."""
    store = client.app.state.store
    calls: list[tuple[str, str]] = []
    current = [""]

    @contextmanager
    def purpose(name: str) -> Iterator[None]:
        previous, current[0] = current[0], name
        try:
            yield
        finally:
            current[0] = previous

    def spy(method: str) -> None:
        real = getattr(store, method)

        def call(*args: object, **kwargs: object) -> object:
            calls.append((method, current[0]))
            return real(*args, **kwargs)

        monkeypatch.setattr(store, method, call)

    monkeypatch.setattr(store, "purpose", purpose)
    for method in ("refresh", "flush", "list_families", "list_observations", "read_trace"):
        spy(method)
    spy("list_benchmark_rows")
    return calls


def test_check_reads_the_snapshot_and_counts_as_check(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record(client, monkeypatch)
    assert client.post("/check", json={"text": "hello sir"}).status_code == 200
    assert calls[-1] == ("flush", "check")
    assert {purpose for _, purpose in calls} == {"check"}
    assert "refresh" not in [method for method, _ in calls]


@pytest.mark.parametrize("path", CONSOLE_PATHS)
def test_console_read_refreshes_first_and_counts_as_console(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    calls = _record(client, monkeypatch)
    client.get(path, headers=AUTH)
    assert calls[0] == ("refresh", "console")
    assert {purpose for _, purpose in calls} == {"console"}


def _unreachable() -> None:
    raise MekoError("network error: secret words", "network")


def test_failed_refresh_gives_the_fixed_reply(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(client.app.state.store, "refresh", _unreachable)
    monkeypatch.setattr(client.app.state.store, "list_families", _unreachable)
    response = client.post("/check", json={"text": "secret words", "lang": "hi"})
    assert response.status_code == 200
    assert response.json()["reply"] == replies.reply("no_match", None, [], "hi")
    assert "secret words" not in caplog.text
    for path in CONSOLE_PATHS:
        assert client.get(path, headers=AUTH).status_code == 503
