"""Shared fixtures of the API tests: one app on the fake store with a silent tagger."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

import api.main
from adapters.meko.client import MekoError
from adapters.meko.records import EdgeRow, Family

KEY = "test-console-key"
AUTH = {"X-Console-Key": KEY}
ORIGIN = "http://console.test"


class SilentTagger:
    def tag_many(self, texts: list[str], max_sentences: int = 0) -> list[dict]:
        return [{} for _ in texts]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.setenv("DV_CONSOLE_KEY", KEY)
    monkeypatch.setenv("DV_ALLOWED_ORIGINS", ORIGIN)
    monkeypatch.setattr("agents.checker.get_tagger", SilentTagger)
    with TestClient(api.main.create_app()) as test_client:
        store = test_client.app.state.store
        store.upsert_family(Family("fam_x", "X", "impersonation", "2026-12-24T00:00:00Z"), "t")
        store.upsert_edge(
            EdgeRow("fam_x", "mv_authority", "mv_threat", "rc_comply", 2, 1), "s", "t"
        )
        yield test_client


def _assert_not_degraded(client: TestClient, response: object) -> None:
    trace = client.app.state.store.read_trace(response.json()["check_id"])
    assert "degraded" not in trace.payload


def _unreachable(*args: object, **kwargs: object) -> None:
    raise MekoError("network error: secret words", "network")
