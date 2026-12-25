"""Acceptance fixtures (docs/roadmap.md section 8, docs/testing.md)."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main
from adapters.meko.fake import FakeStore
from tests.acceptance._support import CONSOLE_KEY, KeywordTagger, build_memory, write_scripts


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def scripts(tmp_path: Path) -> Path:
    return write_scripts(tmp_path / "scripts")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The real API app on the fake store, with the keyword tagger."""
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.setenv("DV_CONSOLE_KEY", CONSOLE_KEY)
    monkeypatch.setattr("agents.checker.get_tagger", KeywordTagger)
    with TestClient(api.main.create_app()) as test_client:
        yield test_client


@pytest.fixture
def mapped(client: TestClient, tmp_path: Path) -> TestClient:
    """`client` over a shared memory that already holds one mapped family."""
    build_memory(client.app.state.store, tmp_path)
    return client
