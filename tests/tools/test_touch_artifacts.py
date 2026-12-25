"""U-06 artifact touch, on the fake store."""

import pytest

from adapters.meko.fake import FakeStore
from adapters.meko.records import GraphVersionRow
from tools import touch_artifacts

SECRET = "synthetic evidence words"


def _store() -> FakeStore:
    store = FakeStore()
    playbook = store.put_artifact(b"playbook", "p.json", "librarian")
    row = GraphVersionRow("fam_investment", 1, "2026-12-01T00:00:00Z", playbook)
    store.add_graph_version(row, "librarian")
    evidence = store.put_artifact(SECRET.encode(), "e.json", "tracer")
    store.write_trace("tracer:e1:s1", "tracer", {"artifact_hash": evidence})
    store.write_trace("tracer:e1:s2", "tracer", {"artifact_hash": evidence})
    store.write_trace("librarian:fam_investment:v1", "librarian", {"artifact_hash": "other"})
    return store


def test_every_artifact_is_read_once_and_nothing_is_shown(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    store, read = _store(), []
    original = store.get_artifact
    monkeypatch.setattr(store, "get_artifact", lambda h: read.append(h) or original(h))
    monkeypatch.setattr(touch_artifacts, "get_store", lambda: store)
    assert touch_artifacts.main() == 0
    assert len(read) == len(set(read)) == 2
    assert capsys.readouterr().out.splitlines() == [
        "playbook: read 1, missing 0, failed 0",
        "evidence: read 1, missing 0, failed 0",
    ]


def test_a_missing_artifact_is_counted_and_the_rest_are_read() -> None:
    store = _store()
    store.write_trace("tracer:e2:s1", "tracer", {"artifact_hash": "gone"})
    assert touch_artifacts.touch(store)["evidence"] == {"read": 1, "missing": 1, "failed": 0}


def test_fake_store_is_refused_outside_tests(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    assert touch_artifacts.main() == 1
    assert "only under pytest" in capsys.readouterr().err
