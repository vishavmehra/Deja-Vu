"""Start-up: warm-up failures never stop it; the fake refuses outside pytest."""

import pytest
from fastapi.testclient import TestClient

import api.main
from core import replies
from tests.api.conftest import SilentTagger, _assert_not_degraded, _unreachable


@pytest.mark.parametrize("broken", ["tagger", "store"])
def test_failed_warm_up_does_not_stop_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, broken: str
) -> None:
    monkeypatch.setenv("DV_ENV", "test")
    if broken == "tagger":
        monkeypatch.setattr("agents.checker.get_tagger", _unreachable)
    else:
        monkeypatch.setattr("agents.checker.get_tagger", SilentTagger)
        monkeypatch.setattr("adapters.meko.fake.FakeStore.warm", _unreachable)
    with TestClient(api.main.create_app()) as started:
        response = started.post("/check", json={"text": "hello sir"})
        if broken == "store":  # a broken tagger degrades the check; a failed warm-up does not
            _assert_not_degraded(started, response)
    assert response.json()["reply"] == replies.reply("no_match", None, [], "en")
    assert f"{broken} not loaded: MekoError" in caplog.text
    assert "secret words" not in caplog.text


def test_tagger_and_store_are_warmed_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    warmed: list[str] = []

    class Tagger(SilentTagger):
        def tag_many(self, texts: list[str], max_sentences: int = 0) -> list[dict]:
            warmed.append("tagger")
            return super().tag_many(texts)

    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.setattr("agents.checker.get_tagger", Tagger)
    monkeypatch.setattr("adapters.meko.fake.FakeStore.warm", lambda self: warmed.append("store"))
    with TestClient(api.main.create_app()):
        assert warmed == ["store", "tagger"]


def test_startup_refuses_the_fake_outside_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    with pytest.raises(RuntimeError, match="pytest"):
        with TestClient(api.main.create_app()):
            pass
