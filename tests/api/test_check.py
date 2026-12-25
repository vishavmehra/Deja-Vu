"""`POST /check`: reply shape, budget, and the fixed reply on every failure."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import api.main
from adapters.meko.client import MekoError
from adapters.meko.records import EdgeRow, Family
from core import config, replies
from tests.agents.test_checker import ARREST, GENUINE, SCAM, FakeTagger, _seed
from tests.api.conftest import AUTH, ORIGIN, SilentTagger, _assert_not_degraded, _unreachable


def test_check_returns_only_reply_and_check_id(client: TestClient) -> None:
    response = client.post("/check", json={"text": "hello sir"})
    _assert_not_degraded(client, response)
    body = response.json()
    assert set(body) == {"reply", "check_id"}
    assert body["reply"] == replies.reply("no_match", None, [], "en")


def test_matched_check_returns_only_reply_and_check_id(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I-5 on the match path: the family and the moves never reach the sender."""
    monkeypatch.setattr("agents.checker.get_tagger", FakeTagger)
    store = client.app.state.store
    _seed(
        store,
        SCAM,
        "impersonation",
        ["mv_authority", "mv_accusation", "mv_block_verify", "mv_isolate", "mv_threat",
         "mv_handoff", "mv_payment", "mv_authority"],
        True,
    )  # fmt: skip
    _seed(store, GENUINE, "genuine", ["mv_authority", "mv_urgency"] * 2, True)
    response = client.post("/check", json={"text": ARREST})
    _assert_not_degraded(client, response)
    body = response.json()
    assert store.read_trace(body["check_id"]).payload["verdict"]["state"] == "match"
    assert set(body) == {"reply", "check_id"}
    assert body["reply"].startswith(replies.text("reply_match", "en"))
    assert "fam_" not in response.text and "mv_" not in response.text


def test_check_trace_is_readable_with_the_key(client: TestClient) -> None:
    store = client.app.state.store  # alignment needs a genuine-contact model to reach a verdict
    store.upsert_family(Family("fam_g", "G", "genuine", "2026-12-24T00:00:00Z"), "t")
    store.upsert_edge(EdgeRow("fam_g", "mv_authority", "mv_urgency", "rc_comply", 1, 1), "s", "t")
    response = client.post("/check", json={"text": "hello sir"})
    _assert_not_degraded(client, response)
    check_id = response.json()["check_id"]
    trace = client.get(f"/check/{check_id}/trace", headers=AUTH).json()
    assert trace["check_id"] == check_id
    assert trace["state"] == "no_match"
    assert trace["memories"] == []
    assert "hello" not in str(trace)


def test_degraded_check_is_still_traceable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client.app.state.store, "list_families", _unreachable)
    check_id = client.post("/check", json={"text": "hello sir"}).json()["check_id"]
    trace = client.get(f"/check/{check_id}/trace", headers=AUTH).json()
    assert (trace["degraded"], trace["state"], trace["memories"]) == (True, "no_match", [])
    assert trace["checked_at"].endswith("+00:00")


class ThreatTagger:
    def tag_many(self, texts: list[str], max_sentences: int = 0) -> list[dict]:
        return [{"mv_threat": 0.9} for _ in texts]


@pytest.mark.parametrize("broken", [("flush",), ("search",), ("search", "write_trace", "flush")])
def test_store_failure_still_gives_the_fixed_reply(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    broken: tuple[str, ...],
) -> None:
    monkeypatch.setattr("agents.checker.get_tagger", ThreatTagger)  # so that search is reached
    for name in broken:
        monkeypatch.setattr(client.app.state.store, name, _unreachable)
    response = client.post("/check", json={"text": "secret words"})
    assert response.status_code == 200
    assert response.json()["reply"] == replies.reply("no_match", None, [], "en")
    assert "secret words" not in caplog.text
    assert ("not saved: MekoError" in caplog.text) == ("flush" in broken)
    if "search" not in broken:  # only the save failed, so the check itself is a normal one
        _assert_not_degraded(client, response)


def test_each_check_is_flushed(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    flushed: list[bool] = []
    monkeypatch.setattr(client.app.state.store, "flush", lambda: flushed.append(True))
    response = client.post("/check", json={"text": "hello sir"})
    _assert_not_degraded(client, response)
    assert flushed == [True]


@pytest.mark.parametrize("content", [b"\xffsecret words", b"[" * 30_000])
def test_undecodable_body_still_gets_the_fixed_reply(client: TestClient, content: bytes) -> None:
    headers = {"Content-Type": "application/json", "Origin": ORIGIN}
    response = client.post("/check", content=content, headers=headers)
    assert response.status_code == 422
    assert response.json() == {
        "reply": replies.reply("no_match", None, [], "en"),
        "code": "invalid_request",
    }
    assert response.headers["access-control-allow-origin"] == ORIGIN


@pytest.mark.parametrize("lang", ["en", "hi"])
@pytest.mark.parametrize("text", ["x" * (config.API_MAX_TEXT_CHARS + 1), "", None])
def test_invalid_check_still_gets_the_fixed_reply(
    client: TestClient, lang: str, text: str | None
) -> None:
    response = client.post("/check", json={"text": text, "lang": lang}, headers={"Origin": ORIGIN})
    assert response.status_code == 422
    assert response.json() == {
        "reply": replies.reply("no_match", None, [], lang),
        "code": "invalid_request",
    }
    assert response.headers["access-control-allow-origin"] == ORIGIN


@pytest.mark.parametrize(
    "content", [b'{"text": "secret words", "lang": "fr"}', b"secret words", b'["secret words"]']
)
def test_unreadable_language_falls_back_without_echo(client: TestClient, content: bytes) -> None:
    response = client.post("/check", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["reply"] == replies.reply("no_match", None, [], "en")
    assert "secret words" not in response.text


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_rate_limited_check_still_gets_the_fixed_reply(client: TestClient, lang: str) -> None:
    for _ in range(config.DV_CHECK_PER_CLIENT_MINUTE):
        _assert_not_degraded(client, client.post("/check", json={"text": "hello"}))
    response = client.post("/check", json={"text": "secret words", "lang": lang})
    assert response.status_code == 429
    assert response.json() == {
        "reply": replies.reply("no_match", None, [], lang),
        "code": "rate_limited",
    }


def test_checker_failure_gives_the_fixed_no_match_reply(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(text: str, *args: object, **kwargs: object) -> None:
        raise RuntimeError(text)

    monkeypatch.setattr(api.main, "check", boom)
    response = client.post("/check", json={"text": "secret words", "lang": "hi"})
    assert response.status_code == 200
    assert response.json()["reply"] == replies.reply("no_match", None, [], "hi")
    assert "secret words" not in caplog.text


def test_check_is_rate_limited_without_a_console_key(client: TestClient) -> None:
    responses = [
        client.post("/check", json={"text": "hello"})
        for _ in range(config.DV_CHECK_PER_CLIENT_MINUTE + 1)
    ]
    assert [r.status_code for r in responses] == [200] * config.DV_CHECK_PER_CLIENT_MINUTE + [429]
    for response in responses[:-1]:
        _assert_not_degraded(client, response)


def test_refresh_and_check_share_one_budget(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = client.app.state.store
    budgets: list[float] = []
    inside: list[str] = []
    active = [False]

    @contextmanager
    def deadline(seconds: float) -> Iterator[None]:
        budgets.append(seconds)
        active[0] = True
        try:
            yield
        finally:
            active[0] = False

    def spy(name: str) -> None:
        real = getattr(store, name)

        def call(*args: object, **kwargs: object) -> object:
            inside.extend([name] if active[0] else [])
            return real(*args, **kwargs)

        monkeypatch.setattr(store, name, call)

    monkeypatch.setattr(store, "deadline", deadline)
    for name in ("refresh", "list_families", "write_trace"):
        spy(name)
    _assert_not_degraded(client, client.post("/check", json={"text": "hello sir"}))
    assert budgets == [config.CHECK_STORE_BUDGET_S]
    assert config.CHECK_STORE_BUDGET_S < config.CHECK_BUDGET_S
    assert inside == ["refresh", "list_families", "write_trace"]


def test_spent_budget_gives_the_fixed_reply(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = client.app.state.store
    left = [True]

    @contextmanager
    def deadline(seconds: float) -> Iterator[None]:
        yield

    def slow_refresh() -> None:
        left[0] = False  # the refresh used the whole budget

    def list_families() -> list:
        if not left[0]:
            raise MekoError("out of time", "timeout")
        return []

    monkeypatch.setattr(store, "deadline", deadline)
    monkeypatch.setattr(store, "refresh", slow_refresh)
    monkeypatch.setattr(store, "list_families", list_families)
    response = client.post("/check", json={"text": "hello sir"})
    assert response.json()["reply"] == replies.reply("no_match", None, [], "en")
    assert store.read_trace(response.json()["check_id"]).payload["reason"] == "MekoError"


def test_failed_refresh_is_recorded_as_degraded(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client.app.state.store, "refresh", _unreachable)
    check_id = client.post("/check", json={"text": "secret words"}).json()["check_id"]
    payload = client.app.state.store.read_trace(check_id).payload
    assert (payload["degraded"], payload["verdict"]["state"]) == (True, "no_match")
    assert "secret words" not in str(payload)


def test_many_lines_are_bounded_before_tagging(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []

    class Counting(SilentTagger):
        def tag_many(self, texts: list[str], max_sentences: int = 0) -> list[dict]:
            seen.append(len(texts))
            return super().tag_many(texts)

    monkeypatch.setattr("agents.checker.get_tagger", Counting)
    _assert_not_degraded(client, client.post("/check", json={"text": "a\n" * 5_000}))
    assert seen == [config.CHECK_MAX_LINES]


@pytest.mark.parametrize(
    ("text", "sent", "expected"),
    [
        ("आप अभी पैसे भेजो", {}, "hi"),
        ("aap abhi paise bhejo nahi to police aayegi", {}, "hi-Latn"),
        ("please send the money now", {}, "en"),
        ("आप अभी पैसे भेजो", {"lang": None}, "hi"),
        ("आप अभी पैसे भेजो", {"lang": "en"}, "en"),
        ("please send the money now", {"lang": "hi"}, "hi"),
    ],
)
def test_reply_language_follows_the_forward_unless_chosen(
    client: TestClient, text: str, sent: dict, expected: str
) -> None:
    response = client.post("/check", json={"text": text, **sent})
    _assert_not_degraded(client, response)
    assert response.json()["reply"] == replies.reply("no_match", None, [], expected)


@pytest.mark.parametrize("broken", ["refresh", "check"])
def test_degraded_check_without_lang_still_gets_a_fixed_sentence(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    broken: str,
) -> None:
    if broken == "refresh":
        monkeypatch.setattr(client.app.state.store, "refresh", _unreachable)
    else:
        monkeypatch.setattr(api.main, "check", _unreachable)
    response = client.post("/check", json={"text": "आप अभी पैसे भेजो"})
    assert response.status_code == 200
    assert response.json()["reply"] == replies.reply("no_match", None, [], "hi")
    assert "पैसे" not in caplog.text
    trace = client.app.state.store.read_trace(response.json()["check_id"])
    assert "पैसे" not in str(trace)


def test_refusals_without_lang_still_get_a_fixed_sentence(client: TestClient) -> None:
    fixed = replies.reply("no_match", None, [], "en")
    refused = [client.post("/check", json={"text": ""})]  # 422
    refused.append(client.post("/check", content=b"x" * (config.API_MAX_BODY_BYTES + 1)))  # 413
    for _ in range(config.DV_CHECK_PER_CLIENT_MINUTE):
        client.post("/check", json={"text": "hello"})
    refused.append(client.post("/check", json={"text": "hello"}))  # 429
    assert [r.status_code for r in refused] == [422, 413, 429]
    assert [r.json()["reply"] for r in refused] == [fixed] * 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [("आप अभी पैसे भेजो", "hi"), ("aap abhi paise bhejo nahi to police aayegi", "hi-Latn")],
)
def test_refusals_reply_in_the_language_of_the_forward(
    client: TestClient, text: str, expected: str
) -> None:
    fixed = replies.reply("no_match", None, [], expected)
    invalid = client.post("/check", json={"text": text, "extra": 1})
    for _ in range(config.DV_CHECK_PER_CLIENT_MINUTE):
        client.post("/check", json={"text": "hello"})
    limited = client.post("/check", json={"text": text})
    assert [invalid.status_code, limited.status_code] == [422, 429]
    assert [invalid.json()["reply"], limited.json()["reply"]] == [fixed, fixed]
