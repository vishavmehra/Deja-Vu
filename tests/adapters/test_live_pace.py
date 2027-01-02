"""Request spacing and the rate-limit retry, on a mock transport with a fake clock."""

import json

import httpx
import pytest

from adapters.meko._pace import Pacer
from adapters.meko.client import MekoClient, MekoError
from core import config


def _client(refusals: int, code: str, **options: object) -> tuple[MekoClient, list, list]:
    """The first `refusals` tool calls answer with the error `code`."""
    tried: list[str] = []
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["method"] != "tools/call":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body.get("id"), "result": {}})
        tried.append(body["params"]["name"])
        data = {"error": code} if len(tried) <= refusals else {"ok": True}
        result = {"content": [{"type": "text", "text": json.dumps(data)}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    client = MekoClient(httpx.MockTransport(handler), sleep=slept.append, **options)
    return client, tried, slept


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEKO_API_KEY", "k")


def test_requests_are_spaced_except_under_a_deadline() -> None:
    now, waits = [100.0], []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    client, _, _ = _client(0, "", pacer=Pacer(lambda: now[0], sleep))
    client.call("memory_get_all", {})  # initialize, initialized, then the call
    client.call("memory_add", {})
    assert waits == pytest.approx([config.MEKO_MIN_CALL_INTERVAL_S] * 3)
    with client.bounded(5):
        client.call("memory_get_all", {})
    assert len(waits) == 3


def test_a_rate_limited_read_is_asked_again() -> None:
    client, tried, slept = _client(2, "PAT_RATE_LIMITED")
    assert client.call("memory_get_all", {}) == {"ok": True}
    assert len(tried) == 3
    assert slept == list(config.MEKO_RATE_LIMIT_WAITS_S[:2])


def test_the_retries_of_a_read_are_bounded() -> None:
    client, tried, _ = _client(99, "PAT_RATE_LIMITED")
    with pytest.raises(MekoError, match="PAT_RATE_LIMITED"):
        client.call("conversation_list", {})
    assert len(tried) == 1 + len(config.MEKO_RATE_LIMIT_WAITS_S)


@pytest.mark.parametrize(
    ("tool", "code"),
    [
        ("memory_add", "PAT_RATE_LIMITED"),
        ("conversation_add_message", "PAT_RATE_LIMITED"),
        ("context_search", "PAT_RATE_LIMITED"),
        ("memory_get_all", "free_tier_limit_reached"),
        ("memory_add", "free_tier_limit_reached"),
    ],
)
def test_writes_metered_calls_and_quota_refusals_are_not_retried(tool: str, code: str) -> None:
    client, tried, slept = _client(99, code)
    with pytest.raises(MekoError, match=code):
        client.call(tool, {})
    assert tried == [tool] and not slept


def test_a_read_under_a_deadline_is_not_retried() -> None:
    client, tried, _ = _client(99, "PAT_RATE_LIMITED")
    with client.bounded(5), pytest.raises(MekoError):
        client.call("memory_get_all", {})
    assert len(tried) == 1


def test_the_save_at_exit_tells_its_listener_even_if_it_fails() -> None:
    from adapters.meko.live import LiveStore

    client, _, _ = _client(0, "")
    store, told = LiveStore(client), []
    store.after_exit_save = lambda: told.append(True)
    store.close = lambda: 1 / 0
    store._close_at_exit()
    assert told
    store.close, store.after_exit_save = lambda: None, None  # the real atexit hook stays quiet
