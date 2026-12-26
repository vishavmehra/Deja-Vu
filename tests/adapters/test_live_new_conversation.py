"""A turn added right after its conversation is created may be refused as not_found."""

import json

import httpx
import pytest

from adapters.meko.client import MekoClient, MekoError
from adapters.meko.store import LiveStore
from core import config

WAITS = list(config.MEKO_NEW_CONVERSATION_WAITS_S)


def make(monkeypatch, refusals: int, code: str = "not_found"):
    """A client whose `conversation_add_message` is refused `refusals` times."""
    monkeypatch.setenv("MEKO_API_KEY", "mko_tkn_test")
    monkeypatch.delenv("MEKO_MCP_URL", raising=False)
    tried: list[str] = []
    slept: list[float] = []

    def handler(request):
        body = json.loads(request.content)
        if body["method"] != "tools/call":
            status = 200 if body["method"] == "initialize" else 202
            return httpx.Response(status, json={"id": body.get("id"), "result": {}})
        name = body["params"]["name"]
        data = {"id": "c1", "results": [{"id": "m1"}], "memories": [], "total_pages": 1}
        if name == "conversation_add_message":
            tried.append(name)
            data = {"error": code} if len(tried) <= refusals else {"status": "accepted"}
        result = {"content": [{"type": "text", "text": json.dumps(data)}]}
        return httpx.Response(200, json={"id": body["id"], "result": result})

    return MekoClient(httpx.MockTransport(handler), sleep=slept.append), tried, slept


def add(client):
    client.add_turn("pack", "c1", "agent", "in", "out", "seed")


def test_turn_is_retried_with_backoff(monkeypatch):
    client, tried, slept = make(monkeypatch, refusals=3)
    add(client)
    assert (len(tried), slept) == (4, WAITS[:3])


def test_retries_are_bounded(monkeypatch):
    client, tried, slept = make(monkeypatch, refusals=99)
    with pytest.raises(MekoError) as raised:
        add(client)
    assert raised.value.code == "not_found"
    assert (len(tried), slept) == (len(WAITS) + 1, WAITS)


def test_other_errors_are_not_retried(monkeypatch):
    client, tried, slept = make(monkeypatch, refusals=99, code="free_tier_limit_reached")
    with pytest.raises(MekoError):
        add(client)
    assert (len(tried), slept) == (1, [])


@pytest.mark.parametrize("code,raises", [("not_found", False), ("free_tier_limit_reached", True)])
def test_lost_decision_log_turn_does_not_stop_a_flush(monkeypatch, code, raises):
    client, tried, _ = make(monkeypatch, refusals=99, code=code)
    for name in ("OPS", "INTEL"):
        monkeypatch.setenv(f"MEKO_DATAPACK_{name}", f"pack-{name.lower()}")
    store = LiveStore(client)
    store.write_trace("t1", "verifier", {"action": "promote"})
    if raises:
        with pytest.raises(MekoError):
            store.flush()
    else:
        store.flush()
    assert tried and store.read_trace("t1") is not None
    assert not store._buffer  # the row itself was sent
