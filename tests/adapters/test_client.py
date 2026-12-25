import json

import httpx
import pytest

from adapters.meko.client import MekoClient, MekoError

KEY = "mko_tkn_test"


def reply(request, result, headers=None):
    body = json.loads(request.content)
    return httpx.Response(
        200, json={"jsonrpc": "2.0", "id": body.get("id"), "result": result}, headers=headers
    )


def text_result(value):
    text = value if isinstance(value, str) else json.dumps(value)
    return {"content": [{"type": "text", "text": text}]}


def make(handler, seen=None):
    def route(request):
        if seen is not None:
            seen.append(request)
        body = json.loads(request.content) if request.content.startswith(b"{") else {}
        if body.get("method") == "initialize":
            return reply(request, {}, {"Mcp-Session-Id": "sid-1"})
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        return handler(request)

    return MekoClient(httpx.MockTransport(route), sleep=lambda _: None)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("MEKO_API_KEY", KEY)
    monkeypatch.delenv("MEKO_MCP_URL", raising=False)


def test_call_handshakes_once_sends_auth_and_drops_none():
    seen = []
    client = make(lambda r: reply(r, text_result({"ok": 1})), seen)
    assert client.call("memory_add", {"text": "x", "metadata": None}) == {"ok": 1}
    client.call("memory_add", {"text": "y"})
    assert [json.loads(r.content)["method"] for r in seen] == [
        "initialize", "notifications/initialized", "tools/call", "tools/call",
    ]  # fmt: skip
    last = seen[2]
    assert last.headers["authorization"] == f"Bearer {KEY}"
    assert last.headers["user-agent"].startswith("deja-vu")
    assert last.headers["mcp-session-id"] == "sid-1"
    assert json.loads(last.content)["params"]["arguments"] == {"text": "x"}
    assert client.calls["memory_add"] == 2


def test_sse_reply_is_parsed():
    def handler(request):
        message = {"jsonrpc": "2.0", "id": json.loads(request.content)["id"]}
        message["result"] = text_result({"a": 2})
        return httpx.Response(
            200,
            text=f"event: message\ndata: {json.dumps(message)}\n\n",
            headers={"content-type": "text/event-stream"},
        )

    assert make(handler).call("t", {}) == {"a": 2}


@pytest.mark.parametrize(
    "value,code",
    [
        ({"error": "free_tier_limit_reached"}, "free_tier_limit_reached"),
        ("1 validation error for call[t]\n  input_value='SECRET TEXT'", "bad_reply"),
    ],
)
def test_error_replies_raise_without_echoing_arguments(value, code):
    client = make(lambda r: reply(r, text_result(value)))
    with pytest.raises(MekoError) as raised:
        client.call("t", {})
    assert raised.value.code == code
    assert "SECRET" not in str(raised.value)


def test_retries_429_and_5xx_a_bounded_number_of_times():
    attempts = []

    def flaky(request):
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(429 if len(attempts) == 1 else 503)
        return reply(request, text_result({}))

    assert make(flaky).call("t", {}) == {}
    assert len(attempts) == 3
    down = []
    client = make(lambda r: down.append(1) or httpx.Response(500))
    with pytest.raises(MekoError):
        client.call("t", {})
    assert len(down) == 3


def test_quota_403_is_not_retried_and_key_never_leaks():
    hits = []
    client = make(lambda r: hits.append(1) or httpx.Response(403, text=f"no {KEY}"))
    with pytest.raises(MekoError) as raised:
        client.call("t", {})
    assert len(hits) == 1
    assert KEY not in str(raised.value) + repr(client)


def test_missing_key_fails_before_any_request(monkeypatch):
    monkeypatch.delenv("MEKO_API_KEY")
    seen = []
    with pytest.raises(MekoError, match="MEKO_API_KEY"):
        make(lambda r: httpx.Response(200), seen).call("t", {})
    assert seen == []


def test_upload_posts_file_last_without_the_key():
    posted = []

    def handler(request):
        if request.url.host == "upload.example":
            posted.append(request)
            return httpx.Response(204)
        return reply(
            request,
            text_result(
                {"url": "https://upload.example/u", "fields": {"policy": "p"}, "key": "k1"}
            ),
        )

    assert make(handler).upload_document("p", "c", "a", "n.txt", b"body", "h") == "k1"
    (request,) = posted
    assert "authorization" not in request.headers
    body = request.read()
    assert body.index(b'name="policy"') < body.index(b'name="file"')


def test_rest_errors_carry_the_code():
    client = make(
        lambda r: httpx.Response(410, json={"data": None, "error": {"code": "ARTIFACT_EXPIRED"}})
    )
    with pytest.raises(MekoError) as raised:
        client.rest("GET", "/datapacks/p/artifacts/h")
    assert raised.value.code == "ARTIFACT_EXPIRED"


def test_bounded_calls_have_a_deadline_and_no_retry():
    seen = []
    client = make(lambda r: seen.append(r) or httpx.Response(503))
    with client.bounded(2.0), pytest.raises(MekoError):
        client.call("t", {})
    assert len(seen) == 1
    assert 0 < seen[0].extensions["timeout"]["read"] <= 2.0
    with pytest.raises(MekoError):
        client.call("t", {})  # outside the block: long timeout and retries again
    assert len(seen) == 4
    assert seen[-1].extensions["timeout"]["read"] == 60.0


def test_timeout_and_spent_budget_raise_meko_error():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    client = make(slow)
    with client.bounded(2.0), pytest.raises(MekoError) as raised:
        client.call("t", {})
    assert raised.value.code == "timeout"
    with client.bounded(0), pytest.raises(MekoError, match="out of time"):
        client.call("t", {})
    with client.bounded(0), pytest.raises(MekoError, match="out of time"):
        client.rest("GET", "/datapacks")
    assert client.calls == {"t": 1}  # calls refused unsent are not counted
    assert sum(client.purpose_calls.values()) == 1
