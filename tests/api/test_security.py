"""safety.md and env.template.md: the route set, the console key and the rate limit."""

import secrets

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import api.deps
import api.main
from core import config, replies
from tests.api.conftest import AUTH, KEY, ORIGIN, SilentTagger, _assert_not_degraded

NO_MATCH = replies.reply("no_match", None, [], "en")


def test_only_the_documented_routes_exist(client: TestClient) -> None:
    """technical-doc 6.2: six routes, no API docs pages and nothing else."""
    documented = {
        ("POST", "/check"),
        ("GET", "/check/{check_id}/trace"),
        ("GET", "/families"),
        ("GET", "/families/{family_id}/graph"),
        ("GET", "/memory"),
        ("GET", "/bench/latest"),
    }
    served = {
        (method, route.path)
        for router in (api.main.public, api.main.console)
        for route in router.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert served == documented
    for path in ("/docs", "/redoc", "/openapi.json", "/health", "/assignments"):
        assert client.get(path, headers=AUTH).status_code == 404


def test_console_key_is_compared_in_constant_time(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    compared: list[tuple[bytes, bytes]] = []
    real = secrets.compare_digest

    def spy(a: bytes, b: bytes) -> bool:
        compared.append((a, b))
        return real(a, b)

    monkeypatch.setattr(api.deps.secrets, "compare_digest", spy)
    assert client.get("/families", headers={"X-Console-Key": "wrong"}).status_code == 401
    assert compared == [(b"wrong", KEY.encode())]
    non_ascii = {"X-Console-Key": "ключ".encode()}
    assert client.get("/families", headers=non_ascii).status_code == 401


def test_key_is_checked_before_the_query_and_input_is_not_echoed(client: TestClient) -> None:
    assert client.get("/memory?status=secretwords").status_code == 401
    response = client.get("/memory?status=secretwords", headers=AUTH)
    assert response.status_code == 422
    assert "secretwords" not in response.text


def test_forwarding_headers_do_not_reset_the_rate_limit(client: TestClient) -> None:
    codes = []
    for i in range(config.DV_CHECK_PER_CLIENT_MINUTE + 1):
        spoofed = {
            "X-Forwarded-For": f"10.0.0.{i}",
            "X-Real-IP": f"10.0.1.{i}",
            "Forwarded": f"for=10.0.2.{i}",
        }
        codes.append(client.post("/check", json={"text": "hello"}, headers=spoofed).status_code)
    assert codes == [200] * config.DV_CHECK_PER_CLIENT_MINUTE + [429]


def test_deeply_nested_non_json_body_gets_the_fixed_reply(client: TestClient) -> None:
    for _ in range(config.DV_CHECK_PER_CLIENT_MINUTE):
        _assert_not_degraded(client, client.post("/check", json={"text": "hello"}))
    headers = {"Content-Type": "text/plain"}
    response = client.post("/check", content=b"[" * 30_000, headers=headers)
    assert response.status_code == 422
    assert response.json() == {"reply": NO_MATCH, "code": "invalid_request"}


@pytest.fixture(autouse=True)
def silent_tagger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.setattr("agents.checker.get_tagger", SilentTagger)


def _from(app: object, host: str) -> TestClient:
    return TestClient(app, client=(host, 1000))  # the app is already started


def _codes(client: TestClient, n: int) -> list[int]:
    return [client.post("/check", json={"text": "hello"}).status_code for _ in range(n)]


def test_one_client_cannot_use_up_the_day(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(api.deps.time, "monotonic", lambda: now[0])
    app = api.main.create_app()
    with TestClient(app) as first:
        taken = []
        for now[0] in (0.0, 61.0, 122.0, 183.0):
            taken += _codes(first, config.DV_CHECK_PER_CLIENT_MINUTE)
        assert taken.count(200) == config.DV_CHECK_PER_CLIENT_DAY < config.DV_CHECK_PER_DAY
        assert config.DV_CHECK_PER_CLIENT_MINUTE < config.DV_CHECK_PER_MINUTE
        refused = first.post("/check", json={"text": "hello"})
        assert refused.json() == {"reply": NO_MATCH, "code": "rate_limited"}
        assert _codes(_from(app, "192.0.2.7"), 1) == [200]  # others are still served
        now[0] = api.deps.DAY_S + 200
        assert _codes(first, 1) == [200]


def test_client_caps_can_be_set_and_a_global_refusal_costs_the_client_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DV_CHECK_PER_CLIENT_MINUTE", "2")
    monkeypatch.setenv("DV_CHECK_PER_CLIENT_DAY", "2")
    monkeypatch.setenv("DV_CHECK_PER_MINUTE", "1")
    now = [0.0]
    monkeypatch.setattr(api.deps.time, "monotonic", lambda: now[0])
    with TestClient(api.main.create_app()) as client:
        assert _codes(client, 4) == [200, 429, 429, 429]
        now[0] = 61.0
        assert _codes(client, 1) == [200]


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("2001:db8:1:2::1", "2001:db8:1:2:ffff::9", True),
        ("2001:db8:1:2::1", "2001:db8:1:3::1", False),
        ("::ffff:192.0.2.1", "::ffff:192.0.2.2", False),
        ("::ffff:192.0.2.1", "192.0.2.1", True),
        ("192.0.2.1", "192.0.2.2", False),
    ],
)
def test_ipv6_clients_are_grouped_by_64(
    monkeypatch: pytest.MonkeyPatch, first: str, second: str, same: bool
) -> None:
    app = api.main.create_app()
    with TestClient(app):
        assert 429 in _codes(_from(app, first), config.DV_CHECK_PER_CLIENT_MINUTE + 1)
        assert _codes(_from(app, second), 1) == [429 if same else 200]


def test_wrong_console_keys_lock_the_client_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DV_CONSOLE_KEY", KEY)
    now = [0.0]
    monkeypatch.setattr(api.deps.time, "monotonic", lambda: now[0])
    app = api.main.create_app()
    with TestClient(app) as client:
        wrong = {"X-Console-Key": "wrong"}
        codes = [
            client.get("/families", headers=wrong).status_code
            for _ in range(config.CONSOLE_KEY_FAILS_PER_MINUTE + 1)
        ]
        assert codes == [401] * config.CONSOLE_KEY_FAILS_PER_MINUTE + [429]
        assert client.get("/families", headers=AUTH).status_code == 429
        assert _from(app, "192.0.2.7").get("/families", headers=AUTH).status_code == 200
        now[0] = 61.0
        assert client.get("/families", headers=AUTH).status_code == 200


def test_short_console_key_turns_the_console_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    short = "s" * (config.MIN_CONSOLE_KEY_CHARS - 1)
    monkeypatch.setenv("DV_CONSOLE_KEY", short)
    with TestClient(api.main.create_app()) as client:
        assert client.get("/families", headers={"X-Console-Key": short}).status_code == 503
        assert _codes(client, 1) == [200]
    assert "console routes are off" in caplog.text
    assert short not in caplog.text


def test_security_headers(client: TestClient) -> None:
    console = [
        client.get("/families", headers=AUTH),
        client.get("/families"),
        client.get("/nope"),
    ]
    for response in console:
        assert response.headers["cache-control"] == "no-store"
    checks = [
        client.post("/check", json={"text": "hello"}),
        client.post("/check", json={"text": ""}),
        client.post("/check", content=b"x" * (config.API_MAX_BODY_BYTES + 1)),
    ]
    preflight = client.options(
        "/check", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"}
    )
    for response in [*console, *checks, preflight]:
        assert response.headers["x-content-type-options"] == "nosniff"
