from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

import api.main
from adapters.meko.client import MekoError
from adapters.meko.records import BenchmarkRow, EdgeRow, Family
from api.deps import RATE_LIMIT
from api.schemas import MAX_TEXT_CHARS
from core import replies
from core.types import Observation

KEY = "test-console-key"
AUTH = {"X-Console-Key": KEY}
ORIGIN = "http://console.test"
GET_ROUTES = (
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


def test_check_returns_only_reply_and_check_id(client: TestClient) -> None:
    response = client.post("/check", json={"text": "hello sir"})
    _assert_not_degraded(client, response)
    body = response.json()
    assert set(body) == {"reply", "check_id"}
    assert body["reply"] == replies.reply("no_match", None, [], "en")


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


def _unreachable(*args: object, **kwargs: object) -> None:
    raise MekoError("network error: secret words", "network")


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


def test_console_store_failure_is_a_503_the_browser_can_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("list_families", "read_trace", "list_observations", "list_benchmark_rows"):
        monkeypatch.setattr(client.app.state.store, name, _unreachable)
    for path in GET_ROUTES:
        response = client.get(path, headers={**AUTH, "Origin": ORIGIN})
        assert response.status_code == 503
        assert response.json() == {"detail": "store_unavailable"}
        assert response.headers["access-control-allow-origin"] == ORIGIN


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


@pytest.mark.parametrize("path", GET_ROUTES)
def test_get_routes_need_the_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    client.app.state.store.write_trace("c1", "checker", {"verdict": {"evidence_obs": []}})
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"X-Console-Key": "wrong"}).status_code == 401
    assert client.get(path, headers=AUTH).status_code == 200
    monkeypatch.delenv("DV_CONSOLE_KEY")
    assert client.get(path, headers=AUTH).status_code == 503


@pytest.mark.parametrize("path", ["/check/nope/trace", "/families/nope/graph"])
def test_unknown_ids_are_not_found(client: TestClient, path: str) -> None:
    assert client.get(path, headers=AUTH).status_code == 404


def test_graph_and_families(client: TestClient) -> None:
    graph = client.get("/families/fam_x/graph", headers=AUTH).json()
    assert graph["moves"] == ["mv_authority", "mv_threat"]
    assert graph["edges"][0]["shared_count"] == 1
    [family] = client.get("/families", headers=AUTH).json()
    assert (family["sessions"], family["missing_mass"]) == (0, None)


def test_memory_filters_and_pages(client: TestClient) -> None:
    store = client.app.state.store
    for i in range(api.main.PAGE_SIZE + 1):
        obs = Observation(1, f"o{i}", "fam_x", "transition", {}, "decoy_01", "s1", "private")
        store.add_private(obs, "t")
    page = client.get("/memory?family=fam_x&status=private&page=2", headers=AUTH).json()
    assert (len(page["items"]), page["page"], page["pages"]) == (1, 2, 2)
    assert client.get("/memory?status=shared", headers=AUTH).json()["items"] == []
    assert client.get("/memory?status=bogus", headers=AUTH).status_code == 422


def test_bench_keeps_sources_apart(client: TestClient) -> None:
    for source, value in (("real", 0.25), ("simulated", 0.75)):
        row = BenchmarkRow(
            run_id="r",
            seed=7,
            condition="shared_on",
            metric="m",
            value=value,
            n=4,
            ci_low=0.0,
            ci_high=1.0,
            source=source,
        )
        client.app.state.store.add_benchmark_row(row, "t")
    body = client.get("/bench/latest", headers=AUTH).json()
    assert set(body) == {"real", "simulated"}
    assert [r["value"] for r in body["real"]] == [0.25]
    assert [r["value"] for r in body["simulated"]] == [0.75]


def test_bench_serves_only_the_latest_run_of_each_condition(client: TestClient) -> None:
    rows = (("a", "shared_on", 0.1), ("a", "shared_off", 0.2), ("b", "shared_on", 0.3))
    for run_id, condition, value in rows:
        row = BenchmarkRow(
            run_id=run_id, seed=7, condition=condition, metric="m", value=value, n=4,
            ci_low=0.0, ci_high=1.0, source="simulated",
        )  # fmt: skip
        client.app.state.store.add_benchmark_row(row, "t")
    body = client.get("/bench/latest", headers=AUTH).json()
    assert [r["value"] for r in body["simulated"]] == [0.2, 0.3]
    assert body["real"] == []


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


def test_published_explanation_wins_over_the_raw_trace(client: TestClient) -> None:
    store = client.app.state.store
    store.write_trace("c1", "checker", {"verdict": {"evidence_obs": []}})
    explanation = {"kind": "check", "trace": {"verdict": {"check_id": "c1"}}}
    store.write_trace("auditor:explain:c1", "auditor", explanation)
    body = client.get("/check/c1/trace", headers=AUTH).json()
    assert body == {**explanation, "check_id": "c1"}


def _add_rows(client: TestClient, *rows: tuple[str, str, str, float], seed: int = 7) -> None:
    """Simulated rows of (run_id, condition, metric, value), in write order."""
    for run_id, condition, metric, value in rows:
        row = BenchmarkRow(
            run_id=run_id,
            seed=seed,
            condition=condition,
            metric=metric,
            value=value,
            n=4,
            ci_low=0.0,
            ci_high=1.0,
            source="simulated",
        )
        client.app.state.store.add_benchmark_row(row, "t")


def _mass(client: TestClient) -> dict[str, tuple]:
    keys = ("missing_mass", "missing_mass_scope", "missing_mass_source")
    families = client.get("/families", headers=AUTH).json()
    return {f["family_id"]: tuple(f[k] for k in keys) for f in families}


def test_families_missing_mass_is_the_last_round_of_the_latest_run(client: TestClient) -> None:
    _add_rows(
        client,
        ("old", "shared_on", "missing_mass@r09", 0.9),
        ("new", "shared_on", "missing_mass@r02", 0.2),
        ("new", "shared_on", "missing_mass@r01", 0.6),
    )
    assert _mass(client) == {"fam_x": (0.2, "all_families", "simulated")}


def test_family_shows_its_own_missing_mass_or_the_overall_one(client: TestClient) -> None:
    store = client.app.state.store
    store.upsert_family(Family("fam_y", "Y", "impersonation", "2026-12-24T00:00:00Z"), "t")
    assert _mass(client)["fam_y"] == (None, "all_families", None)
    _add_rows(
        client,
        ("old", "shared_on;family=fam_x", "missing_mass@r09", 0.9),
        ("new", "shared_on;family=fam_x", "missing_mass@r02", 0.3),
        ("new", "shared_on;family=fam_x", "missing_mass@r01", 0.7),
        ("new", "shared_off;family=fam_y", "missing_mass@r02", 0.8),
        ("new", "shared_on", "missing_mass@r02", 0.5),
    )
    mean = "shared_on;family=fam_x;mean of seeds 7,8; range across seeds"
    _add_rows(client, ("mean", mean, "missing_mass@r02", 0.1), seed=-1)
    assert _mass(client) == {
        "fam_x": (0.3, "family", "simulated"),
        "fam_y": (0.5, "all_families", "simulated"),
    }


def test_bench_drops_breakdown_rows_of_superseded_runs(client: TestClient) -> None:
    _add_rows(
        client,
        ("a", "shared_on;family=fam_x", "missing_mass@r01", 0.1),
        ("a", "shared_on;token_savings not returned", "searches_without_token_savings", 1.0),
        ("b", "shared_on;datapack=ops", "meko_token_savings.tokens_saved", 2.0),
        ("b", "shared_on", "meko_calls@r01", 3.0),
        ("m", "shared_on;mean of seeds 7,8; range across seeds", "meko_calls@r01", 4.0),
    )
    body = client.get("/bench/latest", headers=AUTH).json()
    assert [r["value"] for r in body["simulated"]] == [2.0, 3.0, 4.0]


@pytest.mark.parametrize("lang", ["en", "hi"])
@pytest.mark.parametrize("text", ["x" * (MAX_TEXT_CHARS + 1), "", None])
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
    for _ in range(RATE_LIMIT):
        _assert_not_degraded(client, client.post("/check", json={"text": "hi"}))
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
    responses = [client.post("/check", json={"text": "hi"}) for _ in range(RATE_LIMIT + 1)]
    assert [r.status_code for r in responses] == [200] * RATE_LIMIT + [429]
    for response in responses[:-1]:
        _assert_not_degraded(client, response)


def test_cors_allows_only_configured_origins(client: TestClient) -> None:
    allowed = client.get("/families", headers={**AUTH, "Origin": ORIGIN})
    other = client.get("/families", headers={**AUTH, "Origin": "http://evil.test"})
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    assert "access-control-allow-origin" not in other.headers


def test_startup_refuses_the_fake_outside_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DV_ENV", "test")
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    with pytest.raises(RuntimeError, match="pytest"):
        with TestClient(api.main.create_app()):
            pass
