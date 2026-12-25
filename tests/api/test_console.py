"""The five console GET routes: shapes, filters, sources kept apart, CORS."""

import pytest
from fastapi.testclient import TestClient

from adapters.meko.records import BenchmarkRow, Family
from core import config
from core.types import Observation
from tests.api.conftest import AUTH, ORIGIN, _unreachable

GET_ROUTES = (
    "/check/c1/trace",
    "/families",
    "/families/fam_x/graph",
    "/memory",
    "/bench/latest",
)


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
    [family] = client.get("/families", headers=AUTH).json()["items"]
    assert (family["sessions"], family["missing_mass"]) == (0, None)


def test_memory_filters_and_pages(client: TestClient) -> None:
    store = client.app.state.store
    for i in range(config.API_PAGE_SIZE + 1):
        obs = Observation(1, f"o{i}", "fam_x", "transition", {}, "decoy_01", "s1", "private")
        store.add_private(obs, "t")
    page = client.get("/memory?family=fam_x&status=private&page=2", headers=AUTH).json()
    assert (len(page["items"]), page["page"], page["pages"]) == (1, 2, 2)
    assert client.get("/memory?status=shared", headers=AUTH).json()["items"] == []
    assert client.get("/memory?status=bogus", headers=AUTH).status_code == 422


def test_families_pages(client: TestClient) -> None:
    store = client.app.state.store
    for i in range(config.API_PAGE_SIZE):  # fam_x is already there
        family = Family(f"fam_{i:02d}", "F", "impersonation", "2026-12-24T00:00:00Z")
        store.upsert_family(family, "t")
    first = client.get("/families", headers=AUTH).json()
    second = client.get("/families?page=2", headers=AUTH).json()
    assert (len(first["items"]), first["page"], first["pages"]) == (config.API_PAGE_SIZE, 1, 2)
    assert (len(second["items"]), second["page"], second["pages"]) == (1, 2, 2)
    ids = {f["family_id"] for f in first["items"] + second["items"]}
    assert len(ids) == config.API_PAGE_SIZE + 1
    assert client.get("/families?page=3", headers=AUTH).json()["items"] == []
    assert client.get("/families?page=0", headers=AUTH).status_code == 422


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
    families = client.get("/families", headers=AUTH).json()["items"]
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


def test_cors_allows_only_configured_origins(client: TestClient) -> None:
    allowed = client.get("/families", headers={**AUTH, "Origin": ORIGIN})
    other = client.get("/families", headers={**AUTH, "Origin": "http://evil.test"})
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    assert "access-control-allow-origin" not in other.headers
