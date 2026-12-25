"""AT-11 Live Meko. "Visible in the Meko portal" is checked by eye; the test prints the id."""

import os
import subprocess
import sys
import uuid

import pytest

from adapters.meko.store import LiveStore
from tests.acceptance._support import ROOT, live
from tests.integration.test_meko_live import not_throwaway

ENTRY_POINTS = {
    "api": [
        "-c",
        "from fastapi.testclient import TestClient; import api.main; "
        "TestClient(api.main.create_app()).__enter__()",
    ],
    "runner": ["-m", "orchestrate.runner", "--rounds", "1", "--offline"],
    "benchmark": ["-m", "bench.run", "--quick", "--offline", "--seed", "7"],
    "seed_negatives": ["-m", "tools.seed_negatives"],
    "auditor": ["-m", "agents.auditor", "--all"],
}


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_at_11_fake_is_refused_outside_tests(name: str) -> None:
    """AT-11: "Start the demo with the fake adapter configured -> Fake is refused outside
    tests"."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "PYTEST_CURRENT_TEST" and not k.startswith("MEKO_")
    }
    env.update(DV_ENV="test", DV_ENTITY_SALT="x")
    done = subprocess.run(
        [sys.executable, *ENTRY_POINTS[name]],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode != 0
    assert "FakeStore runs only under pytest" in done.stderr


class TestLive:
    REAL = not_throwaway(os.environ)
    pytestmark = [
        *live(),
        pytest.mark.skipif(
            bool(REAL), reason=f"refused: not a dv-test-<date> datapack: {', '.join(REAL)}"
        ),
    ]

    def test_at_11_fresh_write_is_readable_from_meko(self) -> None:
        """AT-11: "then live -> a fresh write is visible in the Meko portal"."""
        trace_id = f"at11:{uuid.uuid4().hex}"
        with LiveStore() as store:
            store.write_trace(trace_id, "acceptance", {"action": "at11"})
        assert LiveStore().read_trace(trace_id).payload == {"action": "at11"}
        print(f"check in the Meko portal: {trace_id}")
