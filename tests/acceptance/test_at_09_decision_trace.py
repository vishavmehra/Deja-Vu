"""AT-09 Decision trace and trace viewer.

The "under 2 minutes of effort" reading and the browser view are manual (testing.md M-09);
here one request with one id must already hold everything the reader needs.
"""

from fastapi.testclient import TestClient

from agents import auditor
from tests.acceptance._support import ARREST, CONSOLE_KEY, NOW

HEADERS = {"X-Console-Key": CONSOLE_KEY}


def _assert_explains(trace: dict) -> None:
    assert trace["memories"], "no memories behind the verdict"
    assert all(m["decoy_id"].startswith("decoy_") for m in trace["memories"])
    assert trace["graph_version"] >= 1
    assert isinstance(trace["score"], float) and trace["score"] > 0
    assert trace["state"] == "match"


def test_at_09_why_was_this_flagged(mapped: TestClient) -> None:
    """AT-09: "Ask "why was this flagged?" for a check_id -> Memories used, their decoys,
    graph version and confidence shown in under 2 minutes of effort"."""
    check_id = mapped.post("/check", json={"text": ARREST}).json()["check_id"]
    url = f"/check/{check_id}/trace"
    assert mapped.get(url).status_code == 401  # operator only: the sender cannot read it
    _assert_explains(mapped.get(url, headers=HEADERS).json())

    # The auditor's published explanation is what the viewer then shows.
    auditor.run(mapped.app.state.store, now=NOW, ids=[check_id])
    explained = mapped.get(url, headers=HEADERS).json()
    _assert_explains(explained)
    assert {"decoy_01", "decoy_02"} <= set(explained["decoys"])
