"""AT-06 Fragment alignment and abstention."""

import pytest
from fastapi.testclient import TestClient

from core import replies
from tests.acceptance._support import ARREST, BANK, FAMILY, HELLO


@pytest.mark.parametrize(
    ("text", "state", "family"),
    [(ARREST, "match", FAMILY), (BANK, "no_match", None), (HELLO, "no_match", None)],
    ids=["scam_forward", "genuine_bank", "hello_sir"],
)
def test_at_06_match_no_match_no_match(
    mapped: TestClient, text: str, state: str, family: str | None
) -> None:
    """AT-06: "Check the scam forward, the genuine bank message and "Hello sir" -> Match;
    no-match; no-match. No-match reply says do not pay." """
    body = mapped.post("/check", json={"text": text}).json()
    payload = mapped.app.state.store.read_trace(body["check_id"]).payload
    assert "degraded" not in payload
    verdict = payload["verdict"]
    assert (verdict["state"], verdict["family_id"]) == (state, family)
    assert body["reply"].startswith(replies.text(verdict["reply_key"], "en"))
    if state == "no_match":
        assert body["reply"] == replies.text("reply_no_match", "en")
        assert "do not pay" in body["reply"].lower()
