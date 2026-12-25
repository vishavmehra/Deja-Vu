"""AT-07 Next-step prediction."""

import pytest
from fastapi.testclient import TestClient

from core import config, replies
from tests.acceptance._support import FAMILY, LINES

PARTIAL = "\n".join(
    LINES[m] for m in ("mv_authority", "mv_accusation", "mv_block_verify", "mv_isolate")
)


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_at_07_up_to_three_next_moves_and_nothing_numeric(mapped: TestClient, lang: str) -> None:
    """AT-07: "Check a partial script of a mapped family -> Up to 3 moves above
    PREDICT_MIN; no probability or family name in the response"."""
    response = mapped.post("/check", json={"text": PARTIAL, "lang": lang})
    body = response.json()
    assert set(body) == {"reply", "check_id"}
    verdict = mapped.app.state.store.read_trace(body["check_id"]).payload["verdict"]
    moves = verdict["next_moves"]
    assert 1 <= len(moves) <= 3
    assert all(p >= config.PREDICT_MIN for _, p in moves)

    # The reply is exactly the fixed sentences for those moves (I-2).
    assert body["reply"] == replies.reply("match", FAMILY, moves, lang)
    assert body["reply"] != replies.text("reply_match", lang)  # a next step was named
    text = body["reply"].lower()
    assert "fam_" not in text and "mv_" not in text and "%" not in text
    assert "digital arrest" not in text and "digital_arrest" not in text
    assert not any(f"{p:.2f}" in text for _, p in moves)
