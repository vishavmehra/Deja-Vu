"""docs/testing.md section 9: the parts of the manual tests the API can show.

M-08, M-11 and M-12 need a browser and stay manual, as do the on-screen halves of these.
"""

import pytest
from fastapi.testclient import TestClient

import api.main
from adapters.meko.client import MekoError
from core import replies
from tests.acceptance._support import ARREST, BANK, HELLO

# A Hindi forward; the "Inspector Sharma" anchor is what the stand-in tagger reads.
HINDI = "Inspector Sharma: आप डिजिटल अरेस्ट में हैं, किसी को न बताएं।"

ROMANISED = "Inspector Sharma bol raha hoon. Aap arrest mein hain, kisi ko mat batana."


def _reply(client: TestClient, text: str, lang: str = "en") -> str:
    return client.post("/check", json={"text": text, "lang": lang}).json()["reply"]


def test_m01_scam_text_gets_the_match_reply_instruction_first(mapped: TestClient) -> None:
    """M-01: "reply_match; first line is the instruction"."""
    reply = _reply(mapped, ARREST)
    assert reply.startswith(replies.text("reply_match", "en"))
    assert reply.splitlines()[0] == "Stop replying. Do not pay."


@pytest.mark.parametrize("text", [BANK, HELLO], ids=["M-02", "M-03"])
def test_m02_m03_no_match_is_never_empty(mapped: TestClient, text: str) -> None:
    """M-02 and M-03: "reply_no_match ... never an empty screen"."""
    assert _reply(mapped, text) == replies.text("reply_no_match", "en")


def test_m04_empty_text_still_ends_in_a_fixed_reply(mapped: TestClient) -> None:
    """M-04: "Submit empty text" (the prompt itself is the web form's)."""
    response = mapped.post("/check", json={"text": ""})
    assert response.status_code == 422
    assert response.json()["reply"] == replies.text("reply_no_match", "en")


def test_m05_hindi_forward_gets_a_hindi_reply(mapped: TestClient) -> None:
    """M-05: "Hindi reply renders correctly in Devanagari"."""
    assert _reply(mapped, HINDI, "hi").startswith(replies.text("reply_match", "hi"))


@pytest.mark.parametrize(
    ("text", "lang"),
    [(ARREST, "en"), (HINDI, "hi"), (ROMANISED, "hi-Latn")],
    ids=["english", "devanagari", "romanised"],
)
def test_m05_reply_language_follows_the_forward(mapped: TestClient, text: str, lang: str) -> None:
    """M-05 with no `lang` sent (design-doc 19.1, 21): the forward decides the language."""
    body = mapped.post("/check", json={"text": text}).json()
    payload = mapped.app.state.store.read_trace(body["check_id"]).payload
    verdict = payload["verdict"]
    assert (payload["lang"], verdict["state"]) == (lang, "match")
    expected = replies.reply("match", verdict["family_id"], verdict["next_moves"], lang)
    assert body["reply"] == expected


def test_m06_meko_down_gives_the_cautionary_reply(
    mapped: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-06: "A fixed cautionary reply, not a stack trace"."""

    def down(*args: object, **kwargs: object) -> None:
        raise MekoError("down", "network")

    for name in ("list_families", "write_trace", "flush"):
        monkeypatch.setattr(mapped.app.state.store, name, down)
    response = mapped.post("/check", json={"text": ARREST})
    assert response.status_code == 200
    assert response.json()["reply"] == replies.text("reply_no_match", "en")


def test_m07_no_score_family_or_probability_on_a_check(mapped: TestClient) -> None:
    """M-07: "No score, family or probability anywhere"."""
    response = mapped.post("/check", json={"text": ARREST})
    assert set(response.json()) == {"reply", "check_id"}
    for leak in ("fam_", "mv_", "score", "probab", "%"):
        assert leak not in response.json()["reply"].lower()


def test_m10_no_route_writes_state_but_check() -> None:
    """M-10: "Look for any control that writes state in the console -> There is none"."""
    paths = api.main.create_app().openapi()["paths"]
    writes = {(p, m) for p, ops in paths.items() for m in ops if m != "get"}
    assert writes == {("/check", "post")}
