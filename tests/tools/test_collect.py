"""tools/collect.py with fake transports: no network. Every value here is invented."""

from __future__ import annotations

import json

import httpx

from core import config
from tools import collect
from tools.collect_scrub import scrub

_DIALOGUE = 'dialogue\n"Suspect: Call +91 98765 43210 now.  Innocent: Why?"\n'


def _client(handler, waits: list[float] | None = None) -> collect.Polite:
    waits = [] if waits is None else waits
    return collect.Polite(httpx.MockTransport(handler), clock=lambda: 100.0, sleep=waits.append)


def test_scrub_removes_every_identifier() -> None:
    text = (
        "Mail a.b@example.com, pay ravi99@okaxis or x@dvtest, see https://bad.example.com/p?t=9, "
        "ping @someone or u/some_user, call +91 98765-43210 or ९८७६५४३२१०, "
        "account 123456789012345, IFSC ABCD0123456, PAN ABCDE1234F, otp 482913"
    )
    out = scrub(text)
    for secret in ("example", "ravi99", "dvtest", "someone", "some_user", "43210", "९८७६", "t=9"):
        assert secret not in out
    for mark in ("EMAIL", "UPI", "LINK", "HANDLE", "PHONE", "ACCOUNT", "IFSC", "ID"):
        assert f"[{mark}]" in out
    assert "482913" in out  # shorter than COLLECT_MIN_DIGITS: an OTP is not an identifier


def test_hf_record_is_scrubbed_and_split_into_turns(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["user-agent"] == collect.USER_AGENT
        return httpx.Response(200, text=_DIALOGUE)

    records = collect.from_hf(_client(handler), "youtube_scam_calls")
    path, written, dropped = collect.collect(records, "t", 5, tmp_path)
    assert (written, dropped) == (1, 0)
    line = json.loads(path.read_text(encoding="utf-8"))
    assert line["turns"] == [
        {"speaker": "scammer", "text": "Call [PHONE] now."},
        {"speaker": "target", "text": "Why?"},
    ]
    assert line["real_or_synthetic"] == "real" and line["kind"] == "scam"
    assert "redacted_by" not in line  # a person still has to remove names


def test_only_real_genuine_lookalike_sms_is_taken(tmp_path) -> None:
    rows = (
        "text,label,origin,channel\n"
        "Your parcel is out for delivery,safe,real,sms\n"
        "Your parcel is out for delivery today,safe,written,sms\n"
        "Pay the bank now,scam,real,sms\n"
        "See you at dinner,safe,real,sms\n"
    )
    records = collect.from_hf(
        _client(lambda r: httpx.Response(200, text=rows)), "scam_shield_genuine_sms"
    )
    assert collect.collect(records, "t", 100, tmp_path)[1] == 1


def test_limit_is_capped(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "COLLECT_MAX_ITEMS", 2)
    records = ({"item_id": str(i)} for i in range(10))
    assert collect.collect(records, "t", 50, tmp_path)[1] == 2


def test_reddit_without_credentials_makes_no_request(capsys) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert list(collect.from_reddit(_client(handler), "Scams", {})) == []
    assert capsys.readouterr().out.count("\n") == 1


def test_reddit_waits_stops_on_429_and_keeps_no_author(tmp_path) -> None:
    calls: list[str] = []
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("access_token"):
            return httpx.Response(200, json={"access_token": "t"})
        if "after" in request.url.params:
            return httpx.Response(429)
        post = {"id": "abc", "author": "poster_name", "title": "Got a call", "selftext": "Help"}
        return httpx.Response(200, json={"data": {"children": [{"data": post}], "after": "x"}})

    env = {"REDDIT_CLIENT_ID": "i", "REDDIT_CLIENT_SECRET": "s"}
    records = collect.from_reddit(_client(handler, waits), "Scams", env)
    path, written, _ = collect.collect(records, "t", 50, tmp_path)
    assert written == 1 and len(calls) == 3  # nothing after the refusal
    assert waits == [config.COLLECT_MIN_INTERVAL_S]  # second request to oauth.reddit.com
    assert "poster_name" not in path.read_text(encoding="utf-8")
