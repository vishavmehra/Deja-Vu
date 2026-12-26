"""tools/collect.py with fake transports: no network. Every value here is invented."""

from __future__ import annotations

import json

import httpx

from core import config
from tools import collect, collect_reports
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


def _entry(url: str, text: str = "Caller claimed to be an officer.", quote: str = "") -> dict:
    step = {"speaker": "scammer", "text": text, **({"quote": quote} if quote else {})}
    return {
        "url": url,
        "publisher": "Example",
        "date": None,
        "title": "Invented case",
        "family": "fam_digital_arrest",
        "kind": "scam",
        "lang": "en",
        "fidelity": "reconstruction",
        "terms": "invented",
        "steps": [step],
    }


def _robots(request: httpx.Request) -> httpx.Response:
    if request.url.host == "shut.example.com":
        return httpx.Response(200, text="User-agent: ClaudeBot\nDisallow: /\n")
    if request.url.host == "down.example.com":
        return httpx.Response(403)
    if request.url.path == "/page":
        return httpx.Response(200, text="<p>He said: <b>Call +91 98765 43210</b></p>")
    return httpx.Response(404)  # no robots.txt


def test_report_record_is_scrubbed_labelled_and_traceable() -> None:
    robots = collect_reports.Robots(_client(_robots))
    url = "https://ok.example.com/page?PRID=7"
    entries = [
        _entry(url + "#1", quote="Call +91 98765 43210"),
        _entry(url + "#2", "A second case."),
    ]
    one, two = collect_reports.from_reports(entries, robots)
    assert one["source_url"] == url and one["origin_id"] == two["origin_id"]  # one page, one origin
    assert one["turns"] == [
        {"speaker": "scammer", "text": "Caller claimed to be an officer.", "quote": "Call [PHONE]"}
    ]
    assert one["real_or_synthetic"] == "reconstructed" and one["fidelity"] == "reconstruction"
    assert "redacted_by" not in one


def test_verbatim_words_must_be_on_the_page(capsys) -> None:
    def entry(words: str) -> dict:
        made = _entry("https://ok.example.com/page", words)
        made["steps"][0]["verbatim"] = True
        return made | {"place": "Pune, Maharashtra", "target_paid": False}

    robots = collect_reports.Robots(_client(_robots))
    real, made_up = collect_reports.from_reports(
        [entry("Call +91 98765 43210"), entry("Pay now or be arrested")], robots
    )
    assert real["fidelity"] == "verbatim" and real["turns"][0]["verbatim"] is True
    assert real["turns"][0]["text"] == "Call [PHONE]" and real["target_paid"] is False
    assert made_up is None and "not on the page" in capsys.readouterr().out


def test_report_skips_disallowed_hosts_and_copied_text(capsys) -> None:
    entries = [
        _entry("https://shut.example.com/a"),
        _entry("https://down.example.com/a"),
        _entry("https://ok.example.com/long", "x" * (config.COLLECT_MAX_STEP_CHARS + 1)),
        _entry(
            "https://ok.example.com/quote",
            quote="word " * (config.COLLECT_MAX_QUOTE_WORDS + 1),
        ),
    ]
    robots = collect_reports.Robots(_client(_robots))
    assert list(collect_reports.from_reports(entries, robots)) == [None] * 4
    assert capsys.readouterr().out.count("skipped") == 4


def test_read_stops_a_host_on_429_but_not_on_404(capsys) -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        status = {"/gone": 404, "/stop": 429, "/robots.txt": 404}.get(request.url.path, 200)
        body = "<nav>" + "menu " * 40 + "</nav><p>" + "word " * 30 + "</p>"
        return httpx.Response(status, text=body)

    urls = [f"https://a.example.com/{p}" for p in ("gone", "page", "stop", "later")]
    collect_reports.read(urls, _client(handler))
    assert asked == ["/robots.txt", "/gone", "/page", "/stop"]
    out = capsys.readouterr().out
    assert "word word" in out and "menu" not in out
