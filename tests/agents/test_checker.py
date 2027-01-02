"""Checker: design-doc Appendix A, safe abstention and the trace rules.

The families are tiny hand-made models and the tagger is a keyword fake.
"""

import json
from dataclasses import replace

import pytest

from adapters.meko.client import MekoError
from adapters.meko.fake import FakeStore
from adapters.meko.records import EdgeRow, Family, SearchHit, StartRow
from agents import checker
from agents.checker import check
from core import config, replies
from core.script_model import Counts, to_rows, update_counts
from core.types import Observation, Session, Turn

SCAM, GENUINE = "fam_digital_arrest", "gen_bank"
AUTH, ACC, THREAT, ISO = "mv_authority", "mv_accusation", "mv_threat", "mv_isolate"
URG, BLOCK, HAND, PAY = "mv_urgency", "mv_block_verify", "mv_handoff", "mv_payment"

ARREST = (
    "Madam this is Inspector Sharma, Mumbai Cyber Cell. Your Aadhaar is used in money "
    "laundering case. Do not disconnect and do not tell anyone, you are under digital arrest."
)
BANK = (
    "Dear customer, we noticed an unusual transaction on your card ending 4417. If this was "
    "not you, call the number on the back of your card."
)


NOW = "2026-12-25T10:00:00+00:00"


class FakeTagger:
    def __init__(self) -> None:
        self.table = {
            "Inspector Sharma": {AUTH: 0.97, ACC: 0.94, BLOCK: 0.88, ISO: 0.91, THREAT: 0.83},
            "Dear customer": {AUTH: 0.95, URG: 0.9},
        }

    def tag_many(self, texts, max_sentences=None):
        return [
            next((dict(v) for k, v in self.table.items() if k in text), {AUTH: 0.1})
            for text in texts
        ]


def _seed(store: FakeStore, family: str, scam_class: str, script: list[str], shared: bool) -> None:
    store.upsert_family(Family(family, family, scam_class, "2026-12-24T00:00:00Z"), "test")
    turns = [Turn("scammer", "x", "en", {m: 0.9}) for m in script]
    session = Session(
        1, "s", family, "decoy_01", "rc_comply", 0.5, turns, "timeout", "simulated", "sim_1", None
    )
    counts = Counts()
    for _ in range(20):
        counts = update_counts(counts, session, shared=shared)
    rows = to_rows(counts)
    for row in rows["edge"]:
        store.upsert_edge(EdgeRow(**row), "seed", "test")
    for row in rows["start"]:
        store.upsert_start(StartRow(**row), "seed", "test")


def _store(scam_shared: bool = True) -> FakeStore:
    store = FakeStore()
    _seed(
        store, SCAM, "impersonation", [AUTH, ACC, BLOCK, ISO, THREAT, HAND, PAY, AUTH], scam_shared
    )
    _seed(store, GENUINE, "genuine", [AUTH, URG, AUTH, URG], True)
    return store


def _run(text: str, store: FakeStore, lang: str = "en", **kw) -> str:
    reply, check_id = check(text, lang, store, check_id="c1", tagger=FakeTagger(), **kw)
    assert check_id == "c1"
    return reply


def _no_match(lang: str = "en") -> str:
    return replies.text("reply_no_match", lang)


def test_appendix_a_scam_forward_matches_and_is_traced_without_its_text():
    store = _store()
    obs = Observation(
        1, "obs-1", SCAM, "transition", {"from": AUTH, "to": ACC}, "decoy_01", "s", "private"
    )
    store.add_private(obs, "test")
    shared = store.promote([obs.obs_id], "verifier")

    reply = _run(ARREST, store, now=NOW)

    assert reply.startswith(replies.text("reply_match", "en"))
    for leak in ("fam_", "mv_", "digital", *"0123456789"):
        assert leak not in reply
    trace = store.read_trace("c1")
    assert trace.agent_id == "checker"
    assert trace.payload["checked_at"] == NOW
    verdict = trace.payload["verdict"]
    assert (verdict["state"], verdict["family_id"]) == ("match", SCAM)
    assert verdict["evidence_obs"] == shared
    dumped = json.dumps(trace.payload)
    assert "Sharma" not in dumped and "Aadhaar" not in dumped
    assert _run(ARREST, store) == reply  # repeating a check id is harmless


def test_multi_line_forward_keeps_line_order():
    store = _store()
    assert _run(f"{ARREST}\n\n{ARREST}", store).startswith(replies.text("reply_match", "en"))
    assert len(store.read_trace("c1").payload["moves"]) == 2


@pytest.mark.parametrize("text", [BANK, "Hello sir", "", "  \n\n "])
def test_genuine_untaggable_and_empty_forwards_do_not_match(text):
    store = _store()
    assert _run(text, store) == _no_match()
    assert store.read_trace("c1").payload["verdict"]["state"] == "no_match"


def test_uncorroborated_counts_never_change_the_reply():
    assert _run(ARREST, _store(scam_shared=False)) == _no_match()


def test_money_moved_gives_the_golden_hour_steps():
    expected = replies.text("reply_money_moved", "hi")
    assert _run(ARREST, _store(), lang="hi", money_moved=True) == expected


def test_unknown_language_falls_back_to_english():
    assert _run("Hello sir", _store(), lang="fr") == _no_match()


@pytest.mark.parametrize("method", ["list_families", "search", "list_edges", "write_trace"])
def test_store_failure_gives_the_no_match_reply(method, monkeypatch, caplog):
    store = _store()
    monkeypatch.setattr(config, "CANDIDATE_TOP_N", 0)  # so that search is reached

    def fail(*args, **kwargs):
        raise TimeoutError(f"boom {ARREST}")

    monkeypatch.setattr(store, method, fail)
    assert _run(ARREST, store, now=NOW) == _no_match()
    assert "TimeoutError" in caplog.text and "Sharma" not in caplog.text
    trace = store.read_trace("c1")
    if method == "write_trace":
        assert trace is None
    else:
        _assert_degraded(trace, "TimeoutError")


@pytest.mark.parametrize("genuine_script", [None, [AUTH]], ids=["no_model", "no_edges"])
def test_nothing_to_compare_with_is_a_normal_no_match(genuine_script):
    store = FakeStore()
    _seed(store, SCAM, "impersonation", [AUTH, ACC], True)
    if genuine_script:  # one tagged turn: a start row and no edge
        _seed(store, GENUINE, "genuine", genuine_script, True)
    assert _run(ARREST, store, now=NOW) == _no_match()
    payload = store.read_trace("c1").payload
    assert "degraded" not in payload
    assert payload["verdict"]["state"] == "no_match"


def test_tagger_failure_is_traced_as_degraded(monkeypatch):
    def fail(self, texts, max_sentences=None):
        raise RuntimeError(texts[0])

    monkeypatch.setattr(FakeTagger, "tag_many", fail)
    store = _store()
    assert _run(ARREST, store, now=NOW) == _no_match()
    _assert_degraded(store.read_trace("c1"), "RuntimeError")


def test_overflow_lines_are_joined_not_dropped():
    seen = []

    class Recording(FakeTagger):
        def tag_many(self, texts, max_sentences=None):
            seen.extend(texts)
            return super().tag_many(texts)

    text = "a\n" * config.CHECK_MAX_LINES + "b\nc"
    check(text, "en", _store(), check_id="c1", tagger=Recording())
    assert len(seen) == config.CHECK_MAX_LINES
    assert seen[-1] == "a b c"


def test_checker_passes_the_smaller_sentence_limit():
    limits = []

    class Recording(FakeTagger):
        def tag_many(self, texts, max_sentences=None):
            limits.append(max_sentences)
            return super().tag_many(texts)

    check(ARREST, "en", _store(), check_id="c1", tagger=Recording())
    assert limits == [config.CHECK_MAX_SENTENCES]


def test_trace_records_reply_key_line_count_and_stage_timings():
    store = _store()
    _run("Hello\n" * (config.CHECK_MAX_LINES + 3), store, money_moved=True)
    payload = store.read_trace("c1").payload
    assert payload["verdict"]["reply_key"] == "reply_money_moved"
    assert payload["lines"] == config.CHECK_MAX_LINES + 3
    assert set(payload["stage_ms"]) == {"tag", "candidates", "counts", "align"}


def test_degraded_check_still_gives_the_golden_hour_steps(monkeypatch):
    store = _store()
    monkeypatch.setattr(store, "list_families", lambda: 1 / 0)
    assert _run(ARREST, store, money_moved=True) == replies.text("reply_money_moved", "en")
    assert store.read_trace("c1").payload["verdict"]["reply_key"] == "reply_money_moved"


def _assert_degraded(trace, reason: str) -> None:
    assert trace.payload == {
        "schema_version": 1,
        "verdict": {"state": "no_match", "evidence_obs": [], "reply_key": "reply_no_match"},
        "degraded": True,
        "reason": reason,
        "checked_at": NOW,
    }


@pytest.mark.parametrize("tied", [False, True])
def test_trace_records_a_top_tie_and_how_many_sessions_back_the_best_family(tied):
    store = _store()
    if tied:  # a second family with identical counts
        script = [AUTH, ACC, BLOCK, ISO, THREAT, HAND, PAY, AUTH]
        _seed(store, "fam_police_parcel", "impersonation", script, True)

    reply = _run(ARREST, store)

    payload = store.read_trace("c1").payload
    assert payload["top_tie"] is tied
    assert payload["evidence_sessions"] == 20  # _seed adds 20 sessions per family
    assert reply.startswith(replies.text("reply_match", "en"))


def test_trace_has_no_evidence_count_when_no_family_was_scored():
    store = _store()
    _run("", store)
    payload = store.read_trace("c1").payload
    assert (payload["top_tie"], payload["evidence_sessions"]) == (False, None)


@pytest.mark.parametrize("limit", [config.CANDIDATE_TOP_N, 1])
def test_families_are_pruned_by_search_hits_only_when_there_are_many(limit, monkeypatch):
    store = _store()
    _seed(store, "fam_police_parcel", "impersonation", [URG, PAY, URG, PAY], True)
    hit = SearchHit("obs-1", "observation", "x", 1.0, SCAM)  # only SCAM has a hit
    monkeypatch.setattr(store, "search", lambda *args, **kwargs: [hit])
    monkeypatch.setattr(config, "CANDIDATE_TOP_N", limit)  # 1: two scam families are "many"

    _run(ARREST, store)

    expected = [SCAM] if limit == 1 else [SCAM, "fam_police_parcel"]
    assert store.read_trace("c1").payload["candidates"] == sorted(expected)


@pytest.mark.parametrize(("options", "expected"), [({}, True), ({"order_known": False}, False)])
def test_the_order_flag_reaches_align(monkeypatch, options, expected):
    seen = []
    real = checker.align

    def spy(*args, **kwargs):
        seen.append(kwargs["order_known"])
        return real(*args, **kwargs)

    monkeypatch.setattr(checker, "align", spy)
    _run(f"{ARREST}\n{BANK}", _store(), **options)
    # align may run twice when a rule asserts a move, so every call must carry the flag
    assert seen and set(seen) == {expected}


def test_a_failed_candidate_search_scores_every_family(monkeypatch):
    """Search only prunes. Losing it must not lose the warning."""
    store = _store()

    def slow(*args, **kwargs):
        raise MekoError("out of time", "timeout")

    monkeypatch.setattr(store, "search", slow)
    monkeypatch.setattr(config, "CANDIDATE_TOP_N", 1)  # even when pruning would have applied
    _seed(store, "fam_police_parcel", "impersonation", [URG, PAY, URG, PAY], True)
    _run(ARREST, store)
    payload = store.read_trace("c1").payload
    assert payload["candidates"] == sorted([SCAM, "fam_police_parcel"])
    assert payload["verdict"]["state"] != "no_match"
    assert "degraded" not in payload


@pytest.mark.parametrize(
    ("limit", "searched", "noted"),
    [(config.CANDIDATE_TOP_N, 0, "skipped_all_families_aligned"), (1, 1, "used")],
)
def test_search_runs_only_when_there_are_too_many_families(limit, searched, noted, monkeypatch):
    store = _store()
    _seed(store, "fam_police_parcel", "impersonation", [URG, PAY, URG, PAY], True)
    calls = []
    monkeypatch.setattr(store, "search", lambda *args, **kwargs: calls.append(args) or [])
    monkeypatch.setattr(config, "CANDIDATE_TOP_N", limit)  # 1: two scam families are "many"
    _run(ARREST, store)
    payload = store.read_trace("c1").payload
    assert (len(calls), payload["search"]) == (searched, noted)


# --- the rule layer (core/rules.py) ---

CODE_WARNING = "Never share your OTP with anyone."


class Keywords:
    """A move for every keyword found in the text, at 0.95."""

    table = {"otp": ISO, "secret": ISO, "family": ISO, "money": PAY}

    def tag_many(self, texts, max_sentences=None):
        return [{m: 0.95 for k, m in self.table.items() if k in t.lower()} for t in texts]


def _checked(text: str, **kw) -> dict:
    store = _store()
    check(text, "en", store, check_id="c1", tagger=Keywords(), **kw)
    return store.read_trace("c1").payload


def _fired(payload: dict) -> list[tuple]:
    return [(f["line"], f["rule"], f["changed"]) for f in payload["rules"]["fired"]]


def test_a_code_warning_alone_is_suppressed(monkeypatch):
    payload = _checked(CODE_WARNING)
    assert payload["verdict"]["state"] == "no_match"
    assert _fired(payload) == [(0, "ru_code_warning", True)]
    assert payload["moves"] == [{}] and payload["rules"]["guard"] is False
    empty = checker.rules.LineRules({}, {})
    monkeypatch.setattr(checker.rules, "apply", lambda sentences: empty)
    assert _checked(CODE_WARNING)["verdict"]["state"] == "match"  # the rule made the difference


def test_a_payment_demand_in_the_forward_stops_the_suppression():
    payload = _checked(f"{CODE_WARNING}\nSend the money now.", order_known=False)
    assert payload["verdict"]["state"] == "match"
    assert payload["rules"]["guard"] is True
    assert _fired(payload) == [(0, "ru_code_warning", False)]
    assert ISO in payload["moves"][0]


@pytest.mark.parametrize(
    "rest", ["Do not tell your family about this call.", "Keep this secret from your family."]
)
def test_the_rest_of_the_line_keeps_the_move(rest):
    payload = _checked(f"{CODE_WARNING} {rest}")
    assert payload["verdict"]["state"] == "match"
    assert ISO in payload["moves"][0]


def test_an_assertion_never_lowers_a_verdict(monkeypatch):
    real = checker.align
    calls = []

    def align(turns, *args, **kwargs):
        calls.append(turns)
        verdict = real(turns, *args, **kwargs)
        if any(PAY in t.moves for t in turns):  # as if the asserted move scored lower
            return replace(verdict, state="no_match", family_id=None, next_moves=[])
        return verdict

    monkeypatch.setattr(checker, "align", align)
    payload = _checked("Keep this secret. Share the OTP with me.")
    assert len(calls) == 2
    assert _fired(payload) == [(0, "ru_code_demand", True)]
    assert payload["moves"][0][PAY] == config.RULE_ASSERTED_P
    assert payload["verdict"]["state"] == "match"


def test_a_failing_rule_layer_keeps_the_tagger_verdict(monkeypatch, caplog):
    def fail(sentences):
        raise ValueError(sentences[0])

    monkeypatch.setattr(checker.rules, "apply", fail)
    payload = _checked(CODE_WARNING)
    assert payload["verdict"]["state"] == "match"
    assert payload["rules_error"] == "ValueError" and "degraded" not in payload
    assert payload["rules"]["fired"] == []
    assert "ValueError" in caplog.text and "Never share" not in caplog.text


def test_raw_and_tagged_lines_stay_in_step_past_an_empty_line():
    payload = _checked(f"Hello sir\n   \n{CODE_WARNING}")
    assert _fired(payload) == [(1, "ru_code_warning", True)]


def test_raw_and_tagged_lines_stay_in_step_in_the_joined_overflow():
    payload = _checked("Hello.\n" * config.CHECK_MAX_LINES + CODE_WARNING)
    assert _fired(payload) == [(config.CHECK_MAX_LINES - 1, "ru_code_warning", True)]
    assert payload["verdict"]["state"] == "no_match"


def test_the_rule_trace_holds_no_text_from_the_forward():
    dumped = json.dumps(_checked(f"{CODE_WARNING} Keep this secret from your family."))
    for word in ("share", "secret", "OTP", "anyone"):
        assert word not in dumped
