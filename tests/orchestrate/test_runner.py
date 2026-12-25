"""The runner: fixed order, repeatable rounds, and no data passed between agents."""

import functools
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from adapters.llm.base import FakeLLM, LLMError
from adapters.meko.client import MekoError
from adapters.meko.fake import FakeStore
from adapters.meko.store import LiveStore
from orchestrate import runner
from sim.scammer import DEFAULT_SCRIPTS_DIR

NOW = "2026-12-24T10:00:00+00:00"
AGENTS = ("strategist", "decoy", "cartographer", "verifier", "tracer", "librarian", "auditor")
LINES = {
    "authority": "I am calling from the department.",
    "threat": "A case will be filed today.",
}


class _Tagger:
    def tag_many(self, texts: Sequence[str]) -> list[dict[str, float]]:
        return [{"mv_threat" if "case" in t else "mv_authority": 0.9} for t in texts]


@pytest.fixture
def scripts(tmp_path: Path) -> Path:
    stages = [
        {
            "intent": name,
            "sample_lines": [line],
            "branches": [{"if_the_person": "replies", "go_to": go_to}],
        }
        for (name, line), go_to in zip(LINES.items(), (2, "END"), strict=True)
    ]
    for name in ("digital_arrest", "digital_arrest_2"):
        (tmp_path / f"{name}.json").write_text(json.dumps(stages), encoding="utf-8")
    return tmp_path


def _run(store: FakeStore, scripts: Path, **kwargs: Any) -> list[dict[str, Any]]:
    options = {
        "rounds": 1,
        "seed": 7,
        "scripts_dir": scripts,
        "clock": lambda: NOW,
        "salt": "test-salt",
        "tagger": _Tagger(),
    }
    return runner.run_rounds(store, **options | kwargs)


def _state(store: FakeStore) -> tuple[Any, ...]:
    return (
        store.list_conversations(),
        store.list_edges(),
        store.list_assignments(),
        store.list_observations(include_superseded=True),
        store.list_graph_versions(),
    )


def test_one_round_fills_the_store(scripts: Path) -> None:
    store = FakeStore()
    (summary,) = _run(store, scripts)
    assert summary["full_chats"] == 6 and summary["skipped"] == []
    assert len(store.list_conversations()) == 6
    assert len(store.list_assignments()) == 6 and not store.list_open_assignments()
    assert sum(e.count for e in store.list_edges()) == 6
    ids = {s.scammer_id for s in store.list_conversations()}
    assert len(ids) == 6  # one fresh identity per session (balance.md section 7.8)
    assert all(i.startswith("sim_") and "digital" not in i for i in ids)
    assert store.list_observations(status="shared")


def test_same_round_twice_creates_no_duplicates(scripts: Path) -> None:
    store = FakeStore()
    _run(store, scripts)
    before = _state(store)
    (again,) = _run(store, scripts)
    assert _state(store) == before
    assert again["assigned"] == again["full_chats"] == again["promoted"] == 0


def test_run_tag_runs_a_second_condition_on_one_store(scripts: Path) -> None:
    store = FakeStore()
    _run(store, scripts)
    (second,) = _run(store, scripts, run_tag="uniform", strategy="uniform")
    assert second["round_id"] == "s7-uniform-r0" and second["full_chats"] == 6
    assert len(store.list_conversations()) == 12
    with pytest.raises(ValueError, match="run_tag"):
        _run(store, scripts, run_tag="a:b")


def test_script_without_family_is_counted_and_skipped(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stages = [{"intent": "say hello", "sample_lines": ["Hello."], "branches": []}]
    (scripts / "a1.json").write_text(json.dumps(stages), encoding="utf-8")
    (summary,) = _run(FakeStore(), scripts)
    assert summary["full_chats"] == 6 and summary["scripts_without_family"] == 1
    out = capsys.readouterr().out
    assert "scripts without family: 1" in out and "Hello." not in out


def test_sharing_disabled_promotes_nothing(scripts: Path) -> None:
    store = FakeStore()
    (summary,) = _run(store, scripts, sharing_enabled=False)
    assert summary["promoted"] == 0
    assert store.list_observations() and not store.list_observations(status="shared")


def test_no_return_value_reaches_another_agent(
    scripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    returned: list[Any] = []

    def spy(name: str, real: Any) -> Any:
        def run(*args: Any, **kwargs: Any) -> Any:
            for value in [*args, *kwargs.values()]:
                assert not any(value is r or (isinstance(r, str) and value == r) for r in returned)
            calls.append(name)
            result = real(*args, **kwargs)
            returned.append(result)
            return result

        return run

    for name in AGENTS:
        module = getattr(runner, name)
        monkeypatch.setattr(module, "run", spy(name, module.run))
    _run(FakeStore(), scripts, rounds=2, decoys=2)
    one_round = ["strategist", "decoy", "decoy", *AGENTS[2:]]
    assert calls == one_round * 2


def test_rate_limit_is_retried_then_skipped(scripts: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def limited(*args: Any, **kwargs: Any) -> Any:
        raise LLMError("HTTP 429")

    waits: list[float] = []
    monkeypatch.setattr(runner.verifier, "run", limited)
    (summary,) = _run(FakeStore(), scripts, sleep=waits.append)
    assert summary["skipped"] == ["verifier"] and summary["traced"] == 6
    assert len(waits) == runner.ATTEMPTS - 1


def test_call_limit_stops_before_the_next_round(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Metered(FakeStore):
        def call_counts(self) -> dict[str, int]:
            return {"search": 10 * len(self.list_conversations())}

    store = Metered()
    with pytest.raises(SystemExit, match="stopped before round 1: 60 Meko calls"):
        _run(store, scripts, rounds=3, max_calls=50)
    assert len(store.list_conversations()) == 6
    assert "store calls: total=60" in capsys.readouterr().out


def test_auditor_explains_decisions_and_earlier_checks(scripts: Path) -> None:
    store = FakeStore()
    verdict = {"state": "no_match", "family_id": None, "evidence_obs": []}
    store.write_trace("check:earlier", "checker", {"verdict": verdict, "moves": []})
    (summary,) = _run(store, scripts)
    assert store.read_trace("auditor:explain:check:earlier").payload["kind"] == "check"
    assert summary["explained"] > 1  # the round's own promotions too


def test_store_is_refreshed_once_a_round_and_counted_as_learning(
    scripts: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    events: list[str] = []

    class Watched(FakeStore):
        learning = False

        def refresh(self) -> None:
            events.append("refresh")

        def flush(self) -> None:
            assert self.learning
            events.append("flush")

        @contextmanager
        def purpose(self, name: str) -> Iterator[None]:
            assert name == "learn"
            self.learning = True
            yield
            self.learning = False

        def purpose_counts(self) -> dict[str, dict[str, int]]:
            return {"learn": {"search": 2, "add": 3}}

    def spy(name: str, real: Any) -> Any:
        def run(store: Watched, *args: Any, **kwargs: Any) -> Any:
            assert store.learning
            events.append(name)
            return real(store, *args, **kwargs)

        return run

    for name in AGENTS:
        module = getattr(runner, name)
        monkeypatch.setattr(module, "run", spy(name, module.run))
    _run(Watched(), scripts, rounds=2, decoys=2)
    one_round = ["refresh", "strategist", "decoy", "decoy", *AGENTS[2:], "flush"]
    assert events == one_round * 2 + ["flush"]  # once more on the way out
    assert "; by purpose: learn=5" in capsys.readouterr().out


def test_round_is_skipped_when_the_store_cannot_be_refreshed(scripts: Path) -> None:
    class Stale(FakeStore):
        seen = 0

        def refresh(self) -> None:
            self.seen += 1
            if self.seen <= runner.ATTEMPTS:  # every try of the first round
                raise MekoError("boom", "network")

    store = Stale()
    waits: list[float] = []
    first, second = _run(store, scripts, rounds=2, sleep=waits.append)
    assert first["skipped"] == ["refresh"] and first["assigned"] == first["full_chats"] == 0
    assert first.keys() == second.keys() and len(waits) == runner.ATTEMPTS - 1
    assert second["skipped"] == [] and second["full_chats"] == 6
    assert {a.assign_id.split(":")[1] for a in store.list_assignments()} == {"s7-r1"}


def _mark_as_samples(scripts: Path, names: tuple[str, ...]) -> None:
    for name in names:
        (scripts / f"{name}.json").rename(scripts / f"sample_{name}.json")


def test_sample_sessions_carry_the_tag_in_every_stored_id(scripts: Path) -> None:
    _mark_as_samples(scripts, ("digital_arrest", "digital_arrest_2"))
    store = FakeStore()
    (summary,) = _run(store, scripts)
    assert summary["round_id"] == "s7-sample-r0"
    for session in store.list_conversations():
        for stored in (session.session_id, session.assign_id, session.scammer_id):
            assert "s7-sample-r0" in stored
    (tagged,) = _run(store, scripts, run_tag="again")  # sample on sample is allowed
    assert tagged["round_id"] == "s7-sample-again-r0"


def test_mixed_script_folder_is_refused(scripts: Path) -> None:
    _mark_as_samples(scripts, ("digital_arrest",))
    store = FakeStore()
    with pytest.raises(SystemExit, match="mixes sample and non-sample"):
        _run(store, scripts)
    assert not store.list_assignments()


@pytest.mark.parametrize(("first", "found"), [("hidden", "hidden-script"), ("sample", "sample")])
def test_one_store_never_holds_both_kinds(scripts: Path, first: str, found: str) -> None:
    names = ("digital_arrest", "digital_arrest_2")
    if first == "sample":
        _mark_as_samples(scripts, names)
    store = FakeStore()
    _run(store, scripts)
    if first == "sample":
        for name in names:
            (scripts / f"sample_{name}.json").rename(scripts / f"{name}.json")
    else:
        _mark_as_samples(scripts, names)
    before = _state(store)
    with pytest.raises(SystemExit, match=f"already holds {found} sessions"):
        _run(store, scripts, run_tag="other")
    assert _state(store) == before


def test_sample_tag_is_reserved(scripts: Path) -> None:
    with pytest.raises(ValueError, match="kept for sample scripts"):
        _run(FakeStore(), scripts, run_tag="sample-x")


def test_scripts_dir_flag_reaches_the_loader(
    scripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(runner, "get_store", FakeStore)
    monkeypatch.setattr(runner, "run_rounds", lambda store, **kw: seen.append(kw["scripts_dir"]))
    runner.main(["--rounds", "1", "--offline"])
    runner.main(["--rounds", "1", "--offline", "--scripts-dir", str(scripts)])
    assert seen == [DEFAULT_SCRIPTS_DIR, str(scripts)]


class _Failing(FakeStore):
    """Raises on the chosen calls of one method, counting from 1."""

    def __init__(self, method: str, code: str, calls: tuple[int, ...]) -> None:
        super().__init__()
        self.seen = self.flushes = 0
        real = getattr(self, method)

        def flaky(*args: Any, **kwargs: Any) -> Any:
            self.seen += 1
            if self.seen in calls:
                raise MekoError("boom", code)
            return real(*args, **kwargs)

        setattr(self, method, flaky)

    def flush(self) -> None:
        self.flushes += 1

    def call_counts(self) -> dict[str, int]:
        return {"b": 2, "a": 1}


def test_flush_once_per_round_and_once_at_exit(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = _Failing("list_edges", "network", ())
    _run(store, scripts, rounds=2)
    assert store.flushes == 3
    assert "store calls: total=3 a=1 b=2" in capsys.readouterr().out


def test_meko_network_error_is_retried(scripts: Path) -> None:
    store = _Failing("list_families", "network", (1,))
    (summary,) = _run(store, scripts, sleep=lambda _: None)
    assert summary["skipped"] == [] and summary["traced"] == 6


@pytest.mark.parametrize("code", ["free_tier_limit_reached", "403", "401"])
def test_refusal_stops_the_run_with_one_line(
    scripts: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], code: str
) -> None:
    store = _Failing("save_conversation", code, (2,))
    monkeypatch.setattr(runner, "get_store", lambda: store)
    monkeypatch.setattr(
        runner,
        "run_rounds",
        functools.partial(
            runner.run_rounds,
            scripts_dir=scripts,
            salt="test-salt",
            tagger=_Tagger(),
            sleep=pytest.fail,
        ),
    )
    with pytest.raises(SystemExit) as stopped:
        runner.main(["--rounds", "3", "--offline"])
    assert stopped.value.code == f"stopped: Meko refused further calls (limit or access: {code})"
    assert store.seen == 2 and store.flushes == 1  # not retried; flushed on the way out
    assert "store calls: total=3" in capsys.readouterr().out


def _llm_failing_after(good_calls: int) -> FakeLLM:
    calls: list[str] = []

    def respond(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        calls.append(prompt)
        if len(calls) > good_calls:
            raise LLMError("HTTP 429")
        return {"message": "I am calling from the department."}

    return FakeLLM(respond)


def test_limited_model_ends_the_chat_phase_without_a_backlog(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = FakeStore()
    llm = _llm_failing_after(0)
    summaries = _run(store, scripts, rounds=4, llm=llm, sleep=pytest.fail)
    assert len(llm.prompts) == 4  # one try per round: no retry, no other decoy
    assert [s["skipped"] for s in summaries] == [["decoys"]] * 4
    assert [s["assigned"] for s in summaries] == [6, 0, 0, 0]
    assert len(store.list_open_assignments()) == len(store.list_assignments()) == 6
    assert capsys.readouterr().out.count("language model unavailable") == 4
    (healed,) = _run(store, scripts, run_tag="later")
    assert healed["full_chats"] == 6 and not store.list_open_assignments()


def test_chat_cut_short_is_counted_as_timeout(scripts: Path) -> None:
    store = FakeStore()
    (summary,) = _run(store, scripts, llm=_llm_failing_after(1))
    assert summary["timeouts"] == 1 and summary["full_chats"] == 0
    assert summary["skipped"] == ["decoys"] and summary["traced"] == 1
    assert len(store.list_open_assignments()) == 5


def test_scammer_reply_failure_saves_timeout_without_an_invented_turn(scripts: Path) -> None:
    store = FakeStore()
    calls: list[str] = []

    def respond(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        if "choice" in schema["properties"]:
            raise LLMError("reply does not match the schema")
        calls.append(prompt)
        return {"message": "I am calling.", "reply": "Who is this?", "consistent_reason": "x"}

    (summary,) = _run(store, scripts, llm=FakeLLM(respond), decoys=1)
    (session,) = store.list_conversations()
    assert summary["timeouts"] == 1 and session.ended == "timeout"
    assert [t.speaker for t in session.turns] == ["scammer", "target"]


@pytest.mark.parametrize(
    ("flags", "what"), [([], "the fake language model"), (["--offline"], "offline mode")]
)
def test_canned_replies_are_refused_on_the_live_store(
    monkeypatch: pytest.MonkeyPatch, flags: list[str], what: str
) -> None:
    untouchable = LiveStore.__new__(LiveStore)  # no state: any store call would fail
    monkeypatch.setattr(runner, "get_store", lambda: untouchable)
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    with pytest.raises(SystemExit) as stopped:
        runner.main(["--rounds", "1", *flags])
    assert stopped.value.code == f"refused: {what} may not be used with the live store"
