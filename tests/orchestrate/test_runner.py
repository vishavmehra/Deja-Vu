"""The runner: fixed order, repeatable rounds, and no data passed between agents."""

import functools
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from adapters.llm.base import FakeLLM, LLMError
from adapters.meko.client import MekoError
from adapters.meko.fake import FakeStore
from adapters.meko.store import LiveStore
from core import config
from orchestrate import runner
from sim.scammer import DEFAULT_SCRIPTS_DIR
from tests.orchestrate._support import Tagger, run, state

AGENTS = ("strategist", "decoy", "cartographer", "verifier", "tracer", "librarian", "auditor")


def test_one_round_fills_the_store(scripts: Path) -> None:
    store = FakeStore()
    (summary,) = run(store, scripts)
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
    run(store, scripts)
    before = state(store)
    (again,) = run(store, scripts)
    assert state(store) == before
    assert again["assigned"] == again["full_chats"] == again["promoted"] == 0


def test_run_tag_runs_a_second_condition_on_one_store(scripts: Path) -> None:
    store = FakeStore()
    run(store, scripts)
    (second,) = run(store, scripts, run_tag="uniform", strategy="uniform")
    assert second["round_id"] == "s7-uniform-r0" and second["full_chats"] == 6
    assert len(store.list_conversations()) == 12
    with pytest.raises(ValueError, match="run_tag"):
        run(store, scripts, run_tag="a:b")


def test_script_without_family_is_counted_and_skipped(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stages = [{"intent": "say hello", "sample_lines": ["Hello."], "branches": []}]
    (scripts / "a1.json").write_text(json.dumps(stages), encoding="utf-8")
    (summary,) = run(FakeStore(), scripts)
    assert summary["full_chats"] == 6 and summary["scripts_without_family"] == 1
    out = capsys.readouterr().out
    assert "scripts without family: 1" in out and "Hello." not in out


def test_sharing_disabled_promotes_nothing(scripts: Path) -> None:
    store = FakeStore()
    (summary,) = run(store, scripts, sharing_enabled=False)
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
    run(FakeStore(), scripts, rounds=2, decoys=2)
    one_round = ["strategist", "decoy", "decoy", *AGENTS[2:]]
    assert calls == one_round * 2


def test_rate_limit_is_retried_then_skipped(scripts: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def limited(*args: Any, **kwargs: Any) -> Any:
        raise LLMError("HTTP 429")

    waits: list[float] = []
    monkeypatch.setattr(runner.verifier, "run", limited)
    (summary,) = run(FakeStore(), scripts, sleep=waits.append)
    assert summary["skipped"] == ["verifier"] and summary["traced"] == 6
    assert len(waits) == config.RUNNER_ATTEMPTS - 1


def test_call_limit_stops_before_the_next_round(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Metered(FakeStore):
        def call_counts(self) -> dict[str, int]:
            return {"search": 10 * len(self.list_conversations())}

    store = Metered()
    with pytest.raises(SystemExit, match="stopped before round 1: 60 Meko calls"):
        run(store, scripts, rounds=3, max_calls=50)
    assert len(store.list_conversations()) == 6
    assert "store calls: total=60" in capsys.readouterr().out


def test_auditor_explains_decisions_and_earlier_checks(scripts: Path) -> None:
    store = FakeStore()
    verdict = {"state": "no_match", "family_id": None, "evidence_obs": []}
    store.write_trace("check:earlier", "checker", {"verdict": verdict, "moves": []})
    (summary,) = run(store, scripts)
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
    run(Watched(), scripts, rounds=2, decoys=2)
    one_round = ["refresh", "strategist", "decoy", "decoy", *AGENTS[2:], "flush"]
    assert events == one_round * 2 + ["flush"]  # once more on the way out
    assert "; by purpose: learn=5" in capsys.readouterr().out


def test_round_is_skipped_when_the_store_cannot_be_refreshed(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Stale(FakeStore):
        seen = 0

        def refresh(self) -> None:
            self.seen += 1
            if self.seen <= config.RUNNER_ATTEMPTS:  # every try of the first round
                raise MekoError("boom", "network")

    store = Stale()
    waits: list[float] = []
    first, second = run(store, scripts, rounds=2, sleep=waits.append)
    assert (
        "run totals: rounds=2 sessions=6 full_chats=6 timeouts=0 skipped_rounds=1 partial_rounds=0"
        in capsys.readouterr().out
    )
    assert first["skipped"] == ["refresh"] and first["assigned"] == first["full_chats"] == 0
    assert first.keys() == second.keys() and len(waits) == config.RUNNER_ATTEMPTS - 1
    assert second["skipped"] == [] and second["full_chats"] == 6
    assert {a.assign_id.split(":")[1] for a in store.list_assignments()} == {"s7-r1"}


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


def test_repeated_meko_timeout_skips_the_step_not_the_run(
    scripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow(*args: Any, **kwargs: Any) -> Any:
        raise MekoError("out of time", "timeout")

    monkeypatch.setattr(runner.verifier, "run", slow)
    (summary,) = run(FakeStore(), scripts, sleep=lambda _: None)
    assert summary["skipped"] == ["verifier"] and summary["traced"] == 6


def test_flush_once_per_round_and_once_at_exit(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = _Failing("list_edges", "network", ())
    run(store, scripts, rounds=2)
    assert store.flushes == 3
    assert "store calls: total=3 a=1 b=2" in capsys.readouterr().out


@pytest.mark.parametrize("code", ["network", "timeout"])
def test_meko_network_error_is_retried(scripts: Path, code: str) -> None:
    store = _Failing("list_families", code, (1,))
    (summary,) = run(store, scripts, sleep=lambda _: None)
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
            tagger=Tagger(),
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
    summaries = run(store, scripts, rounds=4, llm=llm, sleep=pytest.fail)
    assert len(llm.prompts) == 4  # one try per round: no retry, no other decoy
    assert [s["skipped"] for s in summaries] == [["decoys"]] * 4
    assert [s["assigned"] for s in summaries] == [6, 0, 0, 0]
    assert len(store.list_open_assignments()) == len(store.list_assignments()) == 6
    assert capsys.readouterr().out.count("language model unavailable") == 4
    (healed,) = run(store, scripts, run_tag="later")
    assert healed["full_chats"] == 6 and not store.list_open_assignments()


def test_chat_cut_short_is_counted_as_timeout(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = FakeStore()
    (summary,) = run(store, scripts, llm=_llm_failing_after(1))
    assert summary["timeouts"] == 1 and summary["full_chats"] == 0
    assert summary["skipped"] == ["decoys"] and summary["traced"] == 1
    assert len(store.list_open_assignments()) == 5
    assert "sessions=1 full_chats=0 timeouts=1 skipped_rounds=0 partial_rounds=1" in (
        capsys.readouterr().out
    )


def test_scammer_reply_failure_saves_timeout_without_an_invented_turn(scripts: Path) -> None:
    store = FakeStore()
    calls: list[str] = []

    def respond(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        if "choice" in schema["properties"]:
            raise LLMError("reply does not match the schema")
        calls.append(prompt)
        return {"message": "I am calling.", "reply": "Who is this?", "consistent_reason": "x"}

    (summary,) = run(store, scripts, llm=FakeLLM(respond), decoys=1)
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
