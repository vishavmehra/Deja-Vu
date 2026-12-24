"""The runner: fixed order, repeatable rounds, and no data passed between agents."""

import functools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from adapters.llm.base import FakeLLM, LLMError
from adapters.meko.client import MekoError
from adapters.meko.fake import FakeStore
from adapters.meko.store import LiveStore
from orchestrate import runner

NOW = "2026-12-24T10:00:00+00:00"
AGENTS = ("strategist", "decoy", "cartographer", "verifier", "tracer", "librarian")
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
    one_round = ["strategist", "decoy", "decoy", "cartographer", "verifier", "tracer", "librarian"]
    assert calls == one_round * 2


def test_rate_limit_is_retried_then_skipped(scripts: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def limited(*args: Any, **kwargs: Any) -> Any:
        raise LLMError("HTTP 429")

    waits: list[float] = []
    monkeypatch.setattr(runner.verifier, "run", limited)
    (summary,) = _run(FakeStore(), scripts, sleep=waits.append)
    assert summary["skipped"] == ["verifier"] and summary["traced"] == 6
    assert len(waits) == runner.ATTEMPTS - 1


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
