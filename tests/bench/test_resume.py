"""Resume and quota ledger, offline on the test fake store. No figure here is a result."""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from adapters.meko.store import LiveStore
from bench import dryrun, resume, run
from core import config
from orchestrate.runner import run_rounds
from tests.adapters.test_live_store import make, server, session  # noqa: F401
from tests.bench.helpers import NOW, _model, _scripts, _Tagger


class _Stop(Exception):
    pass


def _cell(tmp_path: Path, store: FakeStore, **options: object) -> list:
    """A 6 decoy x 6 round shared_on cell, offline."""
    settings: dict = {
        "seed": 7,
        "conditions": ["shared_on"],
        "max_sessions": 108,
        "llm": None,
        "tagger": _Tagger(),
        "scripts_dir": tmp_path / "scripts",
        "gold_dir": tmp_path / "gold",
        "out_dir": tmp_path / "out",
        "progress_dir": tmp_path / "progress",
        "run_id": "t",
        "negatives_path": tmp_path / "neg.jsonl",
        "clock": lambda: NOW,
        "salt": "test-salt",
    }
    return run.run_benchmark(lambda c: store, **settings | options)


def _stop_at(store: FakeStore, method: str, nth: int) -> None:
    real, seen = getattr(store, method), Counter()

    def call(*args: object, **kwargs: object) -> object:
        seen[method] += 1
        if seen[method] == nth:
            raise _Stop
        return real(*args, **kwargs)

    setattr(store, method, call)


# The third round starts at chat 13: before its first chat, midway through it, and after its
# promotions were made but before the round ended.
@pytest.mark.parametrize(
    ("method", "nth"),
    [("save_conversation", 13), ("save_conversation", 16), ("set_marker", 25)],
    ids=["between-rounds", "mid-round", "after-promotion"],
)
def test_a_resumed_dry_run_matches_an_unbroken_one(
    tmp_path: Path, capsys: pytest.CaptureFixture, method: str, nth: int
) -> None:
    _scripts(tmp_path)
    whole = FakeStore()
    expected = _cell(tmp_path, whole, progress_dir=tmp_path / "whole")

    store = FakeStore()
    _stop_at(store, method, nth)
    with pytest.raises(_Stop):
        _cell(tmp_path, store)
    delattr(store, method)
    progress = tmp_path / "progress" / "progress_shared_on_s7.json"
    assert json.loads(progress.read_text(encoding="utf-8"))["rounds_done"] == 2
    with pytest.raises(RuntimeError, match="not empty"):
        _cell(tmp_path, store)  # without --resume the refusal stands

    chats = Counter(s.session_id for s in store.list_conversations())
    real = store.save_conversation

    def save(session: object, agent_id: str) -> None:
        chats[session.session_id] += 1
        real(session, agent_id)

    store.save_conversation = save
    rows = _cell(tmp_path, store, resume=True)
    assert len(chats) == 36 and set(chats.values()) == {1}
    assert rows == expected
    assert store.list_conversations() == whole.list_conversations()
    assert store.list_observations() == whole.list_observations()
    assert store.list_observations(status="shared")
    assert store.list_benchmark_rows() == []
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith(f"[{dryrun.LABEL}]") for line in lines)
    assert not (tmp_path / "out").exists()


def test_replaying_finished_rounds_writes_nothing(tmp_path: Path) -> None:
    """The plan's assumption (section 4). Resume leaves those rounds out all the same."""
    folder = _scripts(tmp_path)
    store = FakeStore()
    _cell(tmp_path, store)
    before = copy.deepcopy({k: v for k, v in vars(store).items() if k != "last_search"})
    run_rounds(
        store, rounds=6, seed=7, decoys=6, families=["fam_digital_arrest"], tagger=_Tagger(),
        scripts_dir=folder, clock=lambda: NOW, salt="test-salt", run_tag="shared_on",
    )  # fmt: skip
    assert {k: v for k, v in vars(store).items() if k != "last_search"} == before


def test_resume_without_a_progress_file_is_refused(tmp_path: Path) -> None:
    _scripts(tmp_path)
    store = FakeStore()
    _cell(tmp_path, store)
    with pytest.raises(RuntimeError, match="--resume needs"):
        _cell(tmp_path, store, resume=True, progress_dir=tmp_path / "elsewhere")


def test_a_pilot_round_is_extended_not_repeated(tmp_path: Path) -> None:
    _scripts(tmp_path)
    store = FakeStore()
    _cell(tmp_path, store, max_sessions=18, llm=_model())
    _cell(tmp_path, store, resume=True, llm=_model())
    assert len(store.list_conversations()) == 36
    assert [p.name for p in (tmp_path / "out").glob("seed_*")] == ["seed_shared_on_s7_n36.json"]


def test_the_ledger_counts_metered_turns_not_chat_messages(tmp_path: Path) -> None:
    _scripts(tmp_path)
    store, calls = FakeStore(), Counter()
    real = store.save_conversation

    def save(session: object, agent_id: str) -> None:
        calls["conversation_add_message"] += 1
        calls["memory_add"] += 2
        real(session, agent_id)

    store.save_conversation, store.call_counts = save, lambda: dict(calls)
    store.metered_calls = {"turns": "conversation_add_message", "memory_adds": "memory_add"}
    _cell(tmp_path, store, llm=_model(), max_sessions=18)
    ledger = json.loads((tmp_path / "progress" / resume.LEDGER).read_text(encoding="utf-8"))
    assert ledger["cells"]["shared_on_s7"] == {"turns": 6, "memory_adds": 12, "complete": False}
    assert sum(len(s.turns) for s in store.list_conversations()) > 6


def test_a_live_store_that_names_no_metered_calls_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(LiveStore, "metered_calls", raising=False)
    with pytest.raises(SystemExit, match="metered_calls"):
        resume._metered(LiveStore.__new__(LiveStore))  # never connected: no call is made


def _counted(store: FakeStore) -> FakeStore:
    """The fake, counting one turn and two memory adds per saved chat, as a live store would."""
    calls, real = Counter(), store.save_conversation

    def save(chat: object, agent_id: str) -> None:
        calls["conversation_add_message"] += 1
        calls["memory_add"] += 2
        real(chat, agent_id)

    store.save_conversation, store.call_counts = save, lambda: dict(calls)
    store.metered_calls = {"turns": "conversation_add_message", "memory_adds": "memory_add"}
    return store


def test_a_live_run_without_a_namespace_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scripts(tmp_path)
    unset = LiveStore.__new__(LiveStore)  # never connected: any call would fail otherwise
    with pytest.raises(SystemExit, match="DV_RUN_NS is not set"):
        _cell(tmp_path, unset, llm=_model())
    monkeypatch.setattr(run, "get_store", lambda: unset)
    monkeypatch.setattr(run, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run.seeds, "differences", lambda *a: [object()])
    monkeypatch.setattr(run.seeds, "aggregate", lambda *a: [])
    with pytest.raises(SystemExit, match="DV_RUN_NS is not set"):
        run.main(["--seed", "7", "--conditions", "shared_on", "--aggregate"])


def test_resume_refuses_another_namespace(tmp_path: Path) -> None:
    _scripts(tmp_path)
    store = FakeStore()
    store._ns = "cell-a"
    _cell(tmp_path, store, max_sessions=18)
    store._ns = "cell-b"
    with pytest.raises(RuntimeError, match="changed: namespace"):
        _cell(tmp_path, store, resume=True)
    store._ns = "cell-a"
    _cell(tmp_path, store, resume=True)
    assert len(store.list_conversations()) == 36


@pytest.mark.parametrize(("ns", "filled"), [("a", True), ("b", False)])
def test_a_new_cell_is_empty_as_its_own_namespace_sees_the_packs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server,  # noqa: F811
    ns: str,
    filled: bool,
) -> None:
    _scripts(tmp_path)
    for written in (None, "a"):  # the old chats and an earlier cell are already there
        monkeypatch.delenv("DV_RUN_NS", raising=False)
        if written:
            monkeypatch.setenv("DV_RUN_NS", written)
        with make(server) as old:
            old.save_conversation(session(f"s-{written}"), "decoy_01")
    monkeypatch.setenv("DV_RUN_NS", ns)

    def reached(*args: object, **options: object) -> None:
        raise _Stop(options["filled"])

    monkeypatch.setattr(run, "Cell", reached)
    with pytest.raises(RuntimeError if filled else _Stop, match="not empty" if filled else "False"):
        _cell(tmp_path, make(server), llm=_model())


def test_the_first_complete_cell_sets_the_cell_cost(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    store = _counted(FakeStore())
    ledger = tmp_path / "progress" / resume.LEDGER
    _cell(tmp_path, store, llm=_model(), max_sessions=18)  # a pilot is not a measured cell
    assert "measured_cell" not in json.loads(ledger.read_text(encoding="utf-8"))
    assert "chat_messages=" in (out := capsys.readouterr().out) and "metered_turns=6 " in out
    _cell(tmp_path, store, llm=_model(), resume=True)
    saved = json.loads(ledger.read_text(encoding="utf-8"))
    assert saved["measured_cell"] == {"turns": 36, "memory_adds": 72}
    assert "metered_turns=36 " in capsys.readouterr().out  # pilot included
    _cell(tmp_path, store, llm=_model(), resume=True, max_sessions=216)  # an extension
    assert json.loads(ledger.read_text(encoding="utf-8"))["measured_cell"] == saved["measured_cell"]


def test_a_measured_cell_replaces_the_planned_cost(tmp_path: Path) -> None:
    measured = {"turns": 100, "memory_adds": 100}
    need = round(100 * config.BENCH_MEASURED_TURN_FACTOR * config.BENCH_LEDGER_HEADROOM)

    def spent(turns: int) -> None:
        entry = {"turns": turns, "memory_adds": 0, "complete": True}
        data = {"schema_version": 1, "cells": {"old": entry}, "measured_cell": measured}
        (tmp_path / resume.LEDGER).write_text(json.dumps(data), encoding="utf-8")

    spent(config.BENCH_LEDGER_TURN_CAP - need - 1)
    resume.check_ledger(tmp_path)
    spent(config.BENCH_LEDGER_TURN_CAP - need + 1)
    with pytest.raises(SystemExit, match="refused: quota ledger"):
        resume.check_ledger(tmp_path)


@pytest.mark.parametrize(("key", "cap", "cell"), [
    ("turns", config.BENCH_LEDGER_TURN_CAP, config.BENCH_CELL_TURNS),
    ("memory_adds", config.BENCH_LEDGER_MEMORY_ADD_CAP, config.BENCH_CELL_MEMORY_ADDS),
])  # fmt: skip
def test_the_ledger_refuses_a_cell_without_headroom(
    tmp_path: Path, capsys: pytest.CaptureFixture, key: str, cap: int, cell: int
) -> None:
    need = round(cell * config.BENCH_LEDGER_HEADROOM)
    entry = {"turns": 0, "memory_adds": 0, "complete": False}

    def spent(amount: int) -> None:
        data = {"schema_version": 1, "cells": {"old": entry | {key: amount}}}
        (tmp_path / resume.LEDGER).write_text(json.dumps(data), encoding="utf-8")

    spent(cap - need)
    resume.check_ledger(tmp_path)
    assert f"{key}={cap - need}/{cap}" in capsys.readouterr().out
    spent(cap - need + 1)
    with pytest.raises(SystemExit, match="refused: quota ledger"):
        resume.check_ledger(tmp_path)


def _ledger_cells(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "progress" / resume.LEDGER).read_text(encoding="utf-8"))


def test_a_benchmark_cell_never_asks_for_the_learning_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _scripts(tmp_path)
    store, asked, manifest = FakeStore(), Counter(), {}
    store.learning_gaps = lambda datapack=None: asked.update([datapack]) or []
    monkeypatch.setattr(run, "write_manifest", lambda *a, **k: manifest.update(k))
    _cell(tmp_path, store, max_sessions=18)
    assert not asked
    assert manifest["learning_report"] is False
    assert store.read_trace("strategist:s7-shared_on-r0").payload["learning_report"] is False
    progress = tmp_path / "progress" / "progress_shared_on_s7.json"
    assert json.loads(progress.read_text(encoding="utf-8"))["learning_report"] is False

    run_rounds(  # the product default stays on
        store, rounds=1, seed=8, decoys=6,
        families=["fam_digital_arrest"], tagger=_Tagger(), scripts_dir=folder,
        clock=lambda: NOW, salt="test-salt", run_tag="demo",
    )  # fmt: skip
    assert asked


@pytest.mark.parametrize("saved", [True, None], ids=["report-on", "not-recorded"])
def test_resume_refuses_another_learning_report_setting(tmp_path: Path, saved: bool | None) -> None:
    _scripts(tmp_path)
    store = FakeStore()
    _cell(tmp_path, store, max_sessions=18)
    progress = tmp_path / "progress" / "progress_shared_on_s7.json"
    state = json.loads(progress.read_text(encoding="utf-8"))
    del state["learning_report"]
    if saved is not None:
        state["learning_report"] = saved
    progress.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed: learning_report"):
        _cell(tmp_path, store, resume=True)


def test_a_restart_in_a_new_namespace_leaves_the_old_spend_on_record(tmp_path: Path) -> None:
    _scripts(tmp_path)
    old = {"turns": 15, "memory_adds": 75, "complete": True}  # written before the key had one
    (tmp_path / "progress").mkdir()
    data = {"schema_version": 1, "cells": {"shared_on_s7": old}}
    (tmp_path / "progress" / resume.LEDGER).write_text(json.dumps(data), encoding="utf-8")

    pilot = _counted(FakeStore())
    pilot._ns = "a"
    _cell(tmp_path, pilot, llm=_model(), max_sessions=18)
    assert _ledger_cells(tmp_path)["cells"]["shared_on_s7@a"]["complete"] is False

    again = _counted(FakeStore())
    again._ns = "b"
    _cell(tmp_path, again, llm=_model())
    ledger = _ledger_cells(tmp_path)
    assert ledger["cells"] == {
        "shared_on_s7": old,
        "shared_on_s7@a": {"turns": 6, "memory_adds": 12, "complete": False},
        "shared_on_s7@b": {"turns": 36, "memory_adds": 72, "complete": True},
    }
    assert ledger["measured_cell"] == {"turns": 36, "memory_adds": 72}


def test_the_save_at_exit_is_counted_in_the_ledger(tmp_path: Path) -> None:
    class Exiting(FakeStore):
        metered_calls = {"turns": "turn", "memory_adds": "add"}
        spent: Counter = Counter()

        def call_counts(self) -> dict[str, int]:
            return dict(self.spent)

    inner = Exiting()
    cell = resume.Cell(
        resume.CountingStore(inner), tmp_path, "shared_on", 7, resume=False, filled=False,
        rounds=6, decoys=6, quick=False, model=None,
    )  # fmt: skip
    cell.save(complete=True)
    inner.spent.update(turn=2, add=3)  # what the adapter sends while the process exits
    inner.after_exit_save()
    ledger = json.loads((tmp_path / resume.LEDGER).read_text(encoding="utf-8"))
    assert ledger["cells"]["shared_on_s7"] == {"turns": 2, "memory_adds": 3, "complete": True}
