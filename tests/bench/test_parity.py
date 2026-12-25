"""Docs-parity tests of the harness: guards, replay, hard negatives, logs and wording."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from bench import (
    dryrun,
    experiments,
    goldcheck,
    latency,
    manifest,
    readme_tables,
    realeval,
    report,
    run,
    transcripts,
)
from bench.experiments import make_row
from bench.metrics import EvalTurn, Item
from core import config
from core.types import SCHEMA_VERSION, Observation, Session, Turn
from tests.bench.helpers import _bench, _conversation, _scripts, _Tagger


def _session(session_id: str, assign_id: str | None, moves: list[str]) -> Session:
    return Session(
        schema_version=SCHEMA_VERSION,
        session_id=session_id,
        family_hint="fam_digital_arrest",
        decoy_id="decoy_01",
        response_class="rc_comply",
        propensity=1.0,
        turns=[Turn("scammer", "", "en", {m: 0.9}) for m in moves],
        ended="timeout",
        source="simulated",
        scammer_id=f"sim_{assign_id}",
        assign_id=assign_id,
    )


def _shared(obs_id: str, session_id: str, status: str = "shared") -> Observation:
    payload = {"from": "mv_threat", "to": "mv_payment", "given": "rc_comply"}
    return Observation(
        SCHEMA_VERSION, obs_id, "fam_digital_arrest", "transition", payload, "decoy_01",
        session_id, status,
    )  # fmt: skip


def test_shared_count_is_the_number_of_chats_not_of_observations() -> None:
    repeating = _session("a", "as:s7-r0:decoy_01", ["mv_threat", "mv_payment"] * 15)
    once = _session("b", "as:s7-r0:decoy_02", ["mv_threat", "mv_payment"])
    observations = [_shared(f"a{i}:shared", "a") for i in range(15)]
    observations.append(_shared("b0:shared", "b"))

    def count(obs: list[Observation]) -> int:
        rows = experiments.to_rows(experiments.shared_counts([repeating, once], obs))["edge"]
        return next(r["shared_count"] for r in rows if r["from_move"] == "mv_threat")

    assert count(observations) == 2
    # retracted: chat b's only observation is quarantined, so it backs nothing
    assert count([*observations[:-1], _shared("b0:quarantined", "b", "quarantined")]) == 1


@pytest.mark.parametrize("name", ["real", "outsider", "latency"])
def test_a_store_once_filled_from_sample_scripts_is_refused(tmp_path: Path, name: str) -> None:
    _scripts(tmp_path)
    store = FakeStore()
    session = _session("x", "as:s7-sample-shared_on-r0:decoy_01", ["mv_threat"])
    store.save_conversation(session, "decoy_01")
    with pytest.raises(SystemExit, match="sample scripts"):
        run.run_benchmark(
            lambda c: store, seed=7, quick=True, conditions=[name], tagger=_Tagger(),
            scripts_dir=tmp_path / "scripts", out_dir=tmp_path / "out",
        )  # fmt: skip
    assert not store.list_benchmark_rows()


def test_sample_ids_and_flag() -> None:
    clean = _session("s", "as:s7-r0:decoy_01", [])
    dryrun.refuse_sample_sessions([clean, _session("t", "as:s7-shared_on-r0:decoy_01", [])])
    with pytest.raises(SystemExit):
        dryrun.refuse_sample_sessions([_session("t", "as:s7-sample-r1:decoy_01", [])])
    flagged = type("S", (), {"sample": True, "script_id": "type_a_1"})()
    with pytest.raises(SystemExit):
        dryrun.refuse_sample_scripts([flagged])


def test_quick_replays_stored_sessions_without_model_or_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _scripts(tmp_path)
    _bench(tmp_path, conditions=["shared_on"])
    monkeypatch.setattr(run, "OUT_DIR", tmp_path / "out")
    monkeypatch.delenv("DV_ENV", raising=False)
    for name in ("get_store", "get_llm", "get_tagger", "load_scripts"):
        monkeypatch.setattr(run, name, lambda *a, **k: pytest.fail("not a replay"))
    capsys.readouterr()
    run.main(["--quick", "--seed", "7"])
    assert "replaying stored sessions" in capsys.readouterr().out
    assert (tmp_path / "out" / "replay" / "tables_simulated.md").is_file()
    assert transcripts.stored(tmp_path / "out", ["shared_on"], [8], 20) == []


def test_hard_negatives_come_from_their_own_folder_and_only_real_ones(tmp_path: Path) -> None:
    folder = tmp_path / "negatives"
    folder.mkdir()
    real = json.loads(_conversation("n1", "real")) | {"family": "genuine"}
    synthetic = {"conversation_id": "neg_1", "turns": real["turns"]}
    (folder / "real.jsonl").write_text(json.dumps(real), encoding="utf-8")
    (folder / "seed.jsonl").write_text(json.dumps(synthetic), encoding="utf-8")
    found = realeval.hard_negatives(tmp_path / "gold")
    assert [r["item_id"] for r in found] == ["n1"] and found[0]["hard_negative"]
    assert "negatives" in manifest.split_hashes(tmp_path / "gold")


def test_no_false_alarms_is_never_written_as_zero_percent() -> None:
    row = make_row("t", 7, "move_model", "false_alarm_rate", 0, 300, 0, 0.01, source="real")
    text = report.table([row])
    assert "0 of 300" in text and "| 0.000 |" not in text
    assert "covers only the kinds" in text


def test_the_raw_llm_wording_is_used_when_our_model_loses() -> None:
    rows = [
        make_row("t", 7, "move_model;train=simulated", "next_top1", 5 / 12, 12, source="real"),
        make_row("t", 7, "baseline_raw_llm;train=x", "next_top1", 7 / 12, 12, source="real"),
    ]
    text = report.table(rows)
    assert "(7 of 12 against 5 of 12)" in text and "not an accuracy win" in text
    assert "7 of 12" in readme_tables.readme_tables(rows, "real")


def test_simulated_tables_carry_the_labels_and_the_truth_note(tmp_path: Path) -> None:
    _scripts(tmp_path)
    _bench(tmp_path, conditions=["shared_on", "shared_off", "uniform"])
    out = tmp_path / "out"
    text = (out / "readme_tables_simulated.md").read_text(encoding="utf-8")
    assert report.TRUTH_NOTE in text and "not exact" in text
    assert "cost per lookup (simulated, self-authored)" in text
    assert "Pooled transcripts (baseline)" in text and "Difference: ON minus OFF" in text
    assert "median / p95" in text and "tokeniser" in text
    svg = (out / "next_top1_simulated.svg").read_text(encoding="utf-8")
    assert "seed 7, n=" in svg


def test_each_test_run_says_what_changed_and_which_tables(tmp_path: Path) -> None:
    args = (tmp_path, "r", tmp_path / "gold", "milestone")
    manifest.log_test_run(*args, tables=["R1"], model="a")
    manifest.log_test_run(*args, tables=["R1", "R3"], model="a")
    assert manifest.log_test_run(*args, model="b") == 3
    entries = (tmp_path / "test_runs.log").read_text(encoding="utf-8").split("\n\n")
    assert "Changed since last test run: first logged test run" in entries[0]
    assert "Tables filled: R1 R3   Changed since last test run: nothing" in entries[1]
    assert "Changed since last test run: model" in entries[2]


def test_every_timed_check_runs_as_a_check_with_a_deadline_and_a_fresh_read() -> None:
    class Watched(FakeStore):
        def __init__(self) -> None:
            super().__init__()
            self.now, self.seen = None, []

        @contextmanager
        def purpose(self, name: str) -> Iterator[None]:
            self.now = name
            try:
                yield
            finally:
                self.now = None

        @contextmanager
        def deadline(self, seconds: float) -> Iterator[None]:
            self.seen.append(("deadline", self.now))
            yield

        def refresh(self) -> None:
            self.seen.append(("refresh", self.now))

        def write_trace(self, *args: object) -> None:
            self.seen.append(("trace", self.now))
            super().write_trace(*args)

    store = Watched()
    item = Item("e", "fam_digital_arrest", (EvalTurn("A case.", "mv_threat", frozenset()),))
    rows = latency.latency_rows(store, _Tagger(), [item], run_id="t", seed=7)
    assert {"check_p95_ms", "tag_turn_p95_ms"} <= {r.metric for r in rows}
    for name in ("deadline", "refresh", "trace"):
        calls = [purpose for seen, purpose in store.seen if seen == name]
        assert len(calls) >= config.BENCH_CHECK_RUNS and set(calls) == {"check"}


def test_the_redaction_scan_covers_the_real_hard_negatives(tmp_path: Path) -> None:
    (tmp_path / "gold").mkdir()
    (tmp_path / "negatives").mkdir()
    (tmp_path / "gold" / "train.jsonl").write_text(_conversation("g1", "real"), encoding="utf-8")
    leak = {"item_id": "n1", "source": "real", "turns": [{"text": "Pay abc@okaxis today."}]}
    (tmp_path / "negatives" / "real.jsonl").write_text(json.dumps(leak), encoding="utf-8")
    row = goldcheck.gold_rows("t", 7, tmp_path / "gold")[0]
    assert (row.metric, row.value, row.n) == ("redaction_misses", 1, 3)
