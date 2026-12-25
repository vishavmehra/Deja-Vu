"""Harness tests on the fake store, offline, with a tiny invented script in tmp."""

import json
from pathlib import Path

import pytest

from adapters.llm.base import FakeLLM
from agents import decoy
from bench import baselines, dryrun, report, run
from sim import scammer
from tests.bench.helpers import _bench, _model, _scripts, _Tagger


def test_quick_rows_are_complete_and_reproducible(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path)
    assert rows and all(r.source == "simulated" and r.n > 0 for r in rows)
    assert all(r.ci_low <= r.value + 1e-9 and r.value <= r.ci_high + 1e-9 for r in rows)
    named = {(r.condition, r.metric): r for r in rows}
    assert named["shared_on", "sessions@r04"].value == 20
    assert named["shared_on", "next_top1@r04"].n > 0
    assert ("shared_on-minus-shared_off", "next_top3") in named
    assert ("baseline_pooled", "next_top1") in named
    assert named["shared_on", "true_unseen_share@r04"].value == 0
    out = capsys.readouterr().out
    assert "store calls: total=" in out and "real:" not in out
    table = (tmp_path / "out" / "tables_simulated.md").read_text(encoding="utf-8")
    assert report.SIMULATED_LABEL in table and report.TRUTH_NOTE in table
    svg = (tmp_path / "out" / "missing_mass_simulated.svg").read_text(encoding="utf-8")
    assert report.TRUTH_NOTE in svg
    assert _bench(tmp_path) == rows


def test_cap_llm_baseline_and_empty_gold(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path, conditions=["shared_on", "real"], max_sessions=10)
    named = {(r.condition, r.metric): r.value for r in rows}
    assert named["shared_on", "sessions@r02"] == 10
    assert ("baseline_raw_llm", "next_top3") in named
    assert "real: n=0, not measured" in capsys.readouterr().out
    assert all(r.source == "simulated" for r in rows)


@pytest.mark.parametrize("llm", [None, _model("fake")], ids=["offline", "fake"])
def test_no_real_model_is_a_dry_run_that_keeps_nothing(
    tmp_path: Path, capsys, llm: FakeLLM | None
) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path, llm=llm)  # _bench checks that no row was stored
    out = capsys.readouterr().out
    printed = [line for line in out.splitlines() if "metric=" in line]
    assert rows and len(printed) == len(rows)
    assert all(line.startswith(f"[{dryrun.LABEL}]") for line in printed)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("llm", [None, FakeLLM()], ids=["offline", "fake"])
def test_no_real_model_refuses_any_other_store_before_a_call(
    tmp_path: Path, llm: FakeLLM | None
) -> None:
    _scripts(tmp_path)

    class Live:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"store call before the refusal: {name}")

    with pytest.raises(RuntimeError, match="refused"):
        run.run_benchmark(
            lambda c: Live(), seed=7, quick=True, llm=llm, tagger=_Tagger(),
            scripts_dir=tmp_path / "scripts", out_dir=tmp_path / "out",
        )  # fmt: skip


@pytest.mark.parametrize(
    ("flags", "what"),
    [(["--quick"], "offline mode"), (["--offline"], "offline mode"), (["--llm"], "fake")],
)
def test_cli_refuses_a_live_store_without_a_real_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: list[str], what: str
) -> None:
    monkeypatch.setattr(run, "OUT_DIR", tmp_path)  # no stored sessions to replay
    monkeypatch.delenv("DV_ENV", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "fake")  # what --llm would pick up
    monkeypatch.setattr(run, "get_store", lambda: pytest.fail("store opened"))
    with pytest.raises(SystemExit) as stopped:
        run.main(["--seed", "7", "--conditions", "shared_on", *flags])
    line = str(stopped.value.code)  # a message: exit status 1
    assert line.startswith("refused: ") and what in line and "\n" not in line


def test_a_skipped_step_stops_the_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scripts(tmp_path)
    monkeypatch.setattr(run, "run_rounds", lambda *a, **k: [{"skipped": ["verifier"]}])
    with pytest.raises(RuntimeError, match="round 0: verifier"):
        _bench(tmp_path)
    assert not list((tmp_path / "out").glob("seed_*.json"))


def test_the_run_records_the_prompt_ids_the_code_defines(tmp_path: Path) -> None:
    _scripts(tmp_path)
    _bench(tmp_path)
    manifest = json.loads((tmp_path / "out" / "manifest_t.json").read_text(encoding="utf-8"))
    expected = {decoy.PROMPT_ID, scammer.MESSAGE_PROMPT_ID, scammer.BRANCH_PROMPT_ID}
    assert expected | {baselines.RAW_PROMPT_ID} == set(manifest["prompts"])


def test_bench_never_names_the_hidden_script_folder() -> None:
    root = Path(run.__file__).parent
    named = [
        p.name
        for p in root.glob("*.py")
        if any(x in p.read_text(encoding="utf-8") for x in ("sim/scripts", "sim.scripts"))
    ]
    assert named == []


def test_sample_scripts_never_produce_a_number(tmp_path: Path) -> None:
    folder = _scripts(tmp_path)
    (folder / "police_b.json").rename(folder / "sample_police_b.json")  # one is enough
    with pytest.raises(SystemExit, match="sample scripts"):
        _bench(tmp_path)
    assert not list((tmp_path / "out").glob("seed_*.json"))
    assert not list((tmp_path / "out").glob("tables_*"))
