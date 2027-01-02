"""Several seeds, saved transcripts and sources that never mix."""

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from bench import compare, report, run, seeds, transcripts
from bench.experiments import make_row
from core import coverage
from tests.bench.helpers import NOW, _bench, _model, _scripts, _Tagger


def test_mixed_sources_are_refused() -> None:
    row = make_row("t", 7, "c", "m", 0.5, 2)
    mixed = [row, replace(row, source="real")]
    for function in (report.table, report.one_source, lambda r: report.curve_svg(r, "m")):
        with pytest.raises(ValueError):
            function(mixed)


def test_seeds_give_per_seed_rows_and_a_mean(tmp_path: Path) -> None:
    _scripts(tmp_path)
    stores: dict = {}
    rows = run.run_seeds(
        lambda c, s: stores.setdefault((c, s), FakeStore()),
        seed_list=[7, 8],
        quick=True,
        conditions=["shared_on", "shared_off"],
        tagger=_Tagger(),
        scripts_dir=tmp_path / "scripts",
        negatives_path=tmp_path / "none.jsonl",
        out_dir=tmp_path / "out",
        run_id="t",
        clock=lambda: NOW,
        salt="test-salt",
        llm=_model(),
    )
    assert {r.seed for r in rows} == {7, 8, -1}
    named = {(r.condition.split(";")[0], r.metric, r.seed): r for r in rows}
    assert named["shared_on", "sessions@r02", 7].value == 10  # budget split over seeds
    mean, one = named["shared_on", "next_top1@r02", -1], named["shared_on", "next_top1@r02", 7]
    assert mean.n > one.n
    assert ("shared_on-minus-shared_off", "next_top1", -1) in named
    assert (tmp_path / "out" / "next_top1_mean_simulated.svg").is_file()
    assert "<polygon" in (tmp_path / "out" / "next_top1_mean_simulated.svg").read_text("utf-8")


def test_averaging_never_takes_real_rows(tmp_path: Path) -> None:
    real = make_row("t", 7, "shared_on", "next_top1@r01", 0.5, 2, source="real")
    with pytest.raises(ValueError):
        seeds.save(tmp_path, "shared_on", 7, 10, [real], {})
    for seed in (7, 8):
        row = make_row("t", seed, "shared_on", "sessions@r01", 10, 10)
        seeds.save(tmp_path, "shared_on", seed, 10, [row], {"r01": {}})
    assert [r.source for r in seeds.aggregate(tmp_path, ["shared_on"], [7, 8], "t")] == [
        "simulated"
    ]
    path = next(tmp_path.glob("seed_shared_on_s8_*.json"))
    text = path.read_text(encoding="utf-8").replace('"simulated"', '"real"')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        seeds.aggregate(tmp_path, ["shared_on"], [7, 8], "t")


def test_run_is_recorded_and_recomputes_from_saved_transcripts(tmp_path: Path) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path, conditions=["shared_on", "shared_off", "uniform"])
    out = tmp_path / "out"
    manifest = json.loads((out / "manifest_t.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 7 and manifest["config"]["GATE_MATCH"] and manifest["commit"]
    named = {(r.condition, r.metric): r for r in rows}
    for metric in ("next_top1", "missing_mass"):
        assert ("shared_on-minus-uniform", metric) in named
    assert ("shared_on-minus-baseline_ngram", "next_top1") in named
    assert not any(r.metric.startswith("meko_calls") for r in rows)  # the fake counts none
    assert ("shared_on", "context_tokens_per_lookup_p95") in named
    assert ("baseline_raw_llm", "prompt_tokens_per_lookup_p50") in named
    again = transcripts.recompute(next(out.glob("transcripts_shared_on_s7_*.json")))
    scores = [r for r in again if r.metric.startswith(("next_", "missing_mass"))]
    assert scores and all(named["shared_on", r.metric].value == r.value for r in scores)
    text = (out / "readme_tables_simulated.md").read_text(encoding="utf-8")
    assert "Table S1" in text and "Table R1" not in text
    assert "One seed" in (out / "tables_simulated.md").read_text(encoding="utf-8")
    saved = json.loads(next(out.glob("seed_uniform_s7_*.json")).read_text("utf-8"))
    with pytest.raises(RuntimeError, match="another condition"):
        seeds.check_isolation(out, "shared_on", 7, set(saved["session_ids"][:1]))


def test_missing_mass_is_also_stored_per_family(tmp_path: Path) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path)
    named = {(r.condition, r.metric): r for r in rows}
    for condition in ("shared_on", "shared_off"):
        own = named[f"{condition};family=fam_digital_arrest", "missing_mass@r04"]
        assert own.source == "simulated" and own.schema_version == 1
        # one family only, so the two figures cover the same sessions
        assert own.value == named[condition, "missing_mass@r04"].value
    out = tmp_path / "out"
    assert ";family=" not in (out / "missing_mass_simulated.svg").read_text(encoding="utf-8")


def test_a_chat_drawn_twice_counts_as_two_chats(monkeypatch: pytest.MonkeyPatch) -> None:
    """missing_mass counts a transition once per chat, so a resample's copies need own ids."""
    real, draws = coverage.missing_mass, []

    def spy(observations: list, rng: random.Random, n_boot: int = 1) -> tuple:
        draws.append(list(observations))
        return real(observations, rng, n_boot=n_boot)

    monkeypatch.setattr(coverage, "missing_mass", spy)
    groups = [[[["f", "a", "b"], "one", 1.0], [["f", "c", "d"], "two", 1.0]]]
    first = compare.missing_mass_difference(groups, groups, "t", 7, "d")
    assert all(len({s.session_id for s in drawn}) == 2 for drawn in draws)  # two chats drawn
    twice = [drawn for drawn in draws if len({s.transition for s in drawn}) == 1]
    assert twice and all(real(drawn, random.Random(0), n_boot=1)[0] == 0 for drawn in twice)
    assert compare.missing_mass_difference(groups, groups, "t", 7, "d") == first
