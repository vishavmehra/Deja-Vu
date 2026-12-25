"""Stored means, the calibration split, recomputing every row and stage latency."""

import json
from pathlib import Path

import pytest

from adapters.meko.fake import FakeStore
from bench import latency, replay, report, run, seeds
from bench.experiments import make_row
from bench.metrics import CALIB_PREFIX, EvalTurn, Item, Row
from core import config
from tests.bench.helpers import NOW, _bench, _conversation, _model, _scripts, _Tagger


def _figures(rows: list[Row]) -> list[tuple]:
    return sorted(
        (r.source, r.seed, r.condition, r.metric, r.n)
        + tuple(round(v, 9) for v in (r.value, r.ci_low, r.ci_high))
        for r in rows
    )


def _gold(tmp_path: Path) -> None:
    (tmp_path / "gold").mkdir()
    for split, ids in (("test", ("g1",)), ("calib", ("c1", "c2"))):
        lines = [_conversation(i, "real") for i in ids]
        lines.append(_conversation(f"{split}-n", "real", "genuine"))
        (tmp_path / "gold" / f"{split}.jsonl").write_text("\n".join(lines), encoding="utf-8")
    negative = {
        "negative_id": "neg_bank",
        "label": "bank",
        "conversation_id": "neg_bank_1",
        "lang": "en",
        "turns": [{"speaker": "sender", "text": "Parcel today.", "moves": ["mv_authority"]},
                  {"speaker": "sender", "text": "A case note.", "moves": ["mv_threat"]}],
    }  # fmt: skip
    (tmp_path / "neg.jsonl").write_text(json.dumps(negative), encoding="utf-8")
    (tmp_path / "outsider.jsonl").write_text(_conversation("o1", "simulated"), encoding="utf-8")


def test_every_reported_row_recomputes_from_saved_material(tmp_path: Path) -> None:
    _scripts(tmp_path)
    _gold(tmp_path)
    names = ["shared_on", "shared_off", "uniform", "real", "calib", "outsider", "latency"]
    rows = run.run_seeds(
        lambda c, s, made={}: made.setdefault((tmp_path, c, s), FakeStore()),  # noqa: B006
        seed_list=[7, 8], quick=True, conditions=names, tagger=_Tagger(),
        scripts_dir=tmp_path / "scripts", gold_dir=tmp_path / "gold", out_dir=tmp_path / "out",
        negatives_path=tmp_path / "neg.jsonl", outsider_root=tmp_path, run_id="bench-mean",
        clock=lambda: NOW, salt="test-salt", llm=_model(),
    )  # fmt: skip
    again = replay.rebuild(
        tmp_path / "out",
        names,
        [7, 8],
        "again",
        size=20,
        gold_dir=tmp_path / "gold",
        outsider_root=tmp_path,
    )
    # the test-run count of a later seed is the saved one, so it matches too
    assert _figures(again) == _figures(rows)
    saved = json.loads((tmp_path / "out" / "answers_shared_on_s7.json").read_text("utf-8"))
    assert saved["schema_version"] == 1
    assert saved["answers"]["all"]["guesses"]["baseline_raw_llm"]


def test_calibration_rows_are_labelled_and_kept_apart(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    _gold(tmp_path)
    rows = _bench(tmp_path, conditions=["shared_on", "real", "calib"])
    calib = [r for r in rows if r.condition.startswith(CALIB_PREFIX)]
    named = {(r.condition.split(";")[1], r.metric): r for r in calib}
    assert named["move_model", "detection_rate"].n == 2
    assert named["move_model", "false_alarm_rate"].n == 1  # its own negative, not data/negatives
    out = tmp_path / "out"
    assert CALIB_PREFIX in (out / "calib_split_real.md").read_text(encoding="utf-8")
    assert CALIB_PREFIX not in (out / "tables_real.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        report.table([calib[0], make_row("t", 7, "move_model", "m", 1, 1, source="real")])
    capsys.readouterr()
    empty = _bench(tmp_path, conditions=["calib"], gold_dir=tmp_path / "none", out_dir=out / "e")
    assert empty == [] and "calib split: n=0, not measured" in capsys.readouterr().out


def test_aggregate_stores_the_means_and_their_differences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for condition in ("shared_on", "shared_off"):
        for seed in (7, 8):
            row = make_row("t", seed, condition, "sessions@r01", 10, 10)
            hits = {"r01": {f"s{seed}": [1.0, 2.0, 2]}}
            seeds.save(tmp_path, condition, seed, 10, [row], hits)
    store = FakeStore()
    monkeypatch.setattr(run, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run, "get_store", lambda: store)
    run.main(["--aggregate", "--seeds", "7", "8", "--conditions", "shared_on", "shared_off"])
    stored = store.list_benchmark_rows()
    means = [r for r in stored if r.seed == -1]
    assert means and all("mean of seeds 7,8" in r.condition for r in means)
    assert any(r.condition.startswith("shared_on-minus-shared_off") for r in means)
    assert {r.source for r in stored} == {"simulated"}
    assert {r.seed for r in stored} == {-1, 7, 8}  # the per-seed differences too


def test_latency_reports_each_stage_from_the_traces() -> None:
    item = Item("e", "fam_digital_arrest", (EvalTurn("A case.", "mv_threat", frozenset()),))
    rows = latency.latency_rows(FakeStore(), _Tagger(), [item], run_id="t", seed=7)
    named = {r.metric: r for r in rows}
    for stage in ("tag", "candidates", "counts", "align"):
        assert named[f"stage_{stage}_p95_ms"].n == config.BENCH_CHECK_RUNS
