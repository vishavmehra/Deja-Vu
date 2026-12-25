"""Real gold rows, the gold checks, and the outsider and latency rows."""

import json
from pathlib import Path

import pytest

from bench import goldcheck, report, tagger_eval
from bench.experiments import make_row
from tests.bench.helpers import _bench, _conversation, _scripts, _Tagger
from tools import seed_gold


def test_real_rows_are_separate_and_say_what_trained_them(tmp_path: Path) -> None:
    _scripts(tmp_path)
    gold = tmp_path / "gold"
    gold.mkdir()
    turns = [
        {"speaker": "scammer", "text": "Department here.", "moves": ["mv_authority"]},
        {"speaker": "scammer", "text": "A case exists.", "moves": ["mv_threat"]},
    ]
    item = {"item_id": "g1", "family": "fam_digital_arrest", "source": "real", "turns": turns}
    (gold / "test.jsonl").write_text(json.dumps(item), encoding="utf-8")
    rows = _bench(tmp_path, conditions=["shared_on", "real"])
    real = [r for r in rows if r.source == "real"]
    model = [r for r in real if not r.condition.startswith(("tagger", "gold"))]
    assert model and all("train=simulated" in r.condition and r.n == 1 for r in model)
    assert (tmp_path / "out" / "tables_real.md").is_file()
    assert (
        "simulated"
        not in (tmp_path / "out" / "tables_real.md")
        .read_text(encoding="utf-8")
        .replace("train=simulated", "")
        .split("| --- |")[0]
    )


def test_seed_gold_refuses_the_test_split_outside_bench(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        seed_gold.load_split("test", tmp_path)
    with pytest.raises(PermissionError):
        seed_gold.load_split(".", tmp_path / "data" / "gold" / "test")
    assert seed_gold.load_split("train", tmp_path) == []


def test_tagger_latency_outsider_and_false_alarm(tmp_path: Path) -> None:
    _scripts(tmp_path)
    (tmp_path / "gold").mkdir()
    lines = [_conversation("g1", "real"), _conversation("n1", "real", "genuine")]
    (tmp_path / "gold" / "test.jsonl").write_text("\n".join(lines), encoding="utf-8")
    (tmp_path / "outsider.jsonl").write_text(_conversation("o1", "simulated"), encoding="utf-8")
    negative = {
        "negative_id": "neg_bank",
        "label": "bank",
        "conversation_id": "neg_bank_1",
        "lang": "en",
        "turns": [
            {"speaker": "sender", "text": "Parcel today.", "moves": ["mv_authority"]},
            {"speaker": "sender", "text": "A case note.", "moves": ["mv_threat"]},
        ],
    }
    (tmp_path / "neg.jsonl").write_text(json.dumps(negative), encoding="utf-8")
    rows = _bench(
        tmp_path,
        conditions=["shared_on", "real", "outsider", "latency"],
        outsider_root=tmp_path,
    )
    named = {(r.condition.split(";")[0], r.metric): r for r in rows}
    assert named["tagger", "tagger_macro_f1.en"].source == "real"
    assert named["tagger", "ece.mv_threat"].n == 4
    assert named["move_model", "false_alarm_upper95"].source == "real"
    assert named["outsider_style(self-authored)", "detection_rate"].source == "simulated"
    assert named["latency", "check_p95_ms"].n == 20
    assert named["latency", "tag_turn_p95_ms"].source == "simulated"


def test_tagger_training_source_is_reported_when_exposed() -> None:
    assert tagger_eval.training_source(_Tagger()) == "unrecorded"
    tagger = _Tagger()
    tagger.meta = {"name": "seed", "train_lines": 3}
    assert tagger_eval.training_source(tagger) == "name=seed,train_lines=3"


def test_gold_checks_count_only_and_log_each_test_run(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    gold = tmp_path / "gold"
    gold.mkdir()
    turns = [
        {"speaker": "scammer", "text": "Pay abc@okaxis now.", "moves": ["mv_payment"],
         "moves_a": ["mv_payment"], "moves_b": ["mv_payment"]},
        {"speaker": "scammer", "text": "A case exists.", "moves": ["mv_threat"],
         "moves_a": ["mv_threat"], "moves_b": []},
    ]  # fmt: skip
    items = [
        {"item_id": "g1", "family": "fam_digital_arrest", "source": "real",
         "fidelity": "verbatim", "turns": turns},
        {"item_id": "g2", "family": "other", "source": "real", "fidelity": "reconstruction",
         "turns": turns},
    ]  # fmt: skip
    (gold / "test.jsonl").write_text("\n".join(map(json.dumps, items)), encoding="utf-8")
    genuine = [
        {"speaker": "sender", "text": t, "moves": [m]}
        for t, m in (("Parcel.", "mv_authority"), ("A case note.", "mv_threat"))
    ]
    negative = {"negative_id": "neg_bank", "label": "bank", "conversation_id": "neg_bank_1",
                "lang": "en", "turns": genuine}  # fmt: skip
    (tmp_path / "neg.jsonl").write_text(json.dumps(negative), encoding="utf-8")
    rows = _bench(tmp_path, conditions=["shared_on", "real"])
    named = {(r.condition.split(";")[0], r.metric): r for r in rows if r.source == "real"}
    misses = named["gold", "redaction_misses"]
    assert misses.value == 2 and misses.n == 4
    assert named["annotation", "krippendorff_alpha.mv_payment"].value == 1
    assert named["move_model", "detection_rate"].n == 2  # "other" is a scam too
    assert named["gold", "test_split_runs"].value == 1
    assert ("verbatim_only", "next_top1") in named
    written = (tmp_path / "out" / "test_runs.log").read_text(encoding="utf-8")
    assert "Split hash" in written
    written += (tmp_path / "out" / "readme_tables_real.md").read_text(encoding="utf-8")
    assert "Table R3" in written and "abc@okaxis" not in written + capsys.readouterr().out


def test_alpha_and_small_shares() -> None:
    assert goldcheck.krippendorff_alpha([(True, True), (False, False)]) == 1
    assert goldcheck.krippendorff_alpha([(False, False)]) is None
    # one disagreement in two units: D_o = 1/2, D_e = 2*1*3/(4*3) = 1/2
    assert goldcheck.krippendorff_alpha([(True, False), (False, False)]) == 0
    row = make_row("t", 7, "move_model", "next_top1", 7 / 12, 12, source="real")
    assert "7 of 12" in report.table([row])
