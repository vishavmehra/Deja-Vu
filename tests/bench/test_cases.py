"""Offline evaluation on reconstructed cases: small hand-made sets with known answers."""

import json
from dataclasses import replace

import pytest

from bench import cases, cases_data, cases_report
from bench.cases_data import Case


def _case(cid: str, chain: list, family: str = "fam_digital_arrest", **kw: object) -> Case:
    """A case from a list of steps; a step is a move name or a tuple of move names."""
    steps = tuple({f"mv_{m}": "high" for m in ((s,) if isinstance(s, str) else s)} for s in chain)
    return Case(
        cid, family, **{"publisher": "p", "url": cid, "city": "", "date": ""} | kw, steps=steps
    )


DA = ["authority", "threat", "payment"]
INV = ["reward", "rapport", "payment"]


def _set() -> list[Case]:
    return [_case(f"d{i}", DA) for i in range(4)] + [
        _case(f"i{i}", INV, "fam_investment") for i in range(4)
    ]


def test_leave_one_out_never_trains_on_the_held_out_case(monkeypatch) -> None:
    seen = []
    real = cases.train
    monkeypatch.setattr(cases, "train", lambda cs: seen.append({c.case_id for c in cs}) or real(cs))
    data = _set()
    cases.evaluate(data, cases.singletons(data))
    assert seen == [{c.case_id for c in data} - {c.case_id} for c in data]


def test_a_grouped_pair_is_held_out_together(monkeypatch) -> None:
    data = [*_set(), _case("x", DA, url="d0")]
    groups = cases_data.groups(data)
    assert sorted(map(sorted, (g for g in groups if len(g) > 1))) == [["d0", "x"]]
    seen = []
    real = cases.train
    monkeypatch.setattr(cases, "train", lambda cs: seen.append({c.case_id for c in cs}) or real(cs))
    cases.evaluate(data, groups)
    assert all(("d0" in ids) == ("x" in ids) for ids in seen)


def test_near_duplicates_need_city_date_and_moves() -> None:
    near = {"city": "Lucknow", "date": "2026-09-03"}
    later = {"city": "lucknow", "date": "2026-09-11"}
    far = {"city": "Lucknow", "date": "2026-03"}
    data = [_case("a", DA, **near), _case("b", DA, **later), _case("c", DA, **far)]
    data.append(_case("e", ["install", "urgency"], **near))
    assert sorted(map(sorted, cases_data.groups(data))) == [["a", "b"], ["c"], ["e"]]


def test_model_and_baselines_score_the_same_items_and_learn_the_script() -> None:
    data = _set()
    items = cases.evaluate(data, cases.singletons(data))
    assert len(items) == 16  # 8 cases, 2 prefixes each
    assert all(set(i.ranked) == {"model", "table", "repeat", "frequent"} for i in items)
    assert all(i.hit("model", 1) for i in items)
    assert {i.named for i in items} == {i.family for i in items}


def test_a_case_with_one_step_contributes_no_item() -> None:
    data = [*_set(), _case("one", ["authority"])]
    assert "one" not in {i.case_id for i in cases.evaluate(data, cases.singletons(data))}


def test_multi_move_next_step_is_a_hit_when_any_move_is_predicted() -> None:
    data = [*_set(), _case("m", ["authority", ("install", "threat")])]
    item = [i for i in cases.evaluate(data, cases.singletons(data)) if i.case_id == "m"][0]
    assert item.truth == {"mv_install", "mv_threat"} and item.hit("model", 1)
    assert item.all_high


def test_paired_bootstrap_is_seeded_and_reproducible() -> None:
    data = [*_set(), _case("z", ["payment", "install", "urgency"])]
    items = cases.evaluate(data, cases.singletons(data))
    first = cases.difference(items, "model", "table", 3)
    assert first == cases.difference(items, "model", "table", 3)
    assert first["low"] <= first["value"] <= first["high"] and first["items"] == len(items)


def test_position_of_the_predicted_step() -> None:
    assert [cases.position(i, 7) for i in range(1, 7)] == [
        "opening",
        "middle",
        "middle",
        "middle",
        "ending",
        "ending",
    ]


def test_load_reads_labels_skips_target_turns_and_runs(tmp_path) -> None:
    def record(cid: str) -> dict:

        def label(step: int, *moves: str) -> dict:
            return {"step": step, "moves": [{"move": m, "confidence": "high"} for m in moves]}

        return {
            "item_id": cid,
            "family": "fam_digital_arrest",
            "publisher": "p",
            "source_url": cid,
            "case_date": "2026-01-01",
            "_meta": {"city": "Pune"},
            "turns": [
                {"speaker": s, "text": "x"} for s in ("scammer", "target", "scammer", "scammer")
            ],
            "judge": {
                "suggested_moves": [
                    label(0, "mv_authority"),
                    label(1),
                    label(2, "none"),
                    label(3, "mv_threat"),
                ]
            },
        }

    path = tmp_path / "c.jsonl"
    header = {"record_type": "header", "labels": "owner-ruled"}
    path.write_text("\n".join(map(json.dumps, [header, record("a"), record("b")])), "utf-8")
    labels, loaded = cases_data.load(path)
    assert labels == "owner-ruled"
    assert [c.steps for c in loaded] == [({"mv_authority": "high"}, {"mv_threat": "high"})] * 2
    cases.main(["--cases", str(path), "--out", str(tmp_path / "out")])
    result = json.loads((tmp_path / "out" / "cases_result.json").read_text("utf-8"))
    assert result["result_kind"] == "offline_cases"
    assert (tmp_path / "out" / "cases_result.md").exists()


def test_label_sensitivity_counts_the_high_confidence_items() -> None:
    items = cases.evaluate(_set(), cases.singletons(_set()))
    moved = cases.change(items, 1)
    assert moved["items"] == len(items) and moved["value"] == 0


def test_repeat_baseline_names_the_last_move_first() -> None:
    items = cases.evaluate(_set(), cases.singletons(_set()))
    first = items[0]  # d0, predicting step 1 after mv_authority
    assert first.ranked["repeat"][0] == "mv_authority" and len(first.ranked["repeat"]) == 12


def test_ladder_opening_row_may_name_a_move_already_seen() -> None:
    data = [_case(f"r{i}", ["threat", "threat", "payment"]) for i in range(4)]
    one = cases.singletons(data)
    shipped = cases.evaluate(data, one)[0]
    ordered = cases.evaluate(data, one, variant=cases.Variant(open_ordered=True))[0]
    assert "mv_threat" not in shipped.ranked["model"]
    assert ordered.ranked["model"][0] == "mv_threat"


def test_all_moves_changes_nothing_when_every_step_has_one_move() -> None:
    data = _set()
    one = cases.singletons(data)
    plain = cases.evaluate(data, one)
    every = cases.evaluate(data, one, variant=cases.Variant(all_moves=True))
    assert [i.ranked for i in plain] == [i.ranked for i in every]


def test_reciprocal_rank_and_true_family() -> None:
    data = _set()
    items = cases.evaluate(data, cases.singletons(data), variant=cases.Variant(true_family=True))
    assert all(i.named == i.family and i.reciprocal("model") == 1 for i in items)


def test_verbatim_report_is_descriptive_below_ten_calls() -> None:
    data = [replace(c, verbatim=(True,) * len(c.steps)) for c in _set()]
    out = cases_report.verbatim(cases.evaluate(data, cases.singletons(data)))
    assert out["with"]["calls"] == 8 and len(out["per_call"]) == 8
    assert all("low" not in m for m in out["with"]["measures"].values())


def test_flagged_record_needs_later_labels(tmp_path) -> None:
    record = {
        "item_id": "a",
        "family": "fam_digital_arrest",
        "publisher": "p",
        "source_url": "a",
        "needs_judge": True,
        "turns": [{"speaker": "scammer", "text": "x"}, {"speaker": "target", "text": "x"}],
        "judge": {"suggested_moves": []},
    }
    move = [{"move": "mv_threat", "confidence": "high"}]
    path, good, bad = (tmp_path / n for n in ("s.jsonl", "g.jsonl", "b.jsonl"))
    path.write_text(json.dumps(record), "utf-8")
    for file, step in ((good, 0), (bad, 1)):
        row = {"item_id": "a", "suggested_moves": [{"step": step, "moves": move}]}
        file.write_text(json.dumps(row), "utf-8")
    assert cases_data.load(path)[1] == [] and cases_data.flagged(path) == {"a"}
    assert cases_data.load(path, good)[1][0].steps == ({"mv_threat": "high"},)
    with pytest.raises(ValueError, match="not a scammer turn"):
        cases_data.load(path, bad)
