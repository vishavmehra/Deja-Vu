"""Merging judged labels under ruling answers: hand-made inputs, no data files."""

import json

import pytest

from bench import cases_data
from tools import apply_rulings as ar

RAPPORT = [{"move": "mv_rapport", "confidence": "high"}]
PROP = [{"move": "mv_proof_prop", "confidence": "high"}]
LABEL = {"step": 0, "moves": RAPPORT, "rulings": ["R1", "R7"], "alt_moves": {"R1": PROP}}


def test_reversed_rulings_pick_the_alternative() -> None:
    assert ar.step_moves(LABEL, set()) == RAPPORT
    assert ar.step_moves(LABEL, {"R2"}) == RAPPORT
    assert ar.step_moves(LABEL, {"R1"}) == PROP
    assert ar.step_moves(LABEL | {"automated": True}, set()) == []
    with pytest.raises(KeyError):  # no silent fallback for an unwritten combination
        ar.step_moves(LABEL, {"R1", "R7"})


def test_added_steps_are_inserted_and_labels_follow_their_turns() -> None:
    turns = [{"speaker": "scammer", "text": t} for t in "ab"]
    added = [
        {"added_step": "a1", "insert_before_turn": 1, "speaker": "scammer", "text": "x",
         "moves": PROP, "rulings": []}
    ]  # fmt: skip
    out, moves = ar.build_turns(turns, [LABEL | {"step": 1}], added, set())
    assert [t["text"] for t in out] == ["a", "x", "b"] and out[1]["verbatim"] is False
    assert [(m["step"], m["moves"]) for m in moves] == [(1, PROP), (2, RAPPORT)]


def _answers(tmp_path, head=None, **given):
    rulings = [
        {"id": r, "option_a": f"yes {r}", "option_b": f"no {r}", "recommend": "x",
         "owner_answer": given.get(r)}
        for r in ar.PROVISIONAL
    ]  # fmt: skip
    path = tmp_path / "answers.json"
    path.write_text(json.dumps((head or {}) | {"rulings": rulings}), "utf-8")
    return path


def test_answers_file(tmp_path) -> None:
    assert ar.read_answers(_answers(tmp_path)) == (set(), "provisional")
    every = {r: ar.PROVISIONAL[r] for r in ar.PROVISIONAL} | {"R1": "b", "R3": "yes R3"}
    owner = {"answered_by": "owner", "answered_on": "2027-01-02"}
    said = ar.read_answers(_answers(tmp_path, owner, **every))
    assert said == ({"R1", "R3"}, "owner, 2027-01-02")
    # every answer filled in, but the file does not say the owner gave them
    assert ar.read_answers(_answers(tmp_path, **every))[1] == "provisional"
    one_missing = every | {"R9": None}
    assert ar.read_answers(_answers(tmp_path, owner, **one_missing))[1] == "provisional"
    with pytest.raises(ValueError):
        ar.read_answers(_answers(tmp_path, R1="maybe"))


def test_folds_join_shared_origin_and_same_fold_with(tmp_path) -> None:
    records = [{"item_id": i, "origin_id": o} for i, o in zip("abcd", "ppqr", strict=True)]
    ar.set_folds(records, {"c": ["d"]})
    a, b, c, d = (r["fold"] for r in records)
    assert a == b != c == d

    path = tmp_path / "set.jsonl"
    step = {"step": 0, "moves": RAPPORT}
    rows = [
        r | {"family": "fam_investment", "publisher": "P", "source_url": f"u/{r['item_id']}",
             "turns": [{"speaker": "scammer", "text": "t"}], "judge": {"suggested_moves": [step]},
             "thin": r["item_id"] == "a"}
        for r in records
    ]  # fmt: skip
    rows.append(rows[0] | {"item_id": "e", "family": "other"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    loaded = cases_data.load(path)[1]
    assert [c.case_id for c in loaded] == list("abcd")  # "other" is not a modelled family
    assert loaded[0].flags == {"thin"}
    assert sorted(map(sorted, cases_data.folds(loaded))) == [["a", "b"], ["c", "d"]]
    assert sorted(map(sorted, cases_data.groups(loaded))) == [["a", "b"], ["c", "d"]]


def test_exclusions_come_from_the_files_and_terms_outrank_duplicates(tmp_path) -> None:
    dup = {"exclude": "x", "keep": "y"}
    terms = {"item_id": "x", "publisher": "P"}
    for name, data in (
        ("c3", {"duplicates": [dup], "terms_exclusions": [terms]}),
        ("c4", {"duplicates": [dup | {"exclude": "z"}], "terms_exclusions_recommended": []}),
    ):
        (tmp_path / f"public_reports_exclusions_{name}.json").write_text(json.dumps(data), "utf-8")
    out = ar.exclusions(tmp_path)
    assert out["x"]["reason"].startswith("P: site terms") and out["x"]["duplicate_of"] is None
    assert out["z"]["duplicate_of"] == "y"
