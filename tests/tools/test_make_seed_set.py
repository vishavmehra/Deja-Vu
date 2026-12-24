"""The synthetic seed generator: size, balance, disjoint splits, fake payment details."""

import json
import random
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from core.taxonomy import MOVES
from tagger.normalise import normalise
from tagger.train import default_data, train_from
from tests.tagger.test_model import FakeEncoder
from tools import make_seed_set
from tools.make_seed_set import SOURCES, SPLITS, build, near_misses, templates


@pytest.fixture(scope="module")
def splits() -> tuple[list[dict], ...]:
    return build(seed=7)


def test_same_seed_same_set_and_global_random_is_untouched(splits) -> None:
    state = random.getstate()
    assert build(seed=7) == splits
    assert random.getstate() == state


@pytest.mark.parametrize(("index", "minimum"), [(0, 40), (1, 12), (2, 12)])
def test_every_move_has_enough_lines_and_no_move_is_the_largest(splits, index, minimum) -> None:
    rows = splits[index]
    counts = Counter(m for r in rows for m in r["moves"])
    assert set(counts) == set(MOVES)
    assert min(counts.values()) >= minimum
    assert sum(not r["moves"] for r in rows) >= max(counts.values())
    for lang in SOURCES:
        assert {m for r in rows if r["lang"] == lang for m in r["moves"]} == set(MOVES)


def test_splits_are_disjoint_after_normalisation_and_by_template(splits) -> None:
    texts = [{normalise(r["text"]).lower() for r in rows} for rows in splits]
    for first, second in combinations(range(len(SPLITS)), 2):
        assert not texts[first] & texts[second]
    for lang in SOURCES:
        for move in (*MOVES, None):
            used = [line for split in SPLITS for line in templates(lang, move, split)]
            if move is None:
                used += [line for split in SPLITS for line in near_misses(lang, split)]
            assert len(used) == len(set(used)), (lang, move)


def test_near_misses_are_in_every_split_without_a_move(splits) -> None:
    for split, rows in zip(SPLITS, splits, strict=True):
        none = [r["text"] for r in rows if not r["moves"]]
        for lang in SOURCES:
            for template in near_misses(lang, split):
                fixed = max(template.split("{")[0], template.split("}")[-1], key=len)
                assert any(fixed in text for text in none), (split, template)


def test_payment_details_are_obvious_placeholders(splits) -> None:
    text = "\n".join(r["text"] for rows in splits for r in rows)
    assert set(re.findall(r"\w+@(\w+)", text)) == {"dvtest"}
    assert all(re.fullmatch(r"SIMB0\d{6}", a) for a in re.findall(r"SIMB\w+", text))
    assert all(p.startswith("90000 0") for p in re.findall(r"\d{5} \d{5}", text))
    assert set(re.findall(r"[a-z]+\.com", text)) == {"example.com"}
    assert not re.search(r"\d{10}", text)


def test_generate_then_train_in_a_checkout_without_docs_or_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(make_seed_set, "_REPO", tmp_path)  # no docs/, data/ or models/
    make_seed_set.main([])
    data = default_data(tmp_path / "data")
    assert data == tmp_path / "data" / "seed"

    tagger = train_from(data, FakeEncoder(), seed=7)
    train_lines = len((data / "train.jsonl").read_text(encoding="utf-8").splitlines())
    assert tagger.meta["seed_set"] == make_seed_set.SEED_SET
    assert tagger.meta["provenance"] == "synthetic, self-authored"
    assert (
        tagger.meta["generator_seed"]
        == json.loads((data / "meta.json").read_text())["generator_seed"]
    )
    assert tagger.meta["train_lines"] == train_lines
    assert tagger.meta["encoder_revision"]
    assert tagger.meta["eval_lines"] == len((data / "eval.jsonl").read_text("utf-8").splitlines())

    head = tmp_path / "models" / "head.joblib"
    tagger.save(head)
    assert type(tagger).load(head, FakeEncoder()).meta == tagger.meta
