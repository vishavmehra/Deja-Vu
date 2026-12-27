"""tools/gen_filter.py on hand-made rows. No network, no data files."""

import json

from core import config
from tools import gen_filter

BASE = {
    "writer": "gptoss",
    "writer_prompt": "PR-gen-writer v3",
    "labeller_prompt": "PR-gen-label v2",
    "language": "en",
    "kind": "move",
    "family": "fam_investment",
    "moves": ["mv_reward"],
    "text": "You will earn more.",
}


def _hits(row_id: str = "train:1", flagged: tuple[str, ...] = (), **changes) -> list[str]:
    row = BASE | changes
    return [n for n, test in gen_filter.FILTERS.items() if test(row_id, row, set(flagged))]


def test_each_filter_hits_its_own_case():
    assert _hits() == []
    assert _hits("train:4373") == ["mistranslated"]
    assert _hits("neg:7", ("neg:7",)) == ["unnatural"]
    assert _hits(writer_prompt="PR-gen-writer v2") == ["gptoss_english_v2"]
    accused = {"family": "fam_digital_arrest", "moves": ["mv_proof_prop"]}
    assert _hits(**accused, text="The FIR copy is attached.") == ["unlabelled_accusation"]
    assert _hits(**accused, text="Here is my ID card.") == []
    assert _hits(text="Install the app now.") == ["unlabelled_now"]
    assert _hits(text="इसे अभी करो।") == ["unlabelled_now"]


def test_now_filter_leaves_labelled_and_genuine_lines():
    assert _hits(text="Do it now.", moves=["mv_urgency"]) == []
    assert _hits(text="Pay now.", kind="genuine") == []
    assert _hits(text="I know the snow.") == []


def test_counts_and_weight():
    old_haiku = BASE | {"writer": "haiku", "writer_prompt": "PR-gen-writer v2"}
    rows = [("train:4373", BASE | {"text": "now"}), ("train:2", old_haiku)]
    kept, dropped, counts = gen_filter.apply_filters(rows, set())
    assert [r["weight"] for r in kept] == [config.GEN_V21_HAIKU_V2_WEIGHT]
    assert dropped[0]["rejected_by"] == "v2_1_mistranslated"
    assert counts["unlabelled_now"] == {"matched": 1, "removed": 0}


def test_flagged_ids_checks_the_text(tmp_path):
    (tmp_path / "turns_train.jsonl").write_text(json.dumps({"text": "a"}) + "\n")
    flagged = tmp_path / "flagged.jsonl"
    flagged.write_text(json.dumps({"verdict": "unnatural", "id": "train:1", "text": "a"}) + "\n")
    assert gen_filter.flagged_ids(flagged, tmp_path) == {"train:1"}
    flagged.write_text(json.dumps({"verdict": "unnatural", "id": "train:1", "text": "b"}) + "\n")
    try:
        gen_filter.flagged_ids(flagged, tmp_path)
    except ValueError:
        return
    raise AssertionError("a wrong id must not pass")
