"""Version 2.1: the judge's drop list (scratch/judge_setb/verdict_v2.md) applied to version 2.

Filters and reporting rules only. No generation, no relabelling, no model calls. Everything
written here is synthetic, model-written and model-labelled.

Run: python -m tools.gen_filter
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from core import config
from tools import gen_measure, gen_support
from tools.gen_support import HELDOUT, LANGUAGES, NEGATIVES, REJECTED, TRAIN, _read_jsonl

_REPO = Path(__file__).resolve().parents[1]
V2 = _REPO / "data" / "synth" / "v2"
V21 = _REPO / "data" / "synth" / "v2_1"
FLAGGED = _REPO / "scratch" / "judge_setb" / "flagged_v2.jsonl"
_TAG = {TRAIN: "train", NEGATIVES: "neg"}  # ids are <tag>:<1-based line>, as in the verdict
MISTRANSLATED = "train:4373"
# The judge's own patterns (scratch/judge_setb/stats2_v2.py), which give its 50 and 304.
_IMPLICATES = re.compile(
    r"warrant|fir\b|complaint|accused|arrest|evidence|वारंट|एफआईआर|शिकायत|आरोपी|गिरफ्त", re.I
)
_PRESSURE = re.compile(
    r"\b(now|immediately|right away|abhi|turant|jaldi|fauran|foran)\b|अभी|तुरंत|तुरन्त|जल्दी|फौरन|फ़ौरन",
    re.I,
)
# Held-out cells an evaluator must refuse (verdict_v2.md section 8). A None field means "any".
DO_NOT_REPORT = [
    *({"set": "heldout", "language": lang, "move": None, "group": None} for lang in LANGUAGES),
    *(
        {"set": "heldout", "language": None, "move": move, "group": None}
        for move in ("mv_reward", "mv_install", "mv_isolate")
    ),
    {"set": "heldout", "language": None, "move": None, "group": "multi_move"},
    {"set": "heldout", "language": None, "move": None, "group": "genuine_lookalike"},
]


def is_mistranslated(row_id: str, row: dict, flagged: set[str]) -> bool:
    return row_id == MISTRANSLATED


def is_unnatural(row_id: str, row: dict, flagged: set[str]) -> bool:
    return row_id in flagged


def is_gptoss_english_v2(row_id: str, row: dict, flagged: set[str]) -> bool:
    return (row["writer"], row["language"], row["writer_prompt"]) == (
        "gptoss",
        "en",
        "PR-gen-writer v2",
    )


def is_unlabelled_accusation(row_id: str, row: dict, flagged: set[str]) -> bool:
    """A digital-arrest line labelled proof only that also implicates the person."""
    return (
        row["family"] == "fam_digital_arrest"
        and row["moves"] == ["mv_proof_prop"]
        and bool(_IMPLICATES.search(row["text"]))
    )


def is_unlabelled_now(row_id: str, row: dict, flagged: set[str]) -> bool:
    """A writer-v3 scam line with "now / turant / अभी" and no urgency label."""
    return (
        row["kind"] == "move"
        and row["writer_prompt"] == "PR-gen-writer v3"
        and "mv_urgency" not in row["moves"]
        and bool(_PRESSURE.search(row["text"]))
    )


FILTERS: dict[str, Callable[[str, dict, set[str]], bool]] = {
    "mistranslated": is_mistranslated,
    "unnatural": is_unnatural,
    "gptoss_english_v2": is_gptoss_english_v2,
    "unlabelled_accusation": is_unlabelled_accusation,
    "unlabelled_now": is_unlabelled_now,
}


def flagged_ids(path: Path, source: Path) -> set[str]:
    """The judge's unnatural rows, each checked against the line its id points at."""
    files = {tag: _read_jsonl(source / name) for name, tag in _TAG.items()}
    out = set()
    for row in _read_jsonl(path):
        if row["verdict"] != "unnatural":
            continue
        tag, number = row["id"].split(":")
        if files[tag][int(number) - 1]["text"] != row["text"]:
            raise ValueError(f"{row['id']} does not point at the flagged line")
        out.add(row["id"])
    return out


def weight_of(row: dict) -> float:
    old_haiku = (row["writer"], row["writer_prompt"]) == ("haiku", "PR-gen-writer v2")
    return config.GEN_V21_HAIKU_V2_WEIGHT if old_haiku else 1.0


def apply_filters(
    rows: list[tuple[str, dict]], flagged: set[str]
) -> tuple[list[dict], list[dict], dict[str, dict[str, int]]]:
    """(kept, dropped, counts). "matched" counts every hit; "removed" the first filter only."""
    counts = {name: {"matched": 0, "removed": 0} for name in FILTERS}
    kept, dropped = [], []
    for row_id, row in rows:
        hits = [name for name, test in FILTERS.items() if test(row_id, row, flagged)]
        for name in hits:
            counts[name]["matched"] += 1
        if hits:
            counts[hits[0]]["removed"] += 1
            dropped.append(row | {"rejected_by": f"v2_1_{hits[0]}"})
        else:
            kept.append(row | {"weight": weight_of(row)})
    return kept, dropped, counts


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def build(source: Path = V2, out: Path = V21, flagged: Path = FLAGGED) -> dict:
    ids = flagged_ids(flagged, source)
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        (f"{tag}:{number}", row)
        for name, tag in _TAG.items()
        for number, row in enumerate(_read_jsonl(source / name), 1)
    ]
    kept, dropped, counts = apply_filters(rows, ids)
    _write(out / TRAIN, [r for r in kept if r["kind"] != "genuine"])
    _write(out / NEGATIVES, [r for r in kept if r["kind"] == "genuine"])
    _write(out / HELDOUT, [r | {"weight": 1.0} for r in _read_jsonl(source / HELDOUT)])
    _write(out / REJECTED, _read_jsonl(source / REJECTED) + dropped)
    prompts = sorted({r[k] for r in kept for k in ("writer_prompt", "labeller_prompt")})
    splits = gen_support.export_tagger(out, prompts)
    briefs = [
        {r["brief_id"] for r in _read_jsonl(out / "tagger" / f"{split}.jsonl")} for split in splits
    ]
    if sum(map(len, briefs)) != len(set().union(*briefs)):
        raise AssertionError("a brief has lines in two splits")
    report = gen_support.build_report(out, {}, Counter(), prompts)
    after = gen_measure.measure(out)
    report |= {
        "synthetic": True,
        "version": "2.1",
        "splits": dict(splits),
        "filters": counts,
        "rows_dropped": len(dropped),
        "do_not_report": DO_NOT_REPORT,
        "cells_under_min_train": {
            cell: n
            for cell, n in after["train_split_cells"].items()
            if n < config.GEN_MIN_TRAIN_CELL
        },
        "measures_v2": gen_measure.measure(source),
        "measures_v2_1": after,
    }
    (out / gen_support.REPORT).write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    result = build()
    print(json.dumps({k: result[k] for k in ("filters", "rows_dropped", "splits")}, indent=1))
    print("under min:", result["cells_under_min_train"])
