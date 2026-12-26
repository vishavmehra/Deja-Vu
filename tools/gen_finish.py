"""Assembly of version 2: what is carried from v1, the balancing, the export and the report."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from core import config
from tools import gen_measure, gen_support, gen_turns
from tools.gen_support import HELDOUT, LANGUAGES, NEGATIVES, REJECTED, TRAIN, _read_jsonl

_REPO = Path(__file__).resolve().parents[1]
V1 = _REPO / "data" / "synth"
V2 = V1 / "v2"
RELABEL, FRESH, USAGE = "relabel.jsonl", "fresh.jsonl", "usage.json"
INDIC = ("hi-Latn", "hi")
# The judge's section 9: wrong, garbled lines of turns_train.jsonl (1-based).
WRONG_LINES = ("train:587", "train:2587", "train:1240", "train:4341", "train:2631")
_FILE_OF = {"train": TRAIN, "neg": NEGATIVES, "held": HELDOUT}


def _append(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("", encoding="utf-8")
    _append(path, rows)


def briefs(v1: Path = V1, v2: Path = V2) -> tuple[list[dict], list[dict]]:
    """(old, new). Old briefs keep their ids; personal chatter is marked by topic."""
    old = gen_support.load_briefs(v1 / "step_briefs.json")
    groups = json.loads((v1 / "step_briefs.json").read_text(encoding="utf-8"))["groups"]
    personal: set[str] = set()
    for group in groups:
        if group["kind"] == "genuine" and not group["moves"]:
            # The no-organisation groups mix alerts with chatter; alerts all say so.
            personal |= {t for t in group["briefs"] if not _is_alert(t)}
    for brief in old:
        if brief["text"] in personal:
            brief["topic"] = "personal"
    return old, gen_support.load_briefs(v2 / "step_briefs.json")


def _is_alert(text: str) -> bool:
    return text.startswith(("an alert", "a short automatic alert", "a notice", "a note", "a message"
                            " giving", "a message that the", "a message that", "a confirmation",
                            "a delivery update", "a login code", "a balance alert", "a reminder",
                            "a statement"))  # fmt: skip


def carried(v1: Path) -> list[dict]:
    """The v1 rows that survive: not wrong, not unnatural, not a replaced cell."""
    flagged = _read_jsonl(_REPO / "scratch" / "judge_setb" / "flagged.jsonl")
    dropped = {r["id"] for r in flagged if r["verdict"] == "unnatural"} | set(WRONG_LINES)
    rows = []
    for short, name in _FILE_OF.items():
        for number, row in enumerate(_read_jsonl(v1 / name), 1):
            if f"{short}:{number}" in dropped:
                continue
            if row["writer"] == "gptoss" and row["language"] in INDIC:
                continue
            if name == HELDOUT and gen_support.split_of(row["brief_id"]) != "eval":
                continue
            labeller = gen_turns.LABELLER_FOR[row["writer"]]
            rows.append(row | {"synthetic": True, "labeller": labeller})
    return rows


def finish(out: Path) -> dict:
    """Write the v1-shaped files, balance lengths and personal chatter, export and measure."""
    old, new = briefs(V1, out)
    topics = {b["brief_id"]: b.get("topic") for b in old + new}
    fresh, again = _read_jsonl(out / FRESH), _read_jsonl(out / RELABEL)
    seen: dict[str, list[set[str]]] = {lang: [] for lang in LANGUAGES}
    accepted, rejected = [], []
    for row in carried(V1) + fresh:
        (rejected if row["rejected_by"] else accepted).append(row)
    for row in accepted:
        seen[row["language"]].append(set(gen_support.words(row["text"])))
    recovered: Counter = Counter()
    superseded = 0
    for row in again:
        if row["rejected_by"]:
            rejected.append(row)
            continue
        recovered.update(f"{m}|{row['language']}" for m in row["moves"] or ["none"])
        if row["writer"] == "gptoss" and row["language"] in INDIC:
            superseded += 1
            rejected.append(row | {"rejected_by": "superseded_cell"})
        elif row["writer"] == "glm" and gen_support.split_of(row["brief_id"]) != "eval":
            rejected.append(row | {"rejected_by": "heldout_brief_seen"})
        elif gen_support.near_duplicate(row["text"], seen[row["language"]]):
            rejected.append(row | {"rejected_by": "near_duplicate"})
        else:
            seen[row["language"]].append(set(gen_support.words(row["text"])))
            accepted.append(row)
    for row in accepted:
        row["topic"] = topics.get(row["brief_id"])
    accepted, cut = balance(accepted, random.Random(7))
    rejected += cut
    for name in (TRAIN, NEGATIVES, HELDOUT):
        _write(out / name, [r for r in accepted if gen_turns._destination(r) == name])
    _write(out / REJECTED, rejected)
    prompts = sorted({r[k] for r in accepted for k in ("writer_prompt", "labeller_prompt")})
    splits = gen_support.export_tagger(out, prompts)
    usage = json.loads((out / USAGE).read_text()) if (out / USAGE).is_file() else {}
    report = gen_support.build_report(out, usage, Counter(), prompts)
    report["synthetic"] = True
    report["splits"] = dict(splits)
    report["recovered"] = {
        "relabelled": len(again),
        "agreed": sum(recovered_row["rejected_by"] is None for recovered_row in again),
        "superseded_by_rewrite": superseded,
        "per_move_language": dict(sorted(recovered.items())),
    }
    report["measures_v1"] = gen_measure.measure(V1)
    report["measures_v2"] = gen_measure.measure(out)
    (out / gen_support.REPORT).write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return report


def balance(rows: list[dict], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Cap personal chatter, then drop the shortest no-move lines until medians are close."""
    cut: list[dict] = []
    main = [r for r in rows if r["writer"] not in gen_support.HELDOUT_WRITERS]
    for language in LANGUAGES:
        genuine = [r for r in main if r["kind"] == "genuine" and r["language"] == language]
        personal = [r for r in genuine if r.get("topic") == "personal"]
        share = config.GEN_V2_PERSONAL_SHARE
        allowed = int((len(genuine) - len(personal)) * share / (1 - share))
        rng.shuffle(personal)
        cut += [r | {"rejected_by": "personal_share"} for r in personal[allowed:]]
    gone = {id_of(r) for r in cut}
    rows = [r for r in rows if id_of(r) not in gone]
    for language in LANGUAGES:
        mine = [
            r for r in rows if r["language"] == language and gen_turns._destination(r) != HELDOUT
        ]
        target = gen_measure.median([len(r["text"]) for r in mine if r["moves"]])
        target *= config.GEN_V2_LENGTH_RATIO
        empty = sorted((r for r in mine if not r["moves"]), key=lambda r: len(r["text"]))
        drop = 0
        while drop < len(empty) and gen_measure.median([len(r["text"]) for r in empty[drop:]]) < (
            target
        ):
            drop += 1
        short = [r | {"rejected_by": "length_balance"} for r in empty[:drop]]
        cut += short
        gone = {id_of(r) for r in short}
        rows = [r for r in rows if id_of(r) not in gone]
    return rows, cut


def id_of(row: dict) -> tuple:
    return (row["brief_id"], row["language"], row["writer"], row["text"])
