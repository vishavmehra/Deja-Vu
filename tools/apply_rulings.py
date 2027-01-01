"""Merge the judged real-case files into one evaluation set under one set of ruling answers.

Run: python -m tools.apply_rulings [--answers <answers.json>] [--out <dir>]
The answers file has the shape of data/raw/public_reports_rulings.json: fill `owner_answer`
with "a", "b" or the option's text in a copy. A null answer keeps the provisional one and
the output is "provisional" unless the file says
`answered_by: "owner"`, gives `answered_on` and answers every ruling: then "owner, <date>".
Inputs are only read; no network, no model call.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Collection
from pathlib import Path

from core.types import SCHEMA_VERSION

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
STAMP = "20261227"  # of the input files
ANSWERS = RAW / "public_reports_rulings_answers-20270102.json"
SET_NAME = "public_reports_set_v5-20270102.jsonl"
HELD_NAME = "public_reports_heldout_unverified_v5-20270102.jsonl"
REPORT_NAME = "public_reports_set_v5_report.json"
# The provisional answer of each ruling, as the side of the rulings file it is.
PROVISIONAL = dict(zip((f"R{n}" for n in range(1, 10)), "aabaaabab", strict=True))
FLAGS = ("thin", "romance_opening", "script_prefix", "variant", "second_hand")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def _json(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def read_answers(path: Path) -> tuple[set[str], str]:
    """(rulings answered against the provisional side, "provisional" or "owner, <date>")."""
    data = _json(path)
    status = "provisional"
    if data.get("answered_by") == "owner" and data.get("answered_on"):
        status = f"owner, {data['answered_on']}"
    flipped = set()
    for ruling in data["rulings"]:
        rid, answer = ruling["id"], ruling.get("owner_answer")
        if answer is None:
            status = "provisional"
            continue
        text = str(answer).strip().casefold()
        sides = [s for s in "ab" if text in (s, ruling[f"option_{s}"].casefold())]
        if not sides and text == ruling["recommend"].casefold():
            sides = [PROVISIONAL[rid]]
        if len(sides) != 1:
            raise ValueError(f"{rid}: answer {answer!r} is not 'a', 'b' or an option's text")
        if sides[0] != PROVISIONAL[rid]:
            flipped.add(rid)
    return flipped, status


def step_moves(label: dict, flipped: Collection[str]) -> list[dict]:
    """The moves of one labelled step under the answers. `automated` steps carry none."""
    if label.get("automated"):
        return []
    turned = sorted(set(flipped) & set(label.get("rulings") or []))
    return label["alt_moves"]["+".join(turned)] if turned else label["moves"]


def _names(label: dict, flipped: Collection[str]) -> set[str]:
    return {m["move"] for m in step_moves(label, flipped)}


def build_turns(
    turns: list[dict], labels: list[dict], added: list[dict], flipped: Collection[str]
) -> tuple[list[dict], list[dict]]:
    """(turns with the added steps inserted, suggested moves re-indexed to them)."""
    by_step = {s["step"]: s for s in labels}
    if any(not 0 <= i < len(turns) for i in by_step):
        raise ValueError("a label points outside the record's turns")
    out: list[dict] = []
    moves: list[dict] = []

    def put(turn: dict, label: dict | None) -> None:
        if label is not None:
            found = step_moves(label, flipped)
            moves.append({"step": len(out), "moves": found, "rulings": label.get("rulings") or []})
        out.append(turn)

    for i in range(len(turns) + 1):
        for extra in added:
            if extra["insert_before_turn"] == i:
                turn = {"speaker": extra["speaker"], "text": extra["text"], "verbatim": False}
                put(turn | {"added_step": extra["added_step"]}, extra)
        if i < len(turns):
            label = by_step.get(i)
            turn = dict(turns[i])
            if label and label.get("automated"):
                turn["automated"] = True
            put(turn, label)
    return out, moves


def _record(source: dict, row: dict, flipped: Collection[str], status: str) -> dict:
    turns, moves = build_turns(
        source["turns"], row["suggested_moves"], row.get("added_steps") or [], flipped
    )
    keep = {k: v for k, v in source.items() if k not in ("judge", "needs_judge", "status", "turns")}
    for key in ("family", "origin_id", "publisher", "date", "fidelity"):
        if row.get(key):
            keep[key] = row[key]
    return keep | {
        "schema_version": SCHEMA_VERSION,
        "real": True,
        "labels": "model-suggested, unchecked",
        "rulings": status,
        "judge_verdict": row["judge_verdict"],
        "script_prefix": bool(row.get("script_prefix")),
        "turns": turns,
        "judge": {"suggested_moves": moves},
    }


def exclusions(raw: Path) -> dict[str, dict]:
    """item id -> why it stays out, from the exclusions files. Terms outrank duplicates."""
    out: dict[str, dict] = {}
    for name in ("c3", "c4"):
        data = _json(raw / f"public_reports_exclusions_{name}.json")
        for d in data["duplicates"]:
            entry = {"reason": "duplicate of a kept record", "duplicate_of": d["keep"]}
            out.setdefault(d["exclude"], entry)
        for t in data.get("terms_exclusions", []) + data.get("terms_exclusions_recommended", []):
            reason = f"{t['publisher']}: site terms ({name} exclusions file)"
            out[t["item_id"]] = {"reason": reason, "duplicate_of": None}
    return out


def newest_batches(raw: Path) -> list[tuple[str, dict, dict]]:
    """(batch, source record, judged row with `alt_moves` on every step) of rounds 3 and 4."""
    alt = {
        (r["item_id"], r["step"]): r["alt_moves"]
        for r in _jsonl(raw / f"public_reports_altmoves_c3-{STAMP}.jsonl")
    }
    out = []
    for batch, files, name in (
        ("newest", "round3_*", "c3"),
        ("round4", "round4_[1-8]", "c4"),  # round4_9 repeats a case already in the set
    ):
        rows = _jsonl(raw / f"public_reports_judged_{name}-{STAMP}.jsonl")
        judged = {r["item_id"]: r for r in rows}
        if name == "c3":  # round four's rows already carry alt_moves
            for row in rows:
                row["suggested_moves"] = [
                    s | {"alt_moves": alt.get((row["item_id"], s["step"]), {})}
                    for s in row["suggested_moves"]
                ]
        paths = sorted(raw.glob(f"public_reports_{files}-*.jsonl"))
        sources = [r for p in paths for r in _jsonl(p)]
        if missing := {r["item_id"] for r in sources} - set(judged):
            raise ValueError(f"no judged row for {sorted(missing)}")
        if name == "c3" and len(sources) != len(judged):
            raise ValueError("round-three records and judged rows do not match")
        out += [(batch, source, judged[source["item_id"]]) for source in sources]
    return out


def set_folds(records: list[dict], same_fold: dict[str, list[str]]) -> None:
    """`fold`: one id per connected group of shared origin_id or same_fold_with."""
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    origin = {r["item_id"]: r.get("origin_id") or r["item_id"] for r in records}
    for item, others in same_fold.items():
        for other in others:
            if item in origin and other in origin:
                parent[root(origin[item])] = root(origin[other])
    for r in records:
        r["fold"] = root(origin[r["item_id"]])


def merge(raw: Path, flipped: Collection[str], status: str) -> tuple[list[dict], list[dict], dict]:
    """(set records, held-out unverified records, report)."""
    relabel = _jsonl(raw / f"public_reports_relabel_v2set-{STAMP}.jsonl")
    note = _json(raw / "public_reports_relabel_report.json")
    candidates = note["candidates_to_drop_or_set_apart"]
    thin = {c["item_id"] for c in candidates["fewer_than_4_steps_with_a_move"]}
    romance = set(candidates["romance_opening_then_trading_app"])
    out_of_set = exclusions(raw)
    variants = {
        v["item_id"]
        for v in _json(raw / "public_reports_exclusions_c3.json")["family_variants_to_keep_apart"]
    }

    records, held, excluded, not_applied = [], [], [], []
    same_fold: dict[str, list[str]] = {}
    used_labels: list[tuple[dict, list[dict]]] = []

    older = {r["item_id"]: r for r in _jsonl(raw / f"public_reports_set_v2-{STAMP}.jsonl")}
    fixed = {}
    for name in ("repaired-fixed", "round2-fixed"):
        fixed |= {r["item_id"]: r for r in _jsonl(raw / f"public_reports_{name}-{STAMP}.jsonl")}
    skipped = []
    for row in relabel:
        item = row["item_id"]
        if row["excluded"] or item in out_of_set:
            entry = out_of_set.get(item) or {
                "reason": row.get("excluded_reason") or "excluded",
                "duplicate_of": row["duplicate_of"],
            }
            excluded.append({"item_id": item} | entry)
            continue
        source = older.get(item) if row["in_set_v2"] else fixed.get(item)
        if source is None:
            skipped.append(item)
            continue
        record = _record(source, row, flipped, status)
        record |= {"batch": "older", "thin": item in thin, "romance_opening": item in romance}
        records.append(record)
        used_labels.append((record, row["suggested_moves"] + list(row.get("added_steps") or [])))
        if row.get("same_fold_with"):
            other = row["same_fold_with"]
            same_fold[item] = [other] if isinstance(other, str) else list(other)

    for batch, source, row in newest_batches(raw):
        item = source["item_id"]
        if item in out_of_set:
            excluded.append({"item_id": item} | out_of_set[item])
            continue
        verdict = row["judge_verdict"]
        if verdict == "drop":
            excluded.append(
                {"item_id": item, "reason": "judge verdict: drop", "duplicate_of": None}
            )
            continue
        record = _record(source, row, flipped, status)
        unstated = set(row.get("order_not_stated_steps") or [])
        stated = row.get("order_stated")  # round four: one flag per turn, from the judge
        if stated is not None and len(stated) != len(record["turns"]):
            raise ValueError(f"{item}: order_stated does not match the turns")
        for i, turn in enumerate(record["turns"]):
            turn["order_stated"] = stated[i] if stated else i not in unstated
        record |= {"batch": batch, "thin": bool(row.get("thin")), "romance_opening": False}
        if row.get("second_hand"):
            record |= {"second_hand": True, "source_chain": row["second_hand"]}
        if item in variants:
            record["variant"] = "relative_in_custody"
        if verdict == "fix":
            for fix in row["fixes"]:
                if found := re.match(r"set date to (\d{4}-\d\d-\d\d)(.*)", fix):
                    record["date"] = found[1]
                    if found[2]:
                        not_applied.append({"item_id": item, "fix": found[2].strip()})
                elif "not caller speech" in fix:  # a flag: quoted on the page, not spoken
                    for turn in record["turns"]:
                        if turn.get("verbatim"):
                            turn |= {"verbatim": False, "quoted_on_page": True}
                else:
                    not_applied.append({"item_id": item, "fix": fix})
        if verdict == "unverified":
            excluded.append(
                {"item_id": item, "reason": "judge verdict: unverified", "duplicate_of": None}
            )
            held.append(record)
            continue
        records.append(record)
        used_labels.append((record, row["suggested_moves"]))

    set_folds(records, same_fold)
    set_folds(held, {})
    report = _report(records, used_labels, excluded, not_applied, skipped, flipped, status)
    return records, held, report


def _report(records, used_labels, excluded, not_applied, skipped, flipped, status) -> dict:
    per_move: Counter = Counter()
    scam_steps = transitions = 0
    for r in records:
        steps = [s["moves"] for s in r["judge"]["suggested_moves"]]
        steps = [s for s in steps if any(m["move"] != "none" for m in s)]
        per_move.update(m["move"] for s in steps for m in s if m["move"] != "none")
        if r["family"] != "other":
            scam_steps += len(steps)
            transitions += max(len(steps) - 1, 0)
    rulings = {}
    for rid in PROVISIONAL:
        tagged = [s for _, labels in used_labels for s in labels if rid in (s.get("rulings") or [])]
        other = set(flipped) ^ {rid}
        changes = sum(_names(s, flipped) != _names(s, other) for s in tagged)
        rulings[rid] = {"tagged": len(tagged), "move_set_changes_if_reversed": changes}
    return {
        "schema_version": SCHEMA_VERSION,
        "data": "real cases reconstructed from public Indian news reports; move labels suggested "
        "by a model, not checked by a person; "
        + (
            f"labelling rulings answered by the owner on {status.removeprefix('owner, ')}"
            if status.startswith("owner, ")
            else f"rulings {status}"
        ),
        "rulings": status,
        "reversed_from_provisional": sorted(flipped),
        "records": len(records),
        "scam_family_cases": sum(r["family"] != "other" for r in records),
        "per_family": dict(Counter(r["family"] for r in records)),
        "per_publisher": dict(Counter(r["publisher"] for r in records).most_common()),
        "scammer_steps_with_a_move": scam_steps,
        "next_move_transitions": transitions,
        "per_move": dict(per_move.most_common()),
        "per_ruling": rulings,
        "flags": {k: sum(bool(r.get(k)) for r in records) for k in FLAGS},
        "excluded_by_reason": dict(Counter(e["reason"] for e in excluded)),
        "excluded": excluded,
        "skipped_no_source_record": skipped,
        "fix_not_applied": not_applied,
    }


def write(out: Path, records: list[dict], held: list[dict], report: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    labels = f"model-suggested, unchecked; rulings {report['rulings']}"
    if report["reversed_from_provisional"]:
        labels += f" (reversed: {', '.join(report['reversed_from_provisional'])})"
    header = {"record_type": "header", "schema_version": SCHEMA_VERSION, "labels": labels}
    for name, rows in ((SET_NAME, [header, *records]), (HELD_NAME, [header, *held])):
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (out / name).write_text(text, "utf-8")
    (out / REPORT_NAME).write_text(json.dumps(report, indent=1, ensure_ascii=False), "utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", type=Path, default=ANSWERS)
    parser.add_argument("--out", type=Path, default=RAW)
    args = parser.parse_args(argv)
    flipped, status = read_answers(args.answers)
    records, held, report = merge(RAW, flipped, status)
    write(args.out, records, held, report)
    print(f"{len(records)} records, {len(held)} held out, rulings {status}: {args.out / SET_NAME}")


if __name__ == "__main__":
    main()
