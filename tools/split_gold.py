"""Split and freeze the labelled gold set (docs/evaluation.md section 5).

1. python -m tools.split_gold split <input> --seed 7 --manifest <file>
   <input> is a .jsonl file or a folder of .json and .jsonl item records (section 2.1).
   Writes one file per origin into train/, calib/ and test/ under data/gold/.
2. By hand (step 4): move the whole file of any near-duplicate case to the other's side.
3. python -m tools.split_gold freeze --manifest <file>
   Records item ids, sides, file hashes, seed and date. It only hashes the files.

Neither command overwrites anything, and there is no way to force one. Only counts are
printed, never transcript text. Redaction is checked with core/entities.py (section 3).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from core.entities import extract_entities
from core.taxonomy import MOVES
from core.types import SCHEMA_VERSION, Turn
from tools import seed_gold
from tools.hash_manifest import manifest as hash_lines

SIDES = ("train", "calib", "test")
# Running share of origin groups at the end of train and of calib: 60 / 20 / 20 (section 5).
CUTS = (0.6, 0.8)
P0_FAMILIES = ("fam_digital_arrest", "fam_investment")
_CHOICES = {
    "family": (*P0_FAMILIES, "other"),
    "fidelity": ("verbatim", "reconstruction"),
    "lang": ("en", "hi", "hi-Latn", "mixed"),
    "source": ("real",),
}
_SPEAKERS = ("scammer", "target", "unknown")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")  # origin_id becomes a file name


def _turn_ok(turn: Any) -> bool:
    return (
        isinstance(turn, dict)
        and turn.get("speaker") in _SPEAKERS
        and isinstance(turn.get("text"), str)
        and bool(turn["text"].strip())
        and isinstance(turn.get("moves"), list)
        and all(move in MOVES for move in turn["moves"])
    )


def _problems(item: Any) -> list[str]:
    """The names of the format rules an item breaks. Never any of its content."""
    if not isinstance(item, dict):
        return ["not an object"]
    bad = [
        name
        for name in ("item_id", "redacted_by")
        if not (isinstance(item.get(name), str) and item[name].strip())
    ]
    bad += [name for name, allowed in _CHOICES.items() if item.get(name) not in allowed]
    if not (isinstance(item.get("origin_id"), str) and _SAFE_NAME.fullmatch(item["origin_id"])):
        bad.append("origin_id")
    try:
        date.fromisoformat(str(item.get("date_collected")))
    except ValueError:
        bad.append("date_collected")
    turns = item.get("turns")
    if not (isinstance(turns, list) and turns and all(map(_turn_ok, turns))):
        return [*bad, "turns"]
    # Every speaker is scanned: redaction applies to all of the text, not the scammer's only.
    if extract_entities([Turn("scammer", t["text"], "", {}) for t in turns]):
        bad.append("unredacted value")
    return bad


def _group(items: list[dict]) -> dict[str, list[dict]]:
    """Items by origin. Raises ValueError, with counts only, on anything unusable."""
    if not items:
        raise ValueError("no items found")
    broken = [found for item in items if (found := _problems(item))]
    if broken:
        counts = Counter(rule for found in broken for rule in found)
        detail = ", ".join(f"{rule}: {n}" for rule, n in sorted(counts.items()))
        raise ValueError(f"{len(broken)} of {len(items)} items rejected ({detail})")
    repeated = len(items) - len({item["item_id"] for item in items})
    if repeated:
        raise ValueError(f"{repeated} repeated item_id")
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        groups[item["origin_id"]].append(item)
    mixed = sum(len({(i["family"], i["lang"]) for i in g}) > 1 for g in groups.values())
    if mixed:
        # Section 5 does not say which stratum such a group belongs to.
        raise ValueError(f"{mixed} origin(s) hold more than one family or language")
    return dict(groups)


def assign(groups: dict[str, list[dict]], rng: random.Random) -> dict[str, str]:
    """origin_id -> side, 60/20/20 of the origins inside each (family, language) stratum."""
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for origin, items in sorted(groups.items()):
        strata[items[0]["family"], items[0]["lang"]].append(origin)
    sides: dict[str, str] = {}
    for _, origins in sorted(strata.items()):
        rng.shuffle(origins)
        first, second = (round(len(origins) * cut) for cut in CUTS)
        for side, chosen in zip(
            SIDES, (origins[:first], origins[first:second], origins[second:]), strict=True
        ):
            sides.update(dict.fromkeys(chosen, side))
    return sides


def _require_p0(pairs: set[tuple[str, str]]) -> None:
    missing = [f"{side}/{f}" for side in SIDES for f in P0_FAMILIES if (side, f) not in pairs]
    if missing:
        raise ValueError(f"each side needs both P0 families; missing: {', '.join(missing)}")


def _exists(data: Path) -> bool:
    """True if any side already has content. Looks at names only, opens nothing."""
    return any(
        (data / f"{side}.jsonl").exists() or any(p.is_file() for p in (data / side).rglob("*"))
        for side in SIDES
    )


def split(source: Path, seed: int, manifest: Path, data: Path) -> dict[str, str]:
    """Write the three sides and the draft manifest. Nothing is written if a check fails."""
    if _exists(data):
        raise FileExistsError(f"a split already exists under {data}; it is never overwritten")
    if manifest.exists():
        raise FileExistsError(f"{manifest} already exists")
    if source.is_dir():
        items = seed_gold.load_split(source.name, source.parent)
    elif source.is_file() and source.suffix == ".jsonl":
        items = seed_gold.load_split(source.stem, source.parent)
    else:
        raise ValueError("input must be a .jsonl file or a folder")
    groups = _group(items)
    sides = assign(groups, random.Random(seed))
    _require_p0({(sides[o], g[0]["family"]) for o, g in groups.items()})

    for side in SIDES:
        (data / side).mkdir(parents=True, exist_ok=True)
    for origin, group in sorted(groups.items()):
        with (data / sides[origin] / f"{origin}.jsonl").open("x", encoding="utf-8") as out:
            out.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in group)
    draft = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "date": datetime.now(UTC).date().isoformat(),
        "frozen": False,
        "origins": {
            origin: {
                "family": group[0]["family"],
                "lang": group[0]["lang"],
                "item_ids": sorted(i["item_id"] for i in group),
            }
            for origin, group in sorted(groups.items())
        },
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as out:
        json.dump(draft, out, indent=2)
    return sides


def freeze(manifest: Path, data: Path) -> dict[str, str]:
    """Complete the draft manifest from where the files are now. Returns origin -> side."""
    draft = json.loads(manifest.read_text(encoding="utf-8"))
    if draft["frozen"]:
        raise FileExistsError("this split is already frozen")
    found: list[tuple[str, Path]] = [
        (side, path) for side in SIDES for path in (data / side).rglob("*") if path.is_file()
    ]
    if sorted(path.name for _, path in found) != sorted(f"{o}.jsonl" for o in draft["origins"]):
        raise ValueError("the files do not match the split: one file per origin, on one side")
    sides = {path.stem: side for side, path in found}
    _require_p0({(sides[o], entry["family"]) for o, entry in draft["origins"].items()})

    hashes = {}
    for side in SIDES:
        for line in hash_lines(data / side):
            digest, name = line.split("  ", 1)
            hashes[f"{side}/{name}"] = digest
    draft.update(
        frozen=True,
        frozen_date=datetime.now(UTC).date().isoformat(),
        items=sorted(
            ({"item_id": i, "side": sides[o]} for o, e in draft["origins"].items()
             for i in e["item_ids"]),
            key=lambda row: row["item_id"],
        ),
        files=hashes,
    )  # fmt: skip
    manifest.write_text(json.dumps(draft, indent=2), encoding="utf-8")
    return sides


def _summary(sides: dict[str, str], manifest: Path) -> str:
    origins = json.loads(manifest.read_text(encoding="utf-8"))["origins"]
    lines = []
    for side in SIDES:
        entries = [origins[o] for o, s in sides.items() if s == side]
        by_stratum = Counter()
        for entry in entries:
            by_stratum[f"{entry['family']}/{entry['lang']}"] += len(entry["item_ids"])
        detail = ", ".join(f"{name} {n}" for name, n in sorted(by_stratum.items()))
        total = sum(by_stratum.values())
        lines.append(f"{side}: {total} items from {len(entries)} origins ({detail})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", type=Path, required=True)
    common.add_argument("--data", type=Path, default=seed_gold.DEFAULT_DATA)
    parser = argparse.ArgumentParser(description="Split and freeze the gold set.")
    commands = parser.add_subparsers(dest="command", required=True)
    splitting = commands.add_parser("split", parents=[common])
    splitting.add_argument("input", type=Path)
    splitting.add_argument("--seed", type=int, required=True)
    commands.add_parser("freeze", parents=[common])
    args = parser.parse_args(argv)
    try:
        if args.command == "split":
            sides = split(args.input, args.seed, args.manifest, args.data)
            after = "Now move near-duplicate cases together (step 4), then run freeze."
        else:
            sides = freeze(args.manifest, args.data)
            after = (
                "Frozen. For checklist F-2, save the output of tools.hash_manifest "
                "for the frozen folder outside the repository."
            )
    except json.JSONDecodeError:
        parser.exit(1, "error: a file is not valid JSON\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
    print(_summary(sides, args.manifest))
    print(after)


if __name__ == "__main__":
    main()
