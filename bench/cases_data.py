"""Case files in, and the grouping of cases that must be held out together."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path

from core import config
from core.taxonomy import FAMILIES, MOVES

NO_HEADER = "no header: model-suggested labels, no rulings applied, not owner-checked"


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    publisher: str
    url: str
    city: str
    date: str  # ISO incident date, else publication date
    steps: tuple[dict[str, str], ...]  # per scammer step with a move: move -> confidence
    fidelity: str = "reconstruction"
    verbatim: tuple[bool, ...] = ()  # per step: the turn is verbatim speech
    fold: str = ""  # cases sharing it are held out together (merged sets only)
    order_stated: tuple[bool | None, ...] = ()  # per step; None where the report has no flag
    flags: frozenset[str] = frozenset()  # "thin", "romance_opening", "variant", "second_hand"


def _records(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


def flagged(path: str | Path) -> set[str]:
    """Ids whose labels are not the judged ones yet."""
    return {r["item_id"] for r in _records(path) if r.get("needs_judge")}


def load(path: str | Path, judged: str | Path | None = None) -> tuple[str, list[Case]]:
    """(label status, cases). Target turns and steps without a move are dropped.

    A record flagged `needs_judge` takes its labels from `judged` (joined by item id and
    turn index); without labels there it is left out.
    """
    later = {}
    if judged:
        later = {r["item_id"]: r for r in _records(judged) if r.get("suggested_moves")}
    labels, out = NO_HEADER, []
    for raw in _records(path):
        if raw.get("record_type") == "header":
            labels = raw["labels"]
            continue
        if raw["family"] == "other":  # one-line messages of no modelled family
            continue
        if raw["family"] not in FAMILIES:
            raise ValueError(f"{raw['item_id']}: unknown family {raw['family']!r}")
        if raw.get("needs_judge"):
            if raw["item_id"] not in later:
                continue
            suggested = later[raw["item_id"]]["suggested_moves"]
            for s in suggested:
                i = s["step"]
                if s["moves"] and not (
                    0 <= i < len(raw["turns"]) and raw["turns"][i]["speaker"] != "target"
                ):
                    raise ValueError(f"{raw['item_id']}: label on step {i} is not a scammer turn")
        else:
            suggested = raw["judge"]["suggested_moves"]
        by_step = {s["step"]: s["moves"] for s in suggested}
        steps, spoken, stated = [], [], []
        for i, turn in enumerate(raw["turns"]):
            found = {m["move"]: m["confidence"] for m in by_step.get(i, []) if m["move"] != "none"}
            if unknown := set(found) - set(MOVES):
                raise ValueError(f"{raw['item_id']}: unknown move {sorted(unknown)}")
            if found and turn["speaker"] != "target":
                steps.append(found)
                spoken.append(bool(turn.get("verbatim")))
                stated.append(turn.get("order_stated"))
        meta = raw.get("_meta") or {}
        out.append(
            Case(
                raw["item_id"],
                raw["family"],
                raw["publisher"],
                raw["source_url"].rstrip("/"),
                meta.get("city") or raw.get("place") or "",
                raw.get("case_date") or raw.get("date") or "",
                tuple(steps),
                raw.get("fidelity") or "reconstruction",
                tuple(spoken),
                raw.get("fold") or "",
                tuple(stated),
                frozenset(
                    f for f in ("thin", "romance_opening", "variant", "second_hand") if raw.get(f)
                ),
            )
        )
    return labels, out


def _day(text: str) -> date | None:
    """Month only reads as its first day; of a range, the start. A bare year is no date."""
    first = text.split()[0]
    return date.fromisoformat(f"{first}-01"[:10]) if len(first) >= 7 else None


def _near(a: Case, b: Case) -> bool:
    if a.family != b.family or not (a.city and a.date and b.date):
        return False
    if a.city.casefold() != b.city.casefold():
        return False
    first, second = _day(a.date), _day(b.date)
    if not (first and second):
        return False
    apart = abs((first - second).days)
    mine, theirs = ({m for s in c.steps for m in s} for c in (a, b))
    smaller = min(len(mine), len(theirs))
    return (
        apart <= config.BENCH_CASES_NEAR_DAYS
        and smaller > 0
        and len(mine & theirs) / smaller >= config.BENCH_CASES_NEAR_OVERLAP
    )


def folds(cases: Sequence[Case]) -> list[set[str]]:
    """What the headline holds out at once: a case, or all cases of one fold id."""
    out: dict[str, set[str]] = {}
    for c in cases:
        out.setdefault(c.fold or c.case_id, set()).add(c.case_id)
    return list(out.values())


def groups(cases: Sequence[Case]) -> list[set[str]]:
    """Connected components of "same fold, same source page or near-identical"."""
    group = {c.case_id: {c.case_id} for c in cases}
    for a, b in combinations(cases, 2):
        if (a.fold and a.fold == b.fold) or a.url == b.url or _near(a, b):
            merged = group[a.case_id] | group[b.case_id]
            for case_id in merged:
                group[case_id] = merged
    return list({id(g): g for g in group.values()}.values())
