"""Loads and validates scammer scripts (docs/prompts.md section 6). `sim.scammer` plays them.

Each file is one script, a list of stages (bare, or under a key of an object) with
``intent``, ``sample_lines`` and ``branches`` of
``{"if_the_person": str, "go_to": stage number or "end"}``.

Script contents are never printed: load errors name the file only, and reprs omit
the body. Stages are identified by their 0-based position in the file.

A "payment stage" is one whose text carries a payment placeholder such as [ACCOUNT].
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.taxonomy import FAM_DIGITAL_ARREST, FAM_INVESTMENT

# The hidden scripts, relative to the repo root.
DEFAULT_SCRIPTS_DIR = "sim/scripts"

END = "end"
_ID_KEYS = ("stage", "id", "number", "stage_number", "stage_id")

_FAMILY_KEYWORDS = {
    FAM_DIGITAL_ARREST: re.compile(r"police|agency|investigat|arrest"),
    # "investigation" must not count as "invest".
    FAM_INVESTMENT: re.compile(r"invest(?!igat)|trading|deposit|returns"),
}
# File-name prefix -> family, in the order of the author brief (docs/prompts.md section 6).
_PREFIX_FAMILY = {"type_a": FAM_DIGITAL_ARREST, "type_b": FAM_INVESTMENT}

PLACEHOLDER = re.compile(r"\[[A-Z][A-Z0-9_]*\]")
PAYMENT_WORDS = {"ACCOUNT", "ACC", "ACCT", "BANK", "UPI", "IFSC", "WALLET"}


def words(placeholder: str) -> set[str]:
    return set(placeholder.strip("[]").split("_"))


def _is_payment(text: str) -> bool:
    return any(words(p) & PAYMENT_WORDS for p in PLACEHOLDER.findall(text))


@dataclass(frozen=True)
class Branch:
    when: str
    go_to: int | str  # stage index, or END


@dataclass(frozen=True)
class Stage:
    intent: str
    sample_lines: tuple[str, ...]
    branches: tuple[Branch, ...]

    @property
    def asks_payment(self) -> bool:
        return _is_payment(" ".join((self.intent, *self.sample_lines)))


@dataclass(frozen=True)
class Script:
    script_id: str
    family_hint: str | None
    stages: tuple[Stage, ...] = field(repr=False)
    family_conflict: bool = False  # keyword vote disagreed with the file-name prefix
    sample: bool = False  # a committed quickstart sample: never a benchmark result


def _stage_list(data: Any) -> list[dict[str, Any]]:
    """The stage list: the top level itself, or a value of the top-level object."""
    values = [data] if isinstance(data, list) else [data.get("stages"), *data.values()]
    for value in values:
        if isinstance(value, list) and value and all(isinstance(s, dict) for s in value):
            if all("sample_lines" in s for s in value):
                return value
    raise ValueError("no stage list")


def _number(value: Any) -> int | None:
    found = re.search(r"\d+", str(value))
    return int(found.group()) if found else None


def _resolver(raw: list[dict[str, Any]]) -> Any:
    """Return go_to -> stage index or END, using one numbering scheme per file."""
    targets = [b["go_to"] for s in raw for b in s.get("branches") or []]
    ids: dict[Any, int] = {}
    for key in _ID_KEYS:
        found = [_number(s[key]) for s in raw if key in s]
        if len(found) == len(raw) and None not in found and len(set(found)) == len(raw):
            ids = {number: index for index, number in enumerate(found)}
            break
    if not ids:
        # Positional. 1-based unless some branch points at stage 0.
        base = 0 if any(_number(t) == 0 for t in targets) else 1
        ids = {index + base: index for index in range(len(raw))}

    def resolve(go_to: Any) -> int | str:
        if str(go_to).strip().lower().startswith(END):
            return END
        return ids[_number(go_to)]  # KeyError: unknown stage

    return resolve


def _family(file_name: str, intents: str) -> str | None:
    """Keyword vote on the file name, then on the intents. None if undecidable."""
    for text in (file_name, intents):
        votes = {f: len(p.findall(text.lower())) for f, p in _FAMILY_KEYWORDS.items()}
        best = max(votes, key=votes.__getitem__)
        if list(votes.values()).count(votes[best]) == 1:
            return best
    return None


def _parse_script(data: Any, file_stem: str) -> Script:
    raw = _stage_list(data)
    resolve = _resolver(raw)
    stages = []
    for item in raw:
        lines = item["sample_lines"]
        lines = list(lines.values()) if isinstance(lines, dict) else lines
        branches = tuple(
            Branch(str(b.get("if_the_person", "")), resolve(b["go_to"]))
            for b in item.get("branches") or []
        )
        stage = Stage(str(item.get("intent", "")), tuple(lines), branches)
        if not stage.sample_lines or not all(isinstance(s, str) for s in stage.sample_lines):
            raise ValueError("bad sample_lines")
        stages.append(stage)
    inferred = _family(file_stem, " ".join(s.intent for s in stages))
    named = _PREFIX_FAMILY.get(file_stem[:6].lower())
    return Script(
        script_id=file_stem,
        family_hint=named or inferred,  # the file name wins over the keyword vote
        stages=tuple(stages),
        family_conflict=None not in (named, inferred) and named != inferred,
        sample=file_stem.startswith("sample_")
        or (isinstance(data, dict) and data.get("sample") is True),
    )


def load_scripts(directory: str | Path) -> list[Script]:
    """Load every ``*.json`` script in ``directory``, ordered by file name."""
    scripts = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            scripts.append(_parse_script(data, path.stem))
        except (ValueError, KeyError, TypeError, AttributeError):
            # "from None": the original error can quote script content.
            raise ValueError(f"invalid script file: {path.name}") from None
    return scripts
