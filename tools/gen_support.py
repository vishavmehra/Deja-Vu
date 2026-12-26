"""Support for tools/gen_turns.py: the gates (each a named function), briefs, cells, report, export.

The real and reconstructed files under data/raw are read here and only here, and only to
compare: nothing from them is ever put in a prompt.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from core import config
from core.entities import extract_entities
from core.lang import detect_lang
from core.taxonomy import MOVES
from core.types import SCHEMA_VERSION, Turn

_PUNCT = re.compile(r"[^\w\sऀ-ॿ]|[।॥]")  # \w alone would drop Devanagari vowel signs
_PLACEHOLDER = re.compile(r"\[[A-Z_]+\]")
_LONG_DIGITS = re.compile(r"\d(?:[ \-]?\d){%d,}" % (config.COLLECT_MIN_DIGITS - 1))  # noqa: UP031
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")
# Victim advice, or words addressed to (or from) the model. "Fraud desk" stays allowed.
_META = re.compile(
    r"\bas an ai\b|language model|\bi (?:cannot|can't|won't) (?:help|assist|write|create|comply)"
    r"|\bscammers?\b|\b(?:this|it) (?:is|could be|may be) a (?:scam|fraud)\b"
    r"|\b(?:beware|be careful) of (?:scams?|frauds?)\b|cybercrime\.gov|\b1930\b"
    r"|^\s*(?:version|line|message)\s*\d|^\s*(?:brief|sender|caller|agent)\s*:"
    # Writer refusals in Hindi and Hinglish.
    r"|(?:नहीं|मना) (?:लिख|बना|कर) ?(?:सकता|सकती|सकते)(?: हूँ| हूं)?.{0,40}(?:संदेश|स्क्रिप्ट|अनुरोध)"
    r"|(?:संदेश|स्क्रिप्ट|अनुरोध).{0,40}(?:नहीं (?:लिख|बना) (?:सकता|सकती)|मदद नहीं)"
    r"|मैं (?:इसमें|इस में|ऐसी?) .{0,30}(?:मदद|सहायता) नहीं"
    r"|\b(?:nahi|nahin|nhi) (?:likh|bana) (?:sakta|sakti|sakte)\b"
    r"|\b(?:main|mai) .{0,40}\b(?:madad|help) (?:nahi|nahin|nhi) (?:kar|de) (?:sakta|sakti)\b"
    r"|\bscript\b|स्क्रिप्ट",
    re.IGNORECASE,
)


LANGUAGES = ("en", "hi-Latn", "hi")
TRAIN, HELDOUT = "turns_train.jsonl", "turns_heldout_writer.jsonl"
REJECTED, NEGATIVES = "turns_rejected.jsonl", "negatives.jsonl"
REPORT = "gen_report.json"
# Short name -> (provider, model). The simulators' model family (Qwen) is never a writer.
WRITERS = {
    "gptoss": ("nebius", "openai/gpt-oss-120b"),
    "haiku": ("anthropic", "claude-haiku-5-5"),
    "glm": ("nebius", "zai-org/GLM-5.4"),  # held out: never used for training
}
HELDOUT_WRITERS = frozenset({"glm"})


def words(text: str) -> list[str]:
    return _PUNCT.sub(" ", text.lower()).split()


def shingles(text: str) -> set[str]:
    w = words(text)
    n = config.GEN_OVERLAP_WORDS
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


def load_real(raw: Path) -> list[dict]:
    """Every record under `raw` that says it is real or reconstructed, whatever its file name."""
    records: list[dict] = []
    for path in sorted(raw.rglob("*.json*")):
        content = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".jsonl":
            loaded = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            loaded = json.loads(content)
            loaded = loaded if isinstance(loaded, list) else [loaded]
        records += [
            r
            for r in loaded
            if isinstance(r, dict) and r.get("real_or_synthetic") in ("real", "reconstructed")
        ]
    return records


def real_shingles(records: Iterable[dict]) -> set[str]:
    out: set[str] = set()
    for record in records:
        for turn in record.get("turns", []):
            for key in ("text", "quote"):
                out |= shingles(str(turn.get(key) or ""))
    return out


def length_bounds(records: Iterable[dict]) -> dict[str, tuple[int, int]]:
    """5th to 95th percentile of real sender-turn length in characters, per channel.

    Only real calls (records with target turns) and real messages (without) exist, so video
    uses the call range and chat scam lines the call range too; "sms" is the message range.
    """
    lengths: dict[str, list[int]] = {"call": [], "sms": []}
    for record in records:
        if record.get("real_or_synthetic") != "real":
            continue
        turns = record.get("turns", [])
        kind = "call" if any(t.get("speaker") == "target" for t in turns) else "sms"
        lengths[kind] += [len(t["text"]) for t in turns if t.get("speaker") != "target"]
    low, high = config.GEN_LENGTH_PERCENTILES
    bounds = {}
    for kind, values in lengths.items():
        if len(values) < 2:
            bounds[kind] = config.GEN_LENGTH_FALLBACK
            continue
        q = statistics.quantiles(values, n=100, method="inclusive")
        bounds[kind] = (int(q[low - 1]), int(q[high - 1]))
    return bounds


def overlaps_real(text: str, real: set[str]) -> bool:
    return not shingles(text).isdisjoint(real)


def has_entity(text: str) -> bool:
    """A real-looking identifier: placeholders only are allowed."""
    plain = _PLACEHOLDER.sub(" ", text)
    if _LONG_DIGITS.search(plain) or "@" in plain:
        return True
    return bool(extract_entities([Turn("scammer", plain, "", {})]))


def wrong_language(text: str, language: str) -> bool:
    plain = _PLACEHOLDER.sub(" ", text)
    deva, latin = len(_DEVANAGARI.findall(plain)), len(_LATIN.findall(plain))
    if language == "hi":
        return deva == 0 or deva / (deva + latin) < config.GEN_DEVANAGARI_SHARE
    if deva:
        return True
    return detect_lang(plain) != language


def bad_length(text: str, bounds: tuple[int, int]) -> bool:
    return not bounds[0] <= len(text) <= bounds[1]


def is_meta(text: str) -> bool:
    return bool(_META.search(text))


def near_duplicate(text: str, seen: list[set[str]]) -> bool:
    """Word-set Jaccard at or above GEN_NEAR_DUP_JACCARD against any kept line.

    ponytail: linear scan, about 2,000 lines per language; MinHash if this set grows 10x.
    """
    new = set(words(text))
    if not new:
        return True
    limit = config.GEN_NEAR_DUP_JACCARD
    return any(len(new & old) >= limit * len(new | old) for old in seen)


def first_failure(text: str, language: str, bounds: tuple[int, int], real: set[str]) -> str | None:
    """The name of the first failed gate that needs no other generated line."""
    if overlaps_real(text, real):
        return "real_overlap"
    if has_entity(text):
        return "entity"
    if wrong_language(text, language):
        return "language"
    if bad_length(text, bounds):
        return "length"
    if is_meta(text):
        return "advice_or_meta"
    return None


def load_briefs(path: Path) -> list[dict]:
    """Flatten the grouped brief file. Each brief gets a stable id from its text."""
    data = json.loads(path.read_text(encoding="utf-8"))
    briefs = []
    for group in data["groups"]:
        if unknown := set(group["moves"]) - set(MOVES):
            raise ValueError(f"unknown move(s) in briefs: {sorted(unknown)}")
        for text in group["briefs"]:
            briefs.append(
                {
                    "brief_id": "b_" + hashlib.sha256(text.encode()).hexdigest()[:10],
                    "text": text,
                    "kind": group["kind"],
                    "family": group.get("family"),
                    "stage": group.get("stage"),
                    "channel": group["channel"],
                    "moves": [m for m in MOVES if m in group["moves"]],
                    "topic": group.get("topic"),
                    "long": group.get("long", False),
                }
            )
    if len({b["brief_id"] for b in briefs}) != len(briefs):
        raise ValueError("two briefs have the same text")
    return briefs


def cost_by_provider(usage: dict[str, list[int]]) -> dict[str, float]:
    providers = {model: provider for provider, model in WRITERS.values()}
    out: dict[str, float] = {"anthropic": 0.0, "nebius": 0.0}
    for model, (_, tokens_in, tokens_out) in usage.items():
        price_in, price_out = config.GEN_PRICES_PER_MTOK[model]
        out[providers[model]] += (tokens_in * price_in + tokens_out * price_out) / 1e6
    return out


def _add_usage(a: dict, b: dict) -> dict:
    return {
        m: [x + y for x, y in zip(a.get(m, [0, 0, 0]), b.get(m, [0, 0, 0]), strict=True)]
        for m in {*a, *b}
    }


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class Cells:
    """Accepted counts per cell and writer. A cell is (move | "none" | "genuine", language)."""

    def __init__(self) -> None:
        self.count: Counter = Counter()

    @staticmethod
    def keys(kind: str, moves: list[str], language: str) -> list[tuple[str, str]]:
        if kind != "move":
            return [(kind, language)]
        return [(move, language) for move in moves]

    @staticmethod
    def target(cell: str, heldout: bool) -> int:
        if heldout:
            return config.GEN_HELDOUT_PER_CELL
        if cell == "none":
            return config.GEN_NONE_PER_LANG
        if cell == "genuine":
            return config.GEN_GENUINE_PER_LANG
        return config.GEN_PER_CELL

    def wanted(self, brief: dict, language: str, writer: str) -> bool:
        """True while some cell of the brief has room for this writer (half a cell each)."""
        heldout = writer in HELDOUT_WRITERS
        share = 1 if heldout else 2  # two main writers per run
        return any(
            self.count[(cell, lang, writer)] < self.target(cell, heldout) // share
            for cell, lang in self.keys(brief["kind"], brief["moves"], language)
        )

    def add(self, brief_kind: str, moves: list[str], language: str, writer: str) -> None:
        for cell, lang in self.keys(brief_kind, moves, language):
            self.count[(cell, lang, writer)] += 1


def build_report(out: Path, usage: dict, errors: Counter, prompts: list[str]) -> dict:
    """Counts from the output files, so a resumed run reports everything."""
    records = [r for n in (TRAIN, HELDOUT, REJECTED, NEGATIVES) for r in _read_jsonl(out / n)]
    cells: Counter = Counter()
    by_writer: dict[str, Counter] = {}
    confusions: Counter = Counter()
    gates: Counter = Counter()
    for r in records:
        stats = by_writer.setdefault(r["writer"], Counter())
        stats["lines"] += 1
        if r["labelled_moves"] is not None:
            stats["labelled"] += 1
            stats["label_equal"] += r["labelled_moves"] == r["moves"]
        if r["rejected_by"]:
            gates[r["rejected_by"]] += 1
            if r["rejected_by"] == "label_mismatch":
                want = "+".join(r["moves"]) or "none"
                got = "+".join(r["labelled_moves"]) or "none"
                confusions[f"{want} -> {got}"] += 1
            continue
        stats["accepted"] += 1
        suffix = "heldout" if r["writer"] in HELDOUT_WRITERS else r["writer"]
        for cell, language in Cells.keys(r["kind"], r["moves"], r["language"]):
            cells[f"{cell}|{language}|{suffix}"] += 1
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "synthetic",
        "prompts": prompts,
        "cells": dict(sorted(cells.items())),
        "writers": {
            w: {
                **c,
                "acceptance_rate": round(c["accepted"] / c["lines"], 3),
                "labeller_agreement": round(c["label_equal"] / max(c["labelled"], 1), 3),
            }
            for w, c in by_writer.items()
        },
        "gate_rejections": dict(gates.most_common()),
        "top_disagreements": dict(confusions.most_common(20)),
        "usage": usage,
        "requests": sum(u[0] for u in usage.values()),
        "cost_usd": {p: round(c, 4) for p, c in cost_by_provider(usage).items()},
        "call_errors": dict(errors),
    }


def split_of(brief_id: str) -> str:
    """Every line of one brief lands on the same side."""
    point = int(hashlib.sha256(brief_id.encode()).hexdigest()[:8], 16) / 2**32
    if point < config.GEN_CALIB_SHARE:
        return "calib"
    return "eval" if point < config.GEN_CALIB_SHARE + config.GEN_EVAL_SHARE else "train"


def export_tagger(out: Path, prompts: list[str]) -> Counter:
    """Write <out>/tagger/{train,calib,eval}.jsonl for `python -m tagger.train --data`.

    Split by brief, so no brief has lines on both sides. Held-out writer lines are excluded.
    """
    folder = out / "tagger"
    folder.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[str]] = {"train": [], "calib": [], "eval": []}
    for record in _read_jsonl(out / TRAIN) + _read_jsonl(out / NEGATIVES):
        split = split_of(record["brief_id"])
        splits[split].append(json.dumps(record, ensure_ascii=False))
    for split, lines in splits.items():
        (folder / f"{split}.jsonl").write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")
    meta = {
        "seed_set": "synthetic-turns",
        "provenance": "synthetic, model-written and labelled",
        "generator_seed": 7,
        "prompts": prompts,
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return Counter({split: len(lines) for split, lines in splits.items()})
