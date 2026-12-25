"""Write the bootstrap set data/seed/{train,calib,eval}.jsonl.

This is a SYNTHETIC, SELF-AUTHORED SEED SET. It is not the gold set, it must never be
described as real data, and every number measured on it is a synthetic number.

It exists only so the pipeline runs end to end before any real transcript is labelled.
Every line comes from the templates in tools/seed_lines_*.py, written from the public
definition of each move; nothing outside the repository is read. They were
written by a model that had also seen the negatives set and the Appendix A forward, so
those are not a clean holdout.

Training, calibration and the held-out split `eval` use different templates. `eval` is
never fitted on, but the same author wrote it, so it flatters the tagger. Generation is
seeded and offline.

    python -m tools.make_seed_set [--seed 7] [--out data/seed]
"""

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from tagger.normalise import normalise
from tools import (
    seed_lines_en,
    seed_lines_eval_en,
    seed_lines_eval_hi,
    seed_lines_eval_hl,
    seed_lines_extra_en,
    seed_lines_extra_hi,
    seed_lines_extra_hl,
    seed_lines_hi,
    seed_lines_hl,
    seed_lines_more_en,
    seed_lines_more_hi,
    seed_lines_more_hl,
    seed_lines_near_en,
    seed_lines_near_hi,
    seed_lines_near_hl,
)

_REPO = Path(__file__).resolve().parents[1]
SEED_SET = "dv-seed-templates-v4"
PROVENANCE = "synthetic, self-authored"

SPLITS = ("train", "calib", "eval")
# Per language: slots and first templates, extra templates, held-out templates.
SOURCES: dict[str, tuple[ModuleType, ModuleType, ModuleType]] = {
    "en": (seed_lines_en, seed_lines_extra_en, seed_lines_eval_en),
    "hi": (seed_lines_hi, seed_lines_extra_hi, seed_lines_eval_hi),
    "hi-Latn": (seed_lines_hl, seed_lines_extra_hl, seed_lines_eval_hl),
}
# Wider phrasing of every move, for training and calibration only.
WIDER = {"en": seed_lines_more_en, "hi": seed_lines_more_hi, "hi-Latn": seed_lines_more_hl}
# Per split: renderings of each move template, and multi-move messages per language.
_VARIANTS = {"train": 2, "calib": 2, "eval": 1}
_COMBOS = {"train": 60, "calib": 20, "eval": 10}
_NONE_RATIO = 2  # no-move lines per line of the most frequent move
# The annotation guide's near misses: every one is rendered, not left to the random draw.
NEAR = {"en": seed_lines_near_en, "hi": seed_lines_near_hi, "hi-Latn": seed_lines_near_hl}


def _record(text: str, moves: list[str], lang: str) -> dict:
    return {"text": text, "moves": moves, "lang": lang, "source": "synthetic_seed"}


def _lines(block: str) -> list[str]:
    return [line for line in block.splitlines() if line]


def near_misses(lang: str, split: str) -> list[str]:
    return _lines(NEAR[lang].NEAR.split("\n--\n")[SPLITS.index(split)])


def templates(lang: str, move: str | None, split: str) -> list[str]:
    """One split's templates for a move, or for the no-move lines when `move` is None."""
    base, extra, held_out = SOURCES[lang]
    if move is None:
        return _lines(extra.NONE.split("\n--\n")[SPLITS.index(split)])
    if split == "eval":
        return _lines(held_out.MOVES[move])
    blocks = [base.MOVES[move], extra.MORE.get(move, "\n--\n"), WIDER[lang].MORE[move]]
    return [line for block in blocks for line in _lines(block.split("\n--\n")[SPLITS.index(split)])]


def _render(template: str, source: ModuleType, rng: random.Random) -> str:
    slots = {name: rng.choice(values) for name, values in source.SLOTS.items()}
    return rng.choice(source.OPENERS) + template.format(**slots)


class _Unique:
    """Records whose normalised text has not been seen in either split."""

    def __init__(self) -> None:
        self.seen: set[str] = set()

    def add(self, out: list[dict], text: str, moves: list[str], lang: str) -> bool:
        key = normalise(text).lower()
        if key in self.seen:
            return False
        self.seen.add(key)
        out.append(_record(text, moves, lang))
        return True


def _fill(
    out: list[dict], unique: _Unique, lang: str, split: str, rng: random.Random
) -> dict[str, list[str]]:
    """Single-move lines of one language; returns them per move."""
    source = SOURCES[lang][0]
    made: dict[str, list[str]] = {}
    for move in source.MOVES:
        for template in templates(lang, move, split):
            wanted = _VARIANTS[split]
            for _ in range(20):  # a redraw when a rendering repeats
                text = _render(template, source, rng)
                if wanted and unique.add(out, text, [move], lang):
                    made.setdefault(move, []).append(text)
                    wanted -= 1
    return made


def generate(split: str, unique: _Unique, rng: random.Random) -> list[dict]:
    """Single-move lines, multi-move messages, then at least as many no-move lines."""
    out: list[dict] = []
    for lang in SOURCES:
        singles = _fill(out, unique, lang, split, rng)
        made = 0
        while made < _COMBOS[split]:
            moves = rng.sample(sorted(singles), rng.choice((2, 3)))
            text = " ".join(rng.choice(singles[m]) for m in moves)
            made += unique.add(out, text, sorted(moves), lang)

    counts = Counter(m for r in out for m in r["moves"])
    target = _NONE_RATIO * max(counts.values())
    pools = {lang: templates(lang, None, split) for lang in SOURCES}
    made = 0
    for lang in SOURCES:
        for template in near_misses(lang, split):
            for _ in range(_VARIANTS[split]):
                made += unique.add(out, _render(template, SOURCES[lang][0], rng), [], lang)
    while made < target:
        lang = list(SOURCES)[made % len(SOURCES)]
        # Every third no-move message has two sentences, so length alone says nothing.
        parts = rng.sample(pools[lang], 2 if made % 3 == 2 else 1)
        text = " ".join(_render(p, SOURCES[lang][0], rng) for p in parts)
        made += unique.add(out, text, [], lang)
    return out


def build(seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """(train, calib, eval) records, no line in two of them."""
    rng = random.Random(seed)
    unique = _Unique()
    held_out, calib, train = (generate(s, unique, rng) for s in reversed(SPLITS))
    return train, calib, held_out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the synthetic seed set.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=_REPO / "data" / "seed")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in zip(SPLITS, build(args.seed), strict=True):
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        (args.out / f"{name}.jsonl").write_text(text, encoding="utf-8")
        print(f"{args.out / name}.jsonl: {len(records)} synthetic records")
    meta = {"seed_set": SEED_SET, "provenance": PROVENANCE, "generator_seed": args.seed}
    (args.out / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
