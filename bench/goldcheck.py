"""Checks on the gold set itself: redaction misses, source mix, annotation agreement.

Bench only, because it reads the test split. Only counts and scores leave this module.
(evaluation.md 3, 4.2 and 11)
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from bench.metrics import Row, make_row
from bench.realeval import hard_negatives
from core import config
from core.entities import extract_entities
from core.taxonomy import MOVES
from core.types import Turn
from tools import seed_gold


def krippendorff_alpha(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    """1 - D_o / D_e for two passes on a yes/no label; None when it is undefined."""
    n = 2 * len(pairs)
    ones = sum(a + b for a, b in pairs)
    if not pairs or ones in (0, n):
        return None
    observed = sum(a != b for a, b in pairs) / len(pairs)
    expected = 2 * ones * (n - ones) / (n * (n - 1))
    return 1 - observed / expected


def redaction_misses(records: Sequence[dict]) -> tuple[int, int]:
    """(entity hits left in the text, turns scanned). Every speaker's turn is scanned."""
    turns = [Turn("scammer", t["text"], "", {}) for r in records for t in r.get("turns", [])]
    return sum(len(extract_entities([t])) for t in turns), len(turns)


def _agreement_rows(records: Sequence[dict], run_id: str, seed: int) -> list[Row]:
    """Turns that carry both original passes as `moves_a` and `moves_b` (assumed field names)."""
    turns = [t for r in records for t in r.get("turns", []) if "moves_a" in t and "moves_b" in t]
    if not turns:
        print("real annotation agreement: no turn holds two passes, not measured")
        return []
    rows = []
    for move in MOVES:
        pairs = [(move in t["moves_a"], move in t["moves_b"]) for t in turns]
        positives = sum(a or b for a, b in pairs)
        few = positives < config.BENCH_ALPHA_MIN_POSITIVES
        condition = "annotation;too few positives" if few else "annotation"
        rows.append(make_row(run_id, seed, condition, f"alpha_positive_turns.{move}", positives,
                             len(turns), source="real"))  # fmt: skip
        alpha = krippendorff_alpha(pairs)
        if alpha is None:
            print(f"real alpha {move}: too few positives, undefined")
            continue
        rows.append(make_row(run_id, seed, condition, f"krippendorff_alpha.{move}", alpha,
                             len(turns), source="real"))  # fmt: skip
    return rows


def gold_rows(run_id: str, seed: int, gold_dir: str | Path) -> list[Row]:
    """Rows about the real gold set: all splits for redaction and agreement, test for the mix."""
    splits = {
        name: [r for r in seed_gold.load_split(name, gold_dir) if r.get("source") == "real"]
        for name in ("train", "calib", "test")
    }
    everything = [r for part in splits.values() for r in part]
    if not everything:
        return []
    # Real hard negatives must be redacted too (evaluation.md 2.3 and 3).
    misses, scanned = redaction_misses(everything + hard_negatives(gold_dir))
    rows = [make_row(run_id, seed, "gold;all splits", "redaction_misses", misses, scanned,
                     source="real")]  # fmt: skip
    if misses:
        print(f"WARNING: {misses} unredacted entity hits in the gold set")
    test = splits["test"]
    for key in ("fidelity", "lang", "family"):
        for value, count in sorted(Counter(r.get(key, "unstated") for r in test).items()):
            rows.append(make_row(run_id, seed, "gold;test mix", f"items.{key}.{value}", count,
                                 len(test), source="real"))  # fmt: skip
    if origins := {r["origin_id"] for r in test if r.get("origin_id")}:  # section 11: the mix
        rows.append(make_row(run_id, seed, "gold;test mix", "items.origins", len(origins),
                             len(test), source="real"))  # fmt: skip
    return rows + _agreement_rows(everything, run_id, seed)
