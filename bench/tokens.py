"""Cost per lookup: tokens retrieved from memory (evaluation.md 6.2, performance.md 5.2)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence

import numpy as np

from bench.metrics import Row, count_tokens, make_row
from core.script_model import Counts, to_rows


def savings_rows(run_id: str, seed: int, condition: str, searched: Sequence) -> list[Row]:
    """Meko's own `token_savings` for the search, one row per numeric field and datapack.

    Where the store returns none, a row says so; no figure is filled in.
    """
    rows, silent = [], 0
    for meta in searched:
        found = list(_numbers(meta.token_savings or {}))
        silent += not found
        named = f"{condition};datapack={meta.datapack}"
        rows += [
            make_row(run_id, seed, named, f"meko_token_savings.{key}", value, 1)
            for key, value in found
        ]
    if silent or not searched:
        rows.append(make_row(run_id, seed, f"{condition};token_savings not returned",
                             "searches_without_token_savings", silent or 1,
                             len(searched) or 1))  # fmt: skip
    return rows


def _numbers(data: dict, prefix: str = "") -> Iterator[tuple[str, float]]:
    for key, value in data.items():
        if isinstance(value, dict):
            yield from _numbers(value, f"{prefix}{key}.")
        elif isinstance(value, int | float):
            yield f"{prefix}{key}", float(value)


def context_tokens(counts: Counts, family: str, evidence: Sequence[str] = ()) -> int:
    """Tokens one lookup loads from memory for a family, serialised as the checker gets it:
    shared edge rows, start rows and evidence ids (performance.md 5.2)."""
    rows = to_rows(counts)
    edges = [r for r in rows["edge"] if r["family_id"] == family and r["shared_count"]]
    starts = [r for r in rows["start"] if r["family_id"] == family]
    return count_tokens(json.dumps([edges, starts, sorted(evidence)]))


def token_rows(
    run_id: str, seed: int, condition: str, metric: str, values: Sequence[float],
    source: str = "simulated",
) -> list[Row]:  # fmt: skip
    """Median and p95 of a per-lookup figure (performance.md 5.2)."""
    rows = []
    for q in (50, 95):
        value = float(np.percentile(values, q))
        rows.append(make_row(run_id, seed, condition, f"{metric}_p{q}", value, len(values),
                             source=source))  # fmt: skip
    return rows
