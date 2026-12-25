"""Outsider-style set (evaluation.md 2.2, table S3): simulated, self-authored.

The doc proposes `data/outsider/` and does not define a file format or the number of items
(20 is "to be confirmed"). Assumed here: `data/outsider/*.json(l)` or `data/outsider.jsonl`,
one record per conversation in the gold item format, labelled after writing, with
`source: "simulated"`.
"""

from __future__ import annotations

from pathlib import Path

from bench.answers import Answers
from bench.metrics import Row
from bench.realeval import evaluate_records
from tools import seed_gold

OUTSIDER_ROOT = Path(__file__).resolve().parents[1] / "data"  # holds `outsider/`
PREFIX = "outsider_style(self-authored);"


def evaluate_outsider(
    store: object, tagger: object, *, run_id: str, seed: int, root: str | Path | None = None,
    answers: Answers | None = None,
) -> list[Row]:  # fmt: skip
    loaded = seed_gold.load_split("outsider", root or OUTSIDER_ROOT)
    records = [r for r in loaded if r.get("source") == "simulated"]
    if not records:
        print("outsider-style (simulated, self-authored): n=0, not measured")
        return []
    return evaluate_records(
        records,
        store,
        tagger,
        run_id=run_id,
        seed=seed,
        source="simulated",
        prefix=PREFIX,
        answers=answers,
    )
