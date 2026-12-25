"""Saved transcripts, so that simulated figures recompute without rerunning a model.

One file per condition and seed: conversations, promotions, evaluation items and the
truth graph (evaluation.md 9 step 7 and 13). Simulated data only.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from bench.experiments import evaluate_condition
from bench.metrics import EvalTurn, Item, Row
from core.types import SCHEMA_VERSION, Observation, Session, from_dict, to_dict


def save(
    out_dir: Path, condition: str, seed: int, rounds: int, store: object,
    items: Sequence[Item], truth: set,
) -> Path:  # fmt: skip
    sessions = store.list_conversations()
    if any(s.source != "simulated" for s in sessions):
        raise ValueError("only simulated conversations are saved by the harness")
    data = {
        "schema_version": SCHEMA_VERSION,
        "condition": condition,
        "seed": seed,
        "rounds": rounds,
        "sessions": [to_dict(s) for s in sessions],
        "shared": [to_dict(o) for o in store.list_observations(status="shared")],
        "promoted_round": store.promoted_round,
        "items": [
            [i.session_id, i.family, [[t.text, t.top, sorted(t.truth)] for t in i.turns]]
            for i in items
        ],
        "truth": sorted(truth),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"transcripts_{condition}_s{seed}_n{len(sessions)}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class _Replay:
    """The reads `evaluate_condition` makes, answered from a saved file."""

    def __init__(self, data: dict) -> None:
        self.sessions = [from_dict(Session, s) for s in data["sessions"]]
        self.shared = [from_dict(Observation, o) for o in data["shared"]]
        self.promoted_round = data["promoted_round"]

    def list_conversations(self) -> list[Session]:
        return self.sessions

    def list_observations(self, status: str) -> list[Observation]:
        return self.shared

    def search(self, query: str) -> list:
        return []  # search results are not saved; its token row is left out


def stored(out_dir: Path, conditions: Sequence[str], seeds: Sequence[int], size: int) -> list[Path]:
    """One saved file per condition and seed, the closest to `size` sessions; [] if any is
    missing. Only runs with a real model are ever saved (dry runs write to a temporary folder).
    """
    found = []
    for condition in conditions:
        for seed in seeds:
            files = list(out_dir.glob(f"transcripts_{condition}_s{seed}_n*.json"))
            if not files:
                return []
            found.append(min(files, key=lambda p: (abs(int(p.stem.rsplit("_n", 1)[1]) - size), p)))
    return found


def recompute(path: str | Path, run_id: str = "recomputed") -> list[Row]:
    """The ablation rows of one saved file; `bench.replay` rebuilds everything else."""
    return evaluate(path, run_id)[0]


def evaluate(path: str | Path, run_id: str) -> tuple[list[Row], dict, _Replay, list[Item]]:
    """Ablation rows, hits by round, and the saved conversations and items behind them."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = [
        Item(sid, family, tuple(EvalTurn(text, top, frozenset(t)) for text, top, t in turns))
        for sid, family, turns in data["items"]
    ]
    replayed = _Replay(data)
    rows, by_round = evaluate_condition(
        replayed, data["condition"], run_id=run_id, seed=data["seed"],
        rounds=data["rounds"], items=items, truth={tuple(x) for x in data["truth"]},
    )  # fmt: skip
    live_only = ("search_tokens_per_lookup", "searches_without_token_savings", "meko_token")
    kept = [r for r in rows if not r.metric.startswith(live_only)]
    return kept, by_round, replayed, items
