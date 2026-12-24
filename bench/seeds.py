"""Saved per-seed results, and the mean over seeds with its band (evaluation.md section 9).

Next-step accuracy: bootstrap over the sessions of all seeds. Other per-round figures have
no per-session values, so they are the plain mean with the range across seeds as the band.
Only simulated rows are ever saved or averaged here.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from bench.experiments import make_row, paired_difference
from bench.metrics import MEAN_SEED, Row, bootstrap


def _path(out_dir: Path, condition: str, seed: int, sessions: int | str) -> Path:
    return out_dir / f"seed_{condition}_s{seed}_n{sessions}.json"


def save(
    out_dir: Path, condition: str, seed: int, sessions: int,
    rows: Sequence[Row], by_round: dict,
) -> None:  # fmt: skip
    """Rows of one condition and seed (baselines included), and its hits by round."""
    if any(r.source != "simulated" for r in rows):
        raise ValueError("only simulated rows are saved for averaging")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {"rows": [asdict(r) for r in rows], "hits": by_round}
    _path(out_dir, condition, seed, sessions).write_text(json.dumps(data), encoding="utf-8")


def _load(out_dir: Path, condition: str, seed: int, sessions: int | str = "*") -> dict | None:
    found = sorted(out_dir.glob(_path(out_dir, condition, seed, sessions).name))
    if len(found) > 1:
        raise ValueError(f"{condition} seed {seed}: saved runs of different sizes; remove one")
    return json.loads(found[0].read_text(encoding="utf-8")) if found else None


def final_hits(out_dir: Path, condition: str, seed: int, sessions: int) -> dict | None:
    data = _load(out_dir, condition, seed, sessions)
    return data["hits"][max(data["hits"])] if data and data["hits"] else None


def aggregate(
    out_dir: Path, conditions: Sequence[str], seed_list: Sequence[int], run_id: str
) -> list[Row]:
    """Mean rows (seed -1) for every condition that has all the seeds saved."""
    rows: list[Row] = []
    finals: dict[str, dict] = {}
    listed = ",".join(map(str, seed_list))
    for condition in conditions:
        runs = [_load(out_dir, condition, seed) for seed in seed_list]
        if not all(runs):
            print(f"{condition}: not averaged, a seed is missing")
            continue
        series: dict[tuple[str, str], list[dict]] = {}
        for run in runs:
            for r in run["rows"]:
                if r["source"] != "simulated":
                    raise ValueError(f"{condition}: a saved row is not simulated; not averaged")
                series.setdefault((r["condition"], r["metric"]), []).append(r)
        for (name, metric), group in series.items():
            if len(group) != len(seed_list):
                continue
            base, _, tag = metric.partition("@")
            column = {"next_top1": 0, "next_top3": 1}.get(base)
            n = sum(r["n"] for r in group)
            if name == condition and column is not None and tag:
                pairs = [(h[column], h[2]) for run in runs for h in run["hits"][tag].values()]
                rng = random.Random(f"mean:{listed}:{name}:{metric}")
                value, low, high = bootstrap(pairs, rng)
                how = "bootstrap over sessions"
            else:
                values = [r["value"] for r in group]
                value, low, high = sum(values) / len(values), min(values), max(values)
                how = "range across seeds"
            label = f"{name};mean of seeds {listed}; {how}"
            rows.append(make_row(run_id, MEAN_SEED, label, metric, value, n, low, high))
        merged: dict = {}
        for run in runs:
            merged |= run["hits"][max(run["hits"])]
        finals[condition] = merged
    if {"shared_on", "shared_off"} <= set(finals):
        rows += paired_difference(finals["shared_on"], finals["shared_off"], run_id, MEAN_SEED)
    return rows
