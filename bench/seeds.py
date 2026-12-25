"""Saved per-seed results, and the mean over seeds with its band (evaluation.md section 9).

Next-step accuracy: bootstrap over the sessions of all seeds. Other per-round figures have
no per-session values, so they are the plain mean with the range across seeds as the band.
Only simulated rows are ever saved or averaged here.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from bench.compare import missing_mass_difference, paired_difference
from bench.metrics import MEAN_SEED, Row, bootstrap, make_row


def _path(out_dir: Path, condition: str, seed: int, sessions: int | str) -> Path:
    return out_dir / f"seed_{condition}_s{seed}_n{sessions}.json"


def save(
    out_dir: Path, condition: str, seed: int, sessions: int,
    rows: Sequence[Row], by_round: dict, session_ids: Sequence[str] = (),
    groups: list | None = None, prompts: Sequence[str] = (),
) -> None:  # fmt: skip
    """Rows of one condition and seed (baselines included), and its hits by round."""
    if any(r.source != "simulated" for r in rows):
        raise ValueError("only simulated rows are saved for averaging")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "rows": [asdict(r) for r in rows],
        "hits": by_round,
        "session_ids": list(session_ids),
        "groups": groups or [],
        "prompts": list(prompts),
    }
    _path(out_dir, condition, seed, sessions).write_text(json.dumps(data), encoding="utf-8")


def _load(out_dir: Path, condition: str, seed: int, sessions: int | str = "*") -> dict | None:
    found = sorted(out_dir.glob(_path(out_dir, condition, seed, sessions).name))
    if len(found) > 1:
        raise ValueError(f"{condition} seed {seed}: saved runs of different sizes; remove one")
    return json.loads(found[0].read_text(encoding="utf-8")) if found else None


def check_isolation(out_dir: Path, condition: str, seed: int, session_ids: set[str]) -> None:
    """No conversation of another saved condition may sit in this store (evaluation.md 9)."""
    for path in out_dir.glob(f"seed_*_s{seed}_n*.json"):
        if path.name.startswith(f"seed_{condition}_s"):
            continue
        saved = json.loads(path.read_text(encoding="utf-8")).get("session_ids", [])
        if session_ids & set(saved):
            raise RuntimeError(f"{condition}: the store holds sessions of another condition")


def saved_rows(out_dir: Path, conditions: Sequence[str], seed_list: Sequence[int]) -> list[Row]:
    """The per-seed rows as they were saved, so that every seed is reported."""
    runs = [_load(out_dir, c, s) for c in conditions for s in seed_list]
    return [Row(**r) for run in runs if run for r in run["rows"]]


def differences(out_dir: Path, seed: int, run_id: str, sessions: int | str = "*") -> list[Row]:
    """shared_on minus each other condition, from the saved files of one seed."""
    on = _load(out_dir, "shared_on", seed, sessions)
    rows: list[Row] = []
    for other in ("shared_off", "uniform"):
        second = _load(out_dir, other, seed, sessions)
        if not (on and second and on["hits"] and second["hits"]):
            continue
        name = f"shared_on-minus-{other}"
        rows += paired_difference(
            on["hits"][max(on["hits"])], second["hits"][max(second["hits"])], run_id, seed, name
        )
        rows += missing_mass_difference(on["groups"], second["groups"], run_id, seed, name)
    return rows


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
        # prompts.md 9.2: runs with different prompt versions are not compared silently.
        differ = len({tuple(run.get("prompts", [])) for run in runs}) > 1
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
            if differ:
                how += "; prompt versions differ between seeds"
            label = f"{name};mean of seeds {listed}; {how}"
            rows.append(make_row(run_id, MEAN_SEED, label, metric, value, n, low, high))
        merged: dict = {}
        for run in runs:
            merged |= run["hits"][max(run["hits"])]
        finals[condition] = merged
    for other in ("shared_off", "uniform"):
        if {"shared_on", other} <= set(finals):
            name = f"shared_on-minus-{other}"
            diff = paired_difference(finals["shared_on"], finals[other], run_id, MEAN_SEED, name)
            rows += [replace(r, condition=f"{name};mean of seeds {listed}") for r in diff]
    return rows
