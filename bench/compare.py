"""Differences between two conditions, with their intervals (evaluation.md 7.1, 9 step 9)."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

from bench.metrics import Row, bootstrap, make_row
from core import config, coverage
from core._chain import top_move
from core.types import Session


def sightings(sessions: Sequence[Session]) -> list[coverage.Sighting]:
    out = []
    for s in sessions:
        chain = [m for t in s.turns if t.speaker != "target" if (m := top_move(t))]
        out += [
            coverage.Sighting((s.family_hint, a, b), s.session_id, s.propensity)
            for a, b in zip(chain, chain[1:], strict=False)
        ]
    return out


def paired_difference(
    first: dict, second: dict, run_id: str, seed: int,
    condition: str = "shared_on-minus-shared_off", source: str = "simulated",
) -> list[Row]:  # fmt: skip
    """`first` minus `second` on the same sessions and the same resamples."""
    rows = []
    common = sorted(set(first) & set(second))
    if not common:
        return rows
    for k, name in ((0, "next_top1"), (1, "next_top3")):
        pairs = [(first[s][k] - second[s][k], first[s][2]) for s in common]
        value, low, high = bootstrap(pairs, random.Random(f"{seed}:diff:{name}"))
        n = sum(first[s][2] for s in common)
        rows.append(make_row(run_id, seed, condition, name, value, n, low, high, source=source))
    return rows


def coverage_groups(sessions: Sequence[Session], shared: bool) -> list[list[list]]:
    """Sightings as [transition, session_id, propensity]; one group per separate model."""
    sessions = [s for s in sessions if s.family_hint and s.assign_id]
    if shared:
        parts = [sessions]
    else:
        decoys = sorted({s.decoy_id for s in sessions})
        parts = [[s for s in sessions if s.decoy_id == d] for d in decoys]
    return [[[list(x.transition), x.session_id, x.propensity] for x in sightings(p)] for p in parts]


def missing_mass_difference(
    first: list, second: list, run_id: str, seed: int, condition: str
) -> list[Row]:
    """Difference of the final missing mass, resampling sessions on both sides.

    Takes `coverage_groups` output. The interval is re-centred on the estimate for the
    reason given in core/coverage.py.
    """
    if not any(first) or not any(second):
        return []
    rng = random.Random(f"{seed}:{condition}:missing_mass")

    def split(groups: list) -> list[list[list]]:
        out = []
        for group in groups:
            by_session: dict[str, list] = {}
            for transition, session_id, propensity in group:
                seen = coverage.Sighting(tuple(transition), session_id, propensity)
                by_session.setdefault(session_id, []).append(seen)
            out.append(list(by_session.values()))
        return out

    def mean_mass(groups: list, resample: bool) -> float:
        values = []
        for drawn in groups:
            if resample and drawn:
                # missing_mass counts once per session id, so each drawn copy needs its own
                drawn = [
                    [
                        coverage.Sighting(x.transition, f"{x.session_id}#{i}", x.propensity)
                        for x in part
                    ]
                    for i, part in enumerate(rng.choices(drawn, k=len(drawn)))
                ]
            flat = [x for part in drawn for x in part]
            values.append(coverage.missing_mass(flat, rng, n_boot=1)[0])
        return sum(values) / len(values)

    a, b = split(first), split(second)
    value = mean_mass(a, False) - mean_mass(b, False)
    reps = np.array(
        [mean_mass(a, True) - mean_mass(b, True) for _ in range(config.BOOTSTRAP_SAMPLES)]
    )
    tail = (1 - config.CI_LEVEL) / 2
    low, high = np.quantile(reps, [tail, 1 - tail]) - reps.mean() + value
    n = len({x[1] for g in (*first, *second) for x in g})
    return [make_row(run_id, seed, condition, "missing_mass", value, n,
                     min(float(low), value), max(float(high), value))]  # fmt: skip
