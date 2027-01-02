"""Exploration maths (technical-doc section 5.6) and coverage estimate (section 5.7).

Pure functions: every random draw comes from a passed-in ``random.Random``.

An arm is a (move, response_class) pair. Its Beta posterior is over "the next
session from here reveals a transition not seen before". An arm absent from a
table is at the prior.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Hashable, Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np

from core import config
from core.taxonomy import MOVES, RESPONSE_CLASSES
from core.types import SCHEMA_VERSION, Move, ResponseClass, check_schema_version

Arm = tuple[Move, ResponseClass]
ArmTable = Mapping[Arm, tuple[float, float]]  # arm -> (alpha, beta), one family
Posteriors = dict[str, dict[Arm, tuple[float, float]]]  # family id -> arm table

ARMS: tuple[Arm, ...] = tuple((m, r) for m in MOVES for r in RESPONSE_CLASSES)
_PRIOR = (config.THOMPSON_ALPHA0, config.THOMPSON_BETA0)


class Sighting(NamedTuple):
    """One observed scammer transition, as the coverage estimate sees it."""

    transition: Hashable  # e.g. (family_id, from_move, to_move, response_class)
    session_id: str
    propensity: float  # probability of the assignment that produced the session


class Gap(NamedTuple):
    arm: Arm
    reason: str


def update_posteriors(posteriors: Posteriors, family: str, arm: Arm, found_new: bool) -> Posteriors:
    """Return a new table with one session's outcome counted on (family, arm)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    arms = dict(posteriors.get(family, {}))
    alpha, beta = arms.get(arm, _PRIOR)
    arms[arm] = (alpha + 1, beta) if found_new else (alpha, beta + 1)
    return {**posteriors, family: arms}


def posteriors_to_dict(posteriors: Posteriors) -> dict[str, Any]:
    """JSON-serialisable form. Arms are written as "move|response_class"."""
    return {
        "schema_version": SCHEMA_VERSION,
        "families": {
            family: {f"{m}|{r}": [a, b] for (m, r), (a, b) in arms.items()}
            for family, arms in posteriors.items()
        },
    }


def posteriors_from_dict(data: Mapping[str, Any]) -> Posteriors:
    check_schema_version(data["schema_version"])
    return {
        family: {tuple(key.split("|")): (a, b) for key, (a, b) in arms.items()}
        for family, arms in data["families"].items()
    }


def _candidates(allowed: Collection[Arm] | None) -> list[Arm]:
    """Allowed arms in taxonomy order, so a seed gives the same result every run."""
    if allowed is None:
        return list(ARMS)
    unknown = set(allowed) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    candidates = [arm for arm in ARMS if arm in allowed]
    if not candidates:
        raise ValueError("no arm is allowed")
    return candidates


def _thompson_draw(arms: ArmTable, candidates: list[Arm], rng: random.Random) -> Arm:
    return max(candidates, key=lambda arm: rng.betavariate(*arms.get(arm, _PRIOR)))


def propensity_vector(
    arms: ArmTable,
    rng: random.Random,
    allowed: Collection[Arm] | None = None,
    n_samples: int = config.PROPENSITY_SAMPLES,
) -> dict[Arm, float]:
    """Estimated Thompson choice probability per allowed arm (unfloored, sums to 1)."""
    candidates = _candidates(allowed)
    hits = dict.fromkeys(candidates, 0)
    for _ in range(n_samples):
        hits[_thompson_draw(arms, candidates, rng)] += 1
    return {arm: n / n_samples for arm, n in hits.items()}


def choose_assignment(
    posteriors: ArmTable,
    rng: random.Random,
    allowed: Collection[Arm] | None = None,
) -> tuple[Move, ResponseClass, float]:
    """Thompson sampling over one family's arms. ``allowed`` is the persona filter."""
    arm = _thompson_draw(posteriors, _candidates(allowed), rng)
    estimate = propensity_vector(posteriors, rng, allowed)[arm]
    return (*arm, max(estimate, config.PROPENSITY_FLOOR))


def choose_uniform(
    rng: random.Random, allowed: Collection[Arm] | None = None
) -> tuple[Move, ResponseClass, float]:
    """Uniform-random baseline, with its exact propensity."""
    candidates = _candidates(allowed)
    return (*rng.choice(candidates), 1 / len(candidates))


def missing_mass(
    observations: Iterable[Sighting],
    rng: random.Random,
    n_boot: int = config.BOOTSTRAP_SAMPLES,
) -> tuple[float, tuple[float, float]]:
    """Good-Turing missing mass with self-normalised inverse-propensity weights.

    A transition counts once per session (incidence): repeats inside one chat are
    not independent sightings, so a singleton is a transition seen in one session.

    Returns (estimate, (ci_low, ci_high)). With no observations nothing has been
    seen, so the result is 1.0 with a zero-width interval.

    The interval is a bootstrap over sessions. A resampled session repeats its
    own singletons, which pushes every replicate below the estimate, so the
    percentile interval is re-centred on the estimate and clipped to [0, 1].
    """
    obs = list(observations)
    if not all(0 < o.propensity <= 1 for o in obs):
        raise ValueError("propensity must be in (0, 1]")
    if not obs:
        return 1.0, (1.0, 1.0)
    obs = list({(o.transition, o.session_id): o for o in obs}.values())

    keys: dict[Hashable, int] = {}
    sessions: dict[str, int] = {}
    key_of = np.array([keys.setdefault(o.transition, len(keys)) for o in obs])
    session_of = np.array([sessions.setdefault(o.session_id, len(sessions)) for o in obs])
    weight = 1 / np.maximum([o.propensity for o in obs], config.PROPENSITY_FLOOR)

    def ratio(times_drawn: np.ndarray) -> float:
        mult = times_drawn[session_of]
        singleton = np.bincount(key_of, weights=mult)[key_of] == 1
        total = weight * mult
        return float(total[singleton].sum() / total.sum())

    n = len(sessions)
    estimate = ratio(np.ones(n))
    replicates = np.array(
        [ratio(np.bincount(rng.choices(range(n), k=n), minlength=n)) for _ in range(n_boot)]
    )
    tail = (1 - config.CI_LEVEL) / 2
    bounds = np.quantile(replicates, [tail, 1 - tail]) - replicates.mean() + estimate
    low, high = np.clip(bounds, 0, 1)
    # min/max: keep the estimate inside even for a very skewed set of replicates.
    return estimate, (min(float(low), estimate), max(float(high), estimate))


def gap_list(posteriors: ArmTable, allowed: Collection[Arm] | None = None) -> list[Gap]:
    """Arms from least to most explored; ties go to the higher posterior mean."""

    def rank(arm: Arm) -> tuple[float, float]:
        alpha, beta = posteriors.get(arm, _PRIOR)
        return alpha + beta, -alpha / (alpha + beta)

    gaps = []
    for arm in sorted(_candidates(allowed), key=rank):
        alpha, beta = posteriors.get(arm, _PRIOR)
        found = round(alpha - config.THOMPSON_ALPHA0)
        tried = found + round(beta - config.THOMPSON_BETA0)
        history = (
            f"tried {tried} time(s), {found} revealed a new transition" if tried else "never tried"
        )
        gaps.append(Gap(arm, f"{arm[0]} answered with {arm[1]}: {history}"))
    return gaps
