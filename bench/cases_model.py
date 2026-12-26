"""What the offline evaluation trains and predicts with: the script model and the baselines."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from bench.cases_data import Case
from core import config
from core._chain import moves_present, top_move
from core.align import align
from core.script_model import (
    Counts,
    from_rows,
    next_dist,
    predict_next,
    predict_next_from_set,
    session_transitions,
    update_counts,
)
from core.taxonomy import MOVES
from core.types import Session, Turn


@dataclass(frozen=True)
class Variant:
    """Evaluation-side switches. All off is the shipped behaviour."""

    open_ordered: bool = False  # one-step prefix uses the row of its top move
    uncut: bool = False  # name the full ranking: no PREDICT_MIN, no PREDICT_TOP_K
    is_start: bool = False  # tell align the prefix begins the conversation
    true_family: bool = False
    all_moves: bool = False  # train and advance on every move of a step


SHIPPED = Variant()


def _turn(step: dict[str, str]) -> Turn:
    probs = {m: config.BENCH_CASES_CONFIDENCE_PROB[c] for m, c in step.items()}
    return Turn("scammer", "", "en", probs)


def _session(case: Case) -> Session:
    # Response class and propensity are unknown for a news report: one constant for all.
    turns = [_turn(s) for s in case.steps]
    return Session(
        1, case.case_id, case.family, "case", "rc_comply", 1.0, turns, "timeout", "real",
        case.case_id, None,
    )  # fmt: skip


@dataclass(frozen=True)
class Trained:
    models: dict[str, Counts]  # family -> the counts, as align takes them
    counts: Counts
    previous: Counter  # (from, to) over all training cases
    frequent: Counter  # chain move -> turns


def train(cases: Sequence[Case]) -> Trained:
    counts = Counts()
    previous: Counter = Counter()
    frequent: Counter = Counter()
    for case in cases:
        session = _session(case)
        # A published case is treated as corroborated, else the model may not use it.
        counts = update_counts(counts, session, shared=True)
        previous.update((a, b) for a, b, _ in session_transitions(session))
        frequent.update(top_move(t) for t in session.turns)
    return Trained(dict.fromkeys(counts.edges, counts), counts, previous, frequent)


def train_all_moves(cases: Sequence[Case]) -> Trained:
    """As `train`, but every move counts. One step transition is still one observation,
    split evenly over its (from move, to move) pairs, so the backoff keeps its strength."""
    edges, starts = [], []
    previous: Counter = Counter()
    frequent: Counter = Counter()
    for case in cases:
        steps = [moves_present(_turn(s)) for s in case.steps]
        for moves in steps:
            frequent.update(moves)
        for m in steps[0] if steps else []:
            starts.append({"family_id": case.family, "move": m, "count": 1 / len(steps[0])})
        for now, then in zip(steps, steps[1:], strict=False):
            w = 1 / (len(now) * len(then))
            for a in now:
                for b in then:
                    previous[a, b] += w
                    edges.append(
                        {
                            "family_id": case.family,
                            "from_move": a,
                            "to_move": b,
                            "response_class": "rc_comply",
                            "count": w,
                            "shared_count": w,
                            "weighted_count": w,
                        }
                    )
    counts = from_rows(edges, starts)
    return Trained(dict.fromkeys(counts.edges, counts), counts, previous, frequent)


def _order(dist: dict[str, float]) -> list[str]:
    """Most probable first; ties go to taxonomy order, as in the script model."""
    return sorted(dist, key=lambda m: -dist[m])


def _mix(weights: dict[str, float], row) -> dict[str, float]:
    """Weighted mean of row(move) over the current moves."""
    total = sum(weights.values())
    rows = {a: row(a) for a in weights}
    return {m: sum(w * rows[a][m] for a, w in weights.items()) / total for m in MOVES}


def predict(
    trained: Trained, prefix: Sequence[Turn], variant: Variant = SHIPPED, truth: str | None = None
) -> tuple[str | None, dict[str, list[str]], dict[str, dict[str, float]]]:
    """(family used, each system's named moves, each system's distribution over 12 moves).

    `truth` is the case's family, read only when `variant.true_family` is set.
    """
    if variant.true_family:
        family = truth
    else:
        # No genuine-contact models here, so no gate: only the family scores are read.
        scores = align(
            prefix, trained.models, {}, order_known=True, is_start=variant.is_start,
            check_id="cases",
        ).scam_scores  # fmt: skip
        family = max(scores, key=scores.__getitem__) if scores else None

    last = prefix[-1]
    used = moves_present(last) if variant.all_moves else [top_move(last)]
    current = {m: last.moves[m] for m in used}

    named: list[str] = []
    model: dict[str, float] = {}
    if family:
        counts = trained.counts
        model = _mix(current, lambda a: next_dist(counts, family, a))
        if variant.uncut:
            named = _order(model)
        elif len(prefix) == 1 and not variant.open_ordered:  # align's unordered branch
            present = {m: last.moves[m] for m in moves_present(last)}
            named = [m for m, _ in predict_next_from_set(counts, family, present)]
        elif len(current) == 1:  # align's ordered branch
            named = [m for m, _ in predict_next(counts, family, next(iter(current)))]
        else:  # the same cut, applied to the mixture of several rows
            top = _order(model)[: config.PREDICT_TOP_K]
            named = [m for m in top if model[m] >= config.PREDICT_MIN]

    previous, frequent_count = trained.previous, trained.frequent
    frequent = sorted(MOVES, key=lambda m: -frequent_count[m])

    def row(a: str) -> dict[str, float]:
        total = sum(previous[a, m] for m in MOVES)
        return {m: previous[a, m] / total if total else 0.0 for m in MOVES}

    pooled = _mix(current, row)
    ranked = {
        "model": named,
        "table": sorted(frequent, key=lambda m: -pooled[m]),
        "repeat": sorted(frequent, key=lambda m: m not in current),
        "frequent": frequent,
    }

    alpha = config.GLOBAL_ALPHA

    def smoothed(count: dict[str, float]) -> dict[str, float]:
        total = sum(count.values()) + len(MOVES) * alpha
        return {m: (count[m] + alpha) / total for m in MOVES}

    dist = {
        "model": model,
        "table": _mix(current, lambda a: smoothed({m: previous[a, m] for m in MOVES})),
        "frequent": smoothed({m: frequent_count[m] for m in MOVES}),
    }
    return family, ranked, dist
