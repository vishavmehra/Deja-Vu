"""Offline evaluation of the script model on real cases from public news reports.

Run: python -m bench.cases --cases <file> [--judged <file>] [--out <dir>]
No store, no model call, no network. These results are a result kind of their own
(`RESULT_KIND`): they are never merged or averaged with the simulator benchmark's rows.
The headline is the shipped behaviour. The `Variant` switches change the evaluation only.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from bench import cases_data
from bench.cases_data import Case
from bench.cases_report import (
    SYSTEMS,
    change,
    data_line,
    difference,
    markdown,
    position,
    rank_free,
    rate,
    share,
    table,
    verbatim,
)
from bench.metrics import bootstrap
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

__all__ = ["SYSTEMS", "change", "difference", "position", "rate"]

RESULT_KIND = "offline_cases"  # never a BenchmarkRow of the simulator benchmark
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "scratch" / "bench_out" / "cases"


@dataclass(frozen=True)
class Variant:
    """Evaluation-side switches. All off is the shipped behaviour."""

    open_ordered: bool = False  # one-step prefix uses the row of its top move
    uncut: bool = False  # name the full ranking: no PREDICT_MIN, no PREDICT_TOP_K
    is_start: bool = False  # tell align the prefix begins the conversation
    true_family: bool = False
    all_moves: bool = False  # train and advance on every move of a step


SHIPPED = Variant()


@dataclass(frozen=True)
class Item:
    """One prediction: a prefix of a held-out case and the moves of its next step."""

    case_id: str
    family: str
    publisher: str
    index: int  # step being predicted
    length: int  # steps in the case
    truth: frozenset[str]
    all_high: bool  # every suggested move of that step is high confidence
    named: str | None  # family the model used for the prefix
    ranked: dict[str, list[str]]  # system -> moves it names, most likely first
    dist: dict[str, dict[str, float]]  # system -> probability of each of the 12 moves
    verbatim: bool  # the predicted turn is verbatim speech

    def hit(self, system: str, k: int) -> bool:
        return bool(self.truth & set(self.ranked[system][:k]))

    def reciprocal(self, system: str) -> float:
        """1 / rank of the best-ranked true move in the full 12-move ranking."""
        order = self.ranked[system]
        if system == "model":
            order = _order(self.dist["model"])
        return next((1 / n for n, m in enumerate(order, 1) if m in self.truth), 0.0)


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


def singletons(cases: Sequence[Case]) -> list[set[str]]:
    return [{c.case_id} for c in cases]


def evaluate(
    cases: Sequence[Case],
    groups: Sequence[set[str]],
    publisher_out: bool = False,
    variant: Variant = SHIPPED,
) -> list[Item]:
    """Every (held-out case, prefix) item. The whole group of a test case leaves training.

    With `publisher_out`, every case of the test case's publisher leaves too.
    """
    group_of = {case_id: g for g in groups for case_id in g}
    items = []
    cache: dict[frozenset, Trained] = {}
    fit = train_all_moves if variant.all_moves else train
    for case in cases:
        out = set(group_of[case.case_id])
        if publisher_out:
            same = [c.case_id for c in cases if c.publisher == case.publisher]
            out = set().union(*(group_of[i] for i in same))
        key = frozenset(out)
        if key not in cache:
            cache[key] = fit([c for c in cases if c.case_id not in out])
        turns = [_turn(s) for s in case.steps]
        for i in range(1, len(case.steps)):
            family, ranked, dist = predict(cache[key], turns[:i], variant, case.family)
            step = case.steps[i]
            items.append(
                Item(
                    case.case_id,
                    case.family,
                    case.publisher,
                    i,
                    len(case.steps),
                    frozenset(step),
                    set(step.values()) == {"high"},
                    family,
                    ranked,
                    dist,
                    bool(case.verbatim) and case.verbatim[i],
                )  # fmt: skip
            )
    return items


def family_by_prefix(cases: Sequence[Case]) -> dict:
    """Leave-one-case-out family naming after 1..n steps, the last step included."""
    hits: dict[int, list] = {}
    for case in cases:
        trained = train([c for c in cases if c.case_id != case.case_id])
        turns = [_turn(s) for s in case.steps]
        for n in range(1, min(len(turns), config.BENCH_CASES_MAX_PREFIX) + 1):
            named = predict(trained, turns[:n])[0]
            hits.setdefault(n, []).append((float(named == case.family), 1))
    out = {}
    for n, rows in sorted(hits.items()):
        point, low, high = bootstrap(rows, random.Random(config.BENCH_CASES_SEED))
        out[str(n)] = {"value": point, "low": low, "high": high, "items": len(rows)}
    return out


def ladder() -> dict[str, Variant]:
    """Cumulative: each row adds one change to the row above."""
    opening = replace(SHIPPED, open_ordered=True)
    uncut = replace(opening, uncut=True)
    start = replace(uncut, is_start=True)
    return {
        "0 as shipped": SHIPPED,
        "1 + opening step on the ordered row": opening,
        "2 + no PREDICT_MIN cut": uncut,
        "3 + is_start=True when naming the family": start,
        "4 + true family given": replace(start, true_family=True),
    }


def report(labels: str, cases: Sequence[Case], left_out: Sequence[str] = ()) -> dict:
    groups = cases_data.groups(cases)
    one = singletons(cases)
    steps = {name: evaluate(cases, one, variant=v) for name, v in ladder().items()}
    loo = steps["0 as shipped"]
    given = evaluate(cases, one, variant=Variant(true_family=True))
    start = evaluate(cases, one, variant=Variant(is_start=True))
    publisher = evaluate(cases, groups, publisher_out=True)
    names = sorted({c.publisher for c in cases})
    per_move: Counter = Counter(m for c in cases for s in c.steps for m in s)
    return {
        "result_kind": RESULT_KIND,
        "source": "real",
        "data": data_line(cases),
        "labels": labels,
        "left_out": list(left_out),
        "cases": len(cases),
        "families": dict(Counter(c.family for c in cases)),
        "steps": sum(len(c.steps) for c in cases),
        "per_move_step_counts": {m: per_move[m] for m in MOVES},
        "groups_larger_than_one": sorted(sorted(g) for g in groups if len(g) > 1),
        "groups": len(groups),
        "items": len(loo),
        "model_moves_named_per_item": sum(len(i.ranked["model"]) for i in loo) / len(loo),
        "leave_one_case_out": table(loo),
        "ladder": {name: table(items) for name, items in steps.items()},
        "rank_free": rank_free(loo, given),
        "family_naming": {
            "all items, shipped": share(loo, lambda i: i.named == i.family),
            "all items, is_start=True": share(start, lambda i: i.named == i.family),
        },
        "family_by_prefix": family_by_prefix(cases),
        "family_given": {
            "shipped rules, true family": table(given),
            "ladder row 4 (no rules), true family": table(steps["4 + true family given"]),
        },
        "is_start_alone": table(start),
        "all_moves": table(evaluate(cases, one, variant=Variant(all_moves=True))),
        "verbatim": verbatim(loo),
        "grouped_hold_out": table(evaluate(cases, groups)),
        "leave_one_publisher_out": table(publisher),
        "per_publisher": {n: table([i for i in publisher if i.publisher == n]) for n in names},
        "position": {
            p: table([i for i in loo if position(i.index, i.length) == p])
            for p in ("opening", "middle", "ending")
        },
        "per_family": {
            f: table([i for i in loo if i.family == f]) for f in sorted({c.family for c in cases})
        },
        "high_confidence_targets": table([i for i in loo if i.all_high]),
        "high_minus_all": {f"model_top{k}": change(loo, k) for k in (1, 3)},
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", required=True, help="the input set file")
    parser.add_argument("--judged", help="later labels for records flagged needs_judge")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    labels, cases = cases_data.load(args.cases, args.judged)
    left_out = sorted(cases_data.flagged(args.cases) - {c.case_id for c in cases})
    result = report(labels, cases, left_out)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases_result.json").write_text(json.dumps(result, indent=1), "utf-8")
    text = markdown(result)
    (out / "cases_result.md").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
