"""Simulated experiments: the shared-memory ablation and the coverage curves.

One condition is one run of the learning loop on its own empty store. Everything reported
per round is rebuilt afterwards from one read of that store, so measuring never changes
what is measured. Models follow evaluation.md section 9: shared-on reads corroborated
counts; shared-off gives each decoy its own model and averages the metric over decoys.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence

from bench.counting import CountingStore, round_of
from bench.metrics import Item, Predictor, Row, bootstrap, count_tokens, score
from core import config, coverage
from core._chain import top_move
from core.script_model import Counts, from_rows, next_dist, to_rows, update_counts
from core.types import Observation, Session

CONDITIONS = {  # name -> (sharing_enabled, strategy)
    "shared_on": (True, "thompson"),
    "shared_off": (False, "thompson"),
    "uniform": (True, "uniform"),
}


def make_row(
    run_id: str,
    seed: int,
    condition: str,
    metric: str,
    value: float,
    n: int,
    low: float | None = None,
    high: float | None = None,
    source: str = "simulated",
) -> Row:
    """A row. Without bounds the value is a plain count, so the interval has zero width."""
    return Row(
        run_id=run_id, seed=seed, condition=condition, metric=metric, value=float(value), n=n,
        ci_low=float(value if low is None else low),
        ci_high=float(value if high is None else high), source=source,
    )  # fmt: skip


def shared_counts(sessions: Sequence[Session], shared: Sequence[Observation]) -> Counts:
    """Edge counts from all sessions, with `shared_count` from the promoted observations."""
    rows: dict[tuple, dict] = {}
    for session in sessions:
        for row in to_rows(update_counts(Counts(), session))["edge"]:
            key = (row["family_id"], row["from_move"], row["to_move"], row["response_class"])
            total = rows.setdefault(key, {**row, "count": 0, "weighted_count": 0.0})
            total["count"] += row["count"]
            total["weighted_count"] += row["weighted_count"]
    promoted = Counter(
        (o.family_id, o.payload["from"], o.payload["to"], o.payload["given"])
        for o in shared
        if o.kind == "transition"
    )
    for key, row in rows.items():
        row["shared_count"] = min(promoted[key], row["count"])
    return from_rows(rows.values(), [])


def own_counts(sessions: Sequence[Session]) -> Counts:
    """An isolated decoy: its own sessions are all it has, so all of them count."""
    counts = Counts()
    for session in sessions:
        counts = update_counts(counts, session, shared=True)
    return counts


def move_model(counts: Counts) -> Predictor:
    def predict(family: str, text: str, top: str | None) -> list[str]:
        dist = next_dist(counts, family, top)
        return sorted(dist, key=lambda m: -dist[m])  # stable: ties by taxonomy order

    return predict


def _sightings(sessions: Sequence[Session]) -> list[coverage.Sighting]:
    out = []
    for s in sessions:
        chain = [m for t in s.turns if t.speaker != "target" if (m := top_move(t))]
        out += [
            coverage.Sighting((s.family_hint, a, b), s.session_id, s.propensity)
            for a, b in zip(chain, chain[1:], strict=False)
        ]
    return out


def _coverage_rows(
    run_id: str, seed: int, condition: str, tag: str,
    groups: Sequence[Sequence[Session]], truth: set,
) -> list[Row]:  # fmt: skip
    """Estimated missing mass, the unseen share of the truth graph, and their difference.

    With several groups (isolated decoys) each figure is the mean over groups.
    """
    estimates, lows, highs, unseen = [], [], [], []
    for i, group in enumerate(groups):
        seen = _sightings(group)
        rng = random.Random(f"{seed}:{condition}:{tag}:{i}")
        estimate, (low, high) = coverage.missing_mass(seen, rng)
        estimates.append(estimate)
        lows.append(low)
        highs.append(high)
        if truth:
            unseen.append(len(truth - {s.transition for s in seen}) / len(truth))
    n = sum(len(g) for g in groups)
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    base = (run_id, seed, condition)
    rows = [make_row(*base, f"missing_mass@{tag}", mean(estimates), n, mean(lows), mean(highs))]
    if truth:
        true_share = mean(unseen)
        rows += [
            make_row(*base, f"true_unseen_share@{tag}", true_share, len(truth)),
            make_row(*base, f"missing_mass_error@{tag}", mean(estimates) - true_share, n,
                     mean(lows) - true_share, mean(highs) - true_share),
        ]  # fmt: skip
    return rows


def evaluate_condition(
    store: CountingStore, condition: str, *, run_id: str, seed: int, rounds: int,
    items: Sequence[Item], truth: set,
) -> tuple[list[Row], dict]:  # fmt: skip
    """Rows for one finished condition, plus per-session hits by round ("r01", ...)."""
    sharing = CONDITIONS[condition][0]
    sessions = [s for s in store.list_conversations() if s.family_hint and s.assign_id]
    shared = store.list_observations(status="shared") if sharing else []
    families = sorted({s.family_hint for s in sessions})
    rows: list[Row] = []
    by_round: dict[str, dict] = {}
    base = (run_id, seed, condition)
    for index in range(rounds):
        tag = f"r{index + 1:02d}"
        so_far = [s for s in sessions if round_of(s.assign_id) <= index]
        if sharing:
            promoted = [o for o in shared if store.promoted_round.get(o.obs_id, rounds) <= index]
            groups = [so_far]
            models = [shared_counts(so_far, promoted)]
        else:
            decoys = sorted({s.decoy_id for s in so_far})
            groups = [[s for s in so_far if s.decoy_id == d] for d in decoys]
            models = [own_counts(g) for g in groups]
        if not so_far:
            continue
        hits = by_round[tag] = score(items, [move_model(m) for m in models])
        for k, name in ((0, "next_top1"), (1, "next_top3")):
            pairs = [(h[k], h[2]) for h in hits.values()]
            if pairs:
                value, low, high = bootstrap(pairs, random.Random(f"{seed}:{tag}:{name}"))
                n = sum(h[2] for h in hits.values())
                rows.append(make_row(*base, f"{name}@{tag}", value, n, low, high))
        rows += _coverage_rows(run_id, seed, condition, tag, groups, truth)
        rows.append(make_row(*base, f"sessions@{tag}", len(so_far), len(so_far)))
        loaded = [_context_tokens(model, family) for model in models for family in families]
        if loaded:
            tokens = sum(loaded) / len(loaded)
            rows.append(make_row(*base, f"context_tokens_per_lookup@{tag}", tokens, len(loaded)))
    # One search per condition, not per item: search quota is lifetime.
    moves = sorted({m for s in sessions for t in s.turns if (m := top_move(t))})
    if moves:
        found = store.search(" ".join(moves))[: config.CANDIDATE_TOP_N]
        rows.append(make_row(*base, "search_tokens_per_lookup",
                             sum(count_tokens(h.text) for h in found), 1))  # fmt: skip
    rows.append(make_row(*base, "model_tokens_per_lookup", 0, len(items)))  # no LLM (I-1)
    return rows, by_round


def _context_tokens(counts: Counts, family: str) -> int:
    """Tokens in the edge rows one lookup loads from memory for a family."""
    mine = [r for r in to_rows(counts)["edge"] if r["family_id"] == family]
    return count_tokens(json.dumps([r for r in mine if r["shared_count"]]))


def paired_difference(on: dict, off: dict, run_id: str, seed: int) -> list[Row]:
    """shared_on minus shared_off on the same sessions and the same resamples."""
    rows = []
    common = sorted(set(on) & set(off))
    if not common:
        return rows
    for k, name in ((0, "next_top1"), (1, "next_top3")):
        pairs = [(on[s][k] - off[s][k], on[s][2]) for s in common]
        value, low, high = bootstrap(pairs, random.Random(f"{seed}:diff:{name}"))
        n = sum(on[s][2] for s in common)
        rows.append(make_row(run_id, seed, "shared_on-minus-shared_off", name, value, n,
                             low, high))  # fmt: skip
    return rows
