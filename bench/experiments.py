"""Simulated experiments: the shared-memory ablation and the coverage curves.

One condition is one run of the learning loop on its own empty store. Everything reported
per round is rebuilt afterwards from one read of that store, so measuring never changes
what is measured. Models follow evaluation.md section 9: shared-on reads corroborated
counts; shared-off gives each decoy its own model and averages the metric over decoys.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence

from bench.compare import sightings
from bench.counting import CountingStore, round_of
from bench.dryrun import refuse_sample_sessions
from bench.metrics import Item, Predictor, Row, bootstrap, count_tokens, make_row, score
from bench.tokens import context_tokens, savings_rows, token_rows
from core import config, coverage
from core._chain import top_move
from core.script_model import Counts, from_rows, next_dist, to_rows, update_counts
from core.types import Observation, Session

CONDITIONS = {  # name -> (sharing_enabled, strategy)
    "shared_on": (True, "thompson"),
    "shared_off": (False, "thompson"),
    "uniform": (True, "uniform"),
}


def shared_counts(sessions: Sequence[Session], shared: Sequence[Observation]) -> Counts:
    """Edge counts from all sessions, with `shared_count` as the verifier keeps it: the number
    of distinct chats with a promoted observation of that edge, however often a chat repeats it.
    A quarantined observation is no longer listed as shared, so it backs nothing here."""
    rows: dict[tuple, dict] = {}
    starts: list[dict] = []
    for session in sessions:
        found = to_rows(update_counts(Counts(), session))
        starts += found["start"]
        for row in found["edge"]:
            key = (row["family_id"], row["from_move"], row["to_move"], row["response_class"])
            total = rows.setdefault(key, {**row, "count": 0, "weighted_count": 0.0})
            total["count"] += row["count"]
            total["weighted_count"] += row["weighted_count"]
    backing = {
        (o.family_id, o.payload["from"], o.payload["to"], o.payload["given"], o.session_id)
        for o in shared
        if o.kind == "transition" and o.status == "shared"
    }
    chats = Counter(key[:-1] for key in backing)
    for key, row in rows.items():
        row["shared_count"] = chats[key]
    return from_rows(rows.values(), starts)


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


def _coverage_rows(
    run_id: str, seed: int, condition: str, tag: str,
    groups: Sequence[Sequence[Session]], truth: set,
) -> list[Row]:  # fmt: skip
    """Estimated missing mass, the unseen share of the truth graph, and their difference.

    With several groups (isolated decoys) each figure is the mean over groups.
    """
    estimates, lows, highs, unseen = [], [], [], []
    for i, group in enumerate(groups):
        seen = sightings(group)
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
    # Snapshots first: the reads below are measurement, not part of the round budget.
    calls = dict(getattr(store, "calls_by_round", {}))
    spent = dict(getattr(store, "tokens_by_round", {}))
    saved = store.list_conversations()
    refuse_sample_sessions(saved)
    sessions = [s for s in saved if s.family_hint and s.assign_id]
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
        # Per family too (technical-doc 6.2). The row has no family field, so the condition
        # carries it; the all-families row keeps the plain condition.
        for family in families:
            mine = [[s for s in g if s.family_hint == family] for g in groups]
            if mine := [g for g in mine if g]:
                named = f"{condition};family={family}"
                rows += _coverage_rows(run_id, seed, named, tag, mine, set())
        rows.append(make_row(*base, f"sessions@{tag}", len(so_far), len(so_far)))
        loaded = [
            context_tokens(model, family, _evidence(shared, family))
            for model in models
            for family in families
        ]
        if loaded:
            tokens = sum(loaded) / len(loaded)
            rows.append(make_row(*base, f"context_tokens_per_lookup@{tag}", tokens, len(loaded)))
            if index == rounds - 1:
                rows += token_rows(run_id, seed, condition, "context_tokens_per_lookup", loaded)
        if index in calls:
            rows.append(make_row(*base, f"meko_calls@{tag}", calls[index], len(so_far)))
        if index in spent:
            rows.append(make_row(*base, f"llm_tokens@{tag}", spent[index], len(so_far)))
    # One search per condition, not per item: search quota is lifetime.
    moves = sorted({m for s in sessions for t in s.turns if (m := top_move(t))})
    if moves:
        found = store.search(" ".join(moves))[: config.CANDIDATE_TOP_N]
        rows.append(make_row(*base, "search_tokens_per_lookup",
                             sum(count_tokens(h.text) for h in found), 1))  # fmt: skip
        rows += savings_rows(run_id, seed, condition, getattr(store, "last_search", ()))
    rows.append(make_row(*base, "model_tokens_per_lookup", 0, len(items)))  # no LLM (I-1)
    return rows, by_round


def _evidence(shared: Sequence[Observation], family: str) -> list[str]:
    return [o.obs_id for o in shared if o.family_id == family and o.kind == "transition"]
