"""Rows for the baselines on the simulated evaluation items (technical-doc 5.10)."""

from __future__ import annotations

import random

from adapters.llm.base import LLMError
from bench import baselines
from bench.experiments import make_row
from bench.metrics import Row, bootstrap, score


def baseline_rows(store, tagger, llm, items, run_id, seed) -> list[Row]:
    """Baselines on the shared-on training sessions and the same evaluation items."""
    sessions = [s for s in store.list_conversations() if s.family_hint]
    predictors = {
        "baseline_ngram": baselines.bigram(sessions),
        "baseline_pooled": baselines.pooled(sessions, tagger.encoder),
    }
    raw = None
    if llm is None:
        print("baseline_raw_llm: not measured (offline)")
    else:
        raw = baselines.RawLLM(sessions, tagger.encoder, llm)
        predictors["baseline_raw_llm"] = raw.predict
    rows = []
    for name, predict in predictors.items():
        try:
            hits = score(items, [predict])
        except LLMError as error:
            print(f"{name}: not measured ({type(error).__name__})")
            continue
        for k, metric in ((0, "next_top1"), (1, "next_top3")):
            if hits:
                pairs = [(h[k], h[2]) for h in hits.values()]
                value, low, high = bootstrap(pairs, random.Random(f"{seed}:{name}:{metric}"))
                n = sum(h[2] for h in hits.values())
                rows.append(make_row(run_id, seed, name, metric, value, n, low, high))
    if raw is not None:
        rows += _token_rows(raw, run_id, seed)
    return rows


def _token_rows(raw: baselines.RawLLM, run_id: str, seed: int) -> list[Row]:
    series = {
        "context_tokens_per_lookup": [x.retrieved_tokens for x in raw.lookups],
        # Cache hits report no usage, so only live calls are counted.
        "model_tokens_per_lookup": [x.model_tokens for x in raw.lookups if x.model_tokens],
    }
    rows = []
    for metric, values in series.items():
        if values:
            rng = random.Random(f"{seed}:raw:{metric}")
            value, low, high = bootstrap([(v, 1) for v in values], rng)
            rows.append(make_row(run_id, seed, "baseline_raw_llm", metric, value, len(values),
                                 low, high))  # fmt: skip
    return rows
