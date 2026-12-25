"""Rows for the baselines on the simulated evaluation items (technical-doc 5.10)."""

from __future__ import annotations

import random
from dataclasses import replace

from bench import baselines
from bench.experiments import make_row, paired_difference, token_rows
from bench.metrics import Row, bootstrap, score


def baseline_rows(store, tagger, llm, items, run_id, seed, ours=None, log=None) -> list[Row]:
    """Baselines on the shared-on training sessions and the same evaluation items.

    `ours` is the move model's hits, for the interval of each difference (section 7.4).
    """
    sessions = [s for s in store.list_conversations() if s.family_hint]
    predictors = {
        "baseline_ngram": baselines.bigram(sessions),
        "baseline_pooled": baselines.pooled(sessions, tagger.encoder),
    }
    raw = None
    if llm is None:
        print("baseline_raw_llm: not measured (offline)")
    else:
        raw = baselines.RawLLM(sessions, tagger.encoder, llm, log)
        predictors["baseline_raw_llm"] = raw.predict
    rows = []
    for name, predict in predictors.items():
        hits = score(items, [predict])
        if name == "baseline_raw_llm" and raw.unusable:
            print(f"{name}: not measured (every call failed)")
            continue
        for k, metric in ((0, "next_top1"), (1, "next_top3")):
            if hits:
                pairs = [(h[k], h[2]) for h in hits.values()]
                value, low, high = bootstrap(pairs, random.Random(f"{seed}:{name}:{metric}"))
                n = sum(h[2] for h in hits.values())
                rows.append(make_row(run_id, seed, name, metric, value, n, low, high))
        if ours:
            rows += paired_difference(ours, hits, run_id, seed, f"shared_on-minus-{name}")
    if raw is not None:
        rows += raw_cost_rows(raw, run_id, seed)
    return rows


def raw_cost_rows(
    raw: baselines.RawLLM, run_id: str, seed: int, source: str = "simulated"
) -> list[Row]:
    """Tokens and latency per lookup of the raw-transcript LLM."""
    base = (run_id, seed, "baseline_raw_llm")
    series = {
        "context_tokens_per_lookup": [x.retrieved_tokens for x in raw.lookups],
        "prompt_tokens_per_lookup": [x.prompt_tokens for x in raw.lookups],
        # Cache hits report no usage and take no time, so only live calls are counted.
        "model_tokens_per_lookup": [x.model_tokens for x in raw.lookups if x.model_tokens],
    }
    rows = []
    if raw.lookups:
        failed = sum(1 for x in raw.lookups if x.error)
        rows.append(make_row(*base, "failed_lookups", failed, len(raw.lookups), source=source))
    for metric, values in series.items():
        if values:
            rng = random.Random(f"{seed}:raw:{metric}")
            value, low, high = bootstrap([(v, 1) for v in values], rng)
            rows.append(make_row(*base, metric, value, len(values), low, high, source=source))
            rows += token_rows(*base, metric, values, source)
    times = [x.latency_ms for x in raw.lookups if x.latency_ms is not None]
    if times:
        rows += [
            replace(r, metric=f"{r.metric}_ms") for r in token_rows(*base, "latency", times, source)
        ]
    return rows
