"""What a run prints when it ends (performance.md 4.6 and 6.1). Counts only, never text."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from adapters.llm.base import LLM
from adapters.meko.store import Store


def model_tokens(llm: LLM | None) -> tuple[int, int]:
    """(input, output) tokens the providers have reported to this adapter so far."""
    return (llm.input_tokens, llm.output_tokens) if llm else (0, 0)


def print_totals(
    store: Store,
    summaries: Sequence[dict[str, Any]],
    llm: LLM | None,
    tokens_before: tuple[int, int],
) -> None:
    """`skipped_rounds` never ran (no fresh read); `partial_rounds` lost one step or more."""
    full = sum(s["full_chats"] for s in summaries)
    timeouts = sum(s["timeouts"] for s in summaries)
    skipped = sum("refresh" in s["skipped"] for s in summaries)
    partial = sum(bool(s["skipped"]) for s in summaries) - skipped
    tokens_in, tokens_out = (
        now - then for now, then in zip(model_tokens(llm), tokens_before, strict=True)
    )
    print(
        f"run totals: rounds={len(summaries)} sessions={full + timeouts} full_chats={full} "
        f"timeouts={timeouts} skipped_rounds={skipped} partial_rounds={partial} "
        f"model_tokens_in={tokens_in} model_tokens_out={tokens_out}",
        flush=True,
    )
    calls = store.call_counts()
    detail = "".join(f" {name}={n}" for name, n in sorted(calls.items()))
    spent = store.purpose_counts()
    if spent:
        totals = " ".join(f"{p}={sum(t.values())}" for p, t in sorted(spent.items()))
        detail += f"; by purpose: {totals}"
    print(f"store calls: total={sum(calls.values())}{detail}", flush=True)
