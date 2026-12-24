"""Store wrapper that counts calls (Meko free quotas are lifetime) and notes rounds."""

from __future__ import annotations

from collections import Counter
from typing import Any

from adapters.meko.store import Store


def round_of(assign_id: str) -> int:
    """Round index from the strategist's id `as:s<seed>-r<index>:<decoy>`."""
    return int(assign_id.split(":")[1].rsplit("-r", 1)[1])


class CountingStore:
    """Passes every call through unchanged. It only watches, so results are not affected.

    `promoted_round` records the round in which each observation became shared, so
    per-round figures can be rebuilt afterwards without reading the store again.
    """

    def __init__(self, inner: Store) -> None:
        self.inner = inner
        self.calls: Counter[str] = Counter()
        self.turns_saved = 0
        self.round = 0
        self.promoted_round: dict[str, int] = {}

    def __getattr__(self, name: str) -> Any:
        target = getattr(self.inner, name)
        if not callable(target):
            return target

        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls[name] += 1
            if name == "create_assignment":
                self.round = round_of(args[0].assign_id)
            elif name == "save_conversation":
                self.turns_saved += len(args[0].turns)
            result = target(*args, **kwargs)
            if name == "promote":
                for obs_id in result:
                    self.promoted_round.setdefault(obs_id, self.round)
            return result

        return call

    def summary(self) -> str:
        parts = " ".join(f"{k}={v}" for k, v in sorted(self.calls.items()))
        return (
            f"store calls: total={sum(self.calls.values())} "
            f"conversation_turns={self.turns_saved} ({parts})"
        )
