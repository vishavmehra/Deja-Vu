"""Store wrapper that notes rounds and reads the adapter's call counter.

A "call" is one remote Meko operation (docs/performance.md 4.1), and only the adapter can
see them all (4.6). So the figure comes from `Store.call_counts`: list calls made by
`refresh` are in it, bookkeeping such as `purpose` and `last_search` is not. A store that
counts nothing (the test fake) gives no Meko figure at all.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from adapters.meko.store import Store

# Not store operations: left out of the method tally that `summary` prints.
_BOOKKEEPING = {"refresh", "flush", "warm", "call_counts"}


def round_of(assign_id: str) -> int:
    """Round index from the strategist's id `as:s<seed>-r<index>:<decoy>`."""
    return int(assign_id.split(":")[1].rsplit("-r", 1)[1])


class CountingStore:
    """Passes every call through unchanged. It only watches, so results are not affected.

    `promoted_round` records the round in which each observation became shared, so
    per-round figures can be rebuilt afterwards without reading the store again.
    """

    def __init__(self, inner: Store, meter: Callable[[], int] | None = None) -> None:
        """`meter` reads the language model's token total, to split it by round."""
        self.inner = inner
        self.meter = meter
        self._start = meter() if meter else 0
        self._start_calls = self._remote_calls()
        self.calls_by_round: dict[int, int] = {}  # cumulative Meko calls, at each round's end
        self.tokens_by_round: dict[int, int] = {}  # cumulative, at the end of each round
        self.calls: Counter[str] = Counter()  # store methods used, not Meko calls
        self.turns_saved = 0  # chat messages, not metered turns: a saved chat is one turn
        self._start_metered = self._metered_turns() or 0
        self.round = 0
        self._assigned = False
        self.promoted_round: dict[str, int] = {}
        self.watch: Callable[[], None] | None = None  # told after every call, failed ones too

    def carry(
        self, round_: int, promoted: dict[str, int], calls_by_round: dict, tokens_by_round: dict,
        calls: int, tokens: int, metered: int = 0,
    ) -> None:  # fmt: skip
        """Take up where an interrupted run of the same cell stopped (JSON keys are text)."""
        self.round = round_
        self.promoted_round = dict(promoted)
        self.calls_by_round = {int(k): v for k, v in calls_by_round.items()}
        self.tokens_by_round = {int(k): v for k, v in tokens_by_round.items()}
        if calls:
            self._start_calls = (self._start_calls or 0) - calls
        self._start -= tokens
        self._start_metered -= metered

    def tokens(self) -> int:
        """Language model tokens of this cell so far."""
        return self.meter() - self._start if self.meter else 0

    def __getattr__(self, name: str) -> Any:
        target = getattr(self.inner, name)
        if not callable(target):
            return target

        def call(*args: Any, **kwargs: Any) -> Any:
            if name not in _BOOKKEEPING:
                self.calls[name] += 1
            if name == "refresh" and self._assigned:  # the runner does this at round start
                self.close_round()
                self.round += 1
                self._assigned = False
            elif name == "create_assignment":
                new = round_of(args[0].assign_id)
                if new > self.round:
                    self.close_round()
                self.round, self._assigned = new, True
            elif name == "save_conversation":
                self.turns_saved += len(args[0].turns)
            try:
                result = target(*args, **kwargs)
                if name == "promote":
                    for obs_id in result:
                        self.promoted_round.setdefault(obs_id, self.round)
                return result
            finally:
                if self.watch and name != "call_counts":
                    self.watch()

        return call

    def purpose(self, name: str) -> AbstractContextManager[None]:
        return self.inner.purpose(name)

    def purpose_counts(self) -> dict[str, dict[str, int]]:
        return self.inner.purpose_counts()

    def _remote_calls(self) -> int | None:
        counts = self.inner.call_counts()
        return sum(counts.values()) if counts else None

    def _metered_turns(self) -> int | None:
        """Metered turns on the store's call counter; None if it does not say which those are."""
        name = getattr(self.inner, "metered_calls", {}).get("turns")
        return None if name is None else self.inner.call_counts().get(name, 0)

    def close_round(self) -> None:
        """Note the tokens and Meko calls up to now against the round that is ending."""
        if self.meter:
            self.tokens_by_round[self.round] = self.meter() - self._start
        if (total := self._remote_calls()) is not None:
            self.calls_by_round[self.round] = total - (self._start_calls or 0)

    def summary(self) -> str:
        total = self._remote_calls()
        meko = "not counted" if total is None else total - (self._start_calls or 0)
        turns = self._metered_turns()
        metered = "not counted" if turns is None else turns - self._start_metered
        parts = " ".join(f"{k}={v}" for k, v in sorted(self.calls.items()))
        return (
            f"store calls: total={sum(self.calls.values())} meko_calls={meko} "
            f"chat_messages={self.turns_saved} metered_turns={metered} ({parts})"
        )
