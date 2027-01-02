"""Resuming a benchmark cell: its progress file, the quota ledger, and the finished rounds.

A cell is one condition and seed. Both files are local scratch output beside the results, never
the store, and are rewritten as calls are made so that a killed run keeps its figures.
Finished rounds are not replayed but left out: they then cost nothing, and cannot pick up work
that a later, unfinished round left open.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from adapters.meko.store import LiveStore
from bench.counting import CountingStore, round_of
from bench.steps import stop_if_partial
from core import config
from core.types import SCHEMA_VERSION
from orchestrate import runner

LEDGER = "quota_ledger.json"
# Off in every benchmark cell: Meko's report covers a whole datapack, excluded chats included,
# so it would steer assignments and make later cells depend on earlier ones.
LEARNING_REPORT = False
_SUMMARY = "assigned full_chats timeouts tagged promoted quarantined traced playbooks explained"


def _read(path: Path, empty: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_suffix(".tmp")  # so a kill never leaves half a file
    half.write_text(json.dumps(data), encoding="utf-8")
    os.replace(half, path)


def _ledger(folder: Path) -> dict:
    return _read(folder / LEDGER, {"schema_version": SCHEMA_VERSION, "cells": {}})


def namespace(store: object) -> str | None:
    """The run namespace the store was built with (DV_RUN_NS, read by the adapter alone).

    A live store without one is refused here, before any call: it would read and write the
    memory of the chats already in the datapacks.
    """
    ns = getattr(store, "_ns", None)
    if ns is None and isinstance(store, LiveStore):
        raise SystemExit(
            "refused: DV_RUN_NS is not set; a live benchmark run needs its own run namespace"
        )
    return ns


def _metered(store: object) -> dict[str, str]:
    """Ledger column -> the name `call_counts` gives that call. Only the adapter may name Meko's
    calls, so it declares them as `metered_calls`. One saved chat is one metered turn, however
    many messages it holds. A live store that declares none is refused, never counted as free.
    """
    names = getattr(store, "metered_calls", {})
    if not names and isinstance(store, LiveStore):
        raise SystemExit(
            "refused: the live adapter declares no metered_calls, so the quota ledger "
            "cannot count this cell"
        )
    return names


def check_ledger(folder: Path) -> None:
    """Print what was spent; refuse unless there is headroom for one more cell under both caps.

    A cell is the planned size until the first full-size cell completes, then what that one
    measured, times a margin.
    """
    ledger = _ledger(folder)
    measured = ledger.get("measured_cell")
    limits = {  # column -> (cap, planned cell, margin on a measured cell)
        "turns": (
            config.BENCH_LEDGER_TURN_CAP,
            config.BENCH_CELL_TURNS,
            config.BENCH_MEASURED_TURN_FACTOR,
        ),
        "memory_adds": (
            config.BENCH_LEDGER_MEMORY_ADD_CAP,
            config.BENCH_CELL_MEMORY_ADDS,
            config.BENCH_MEASURED_MEMORY_ADD_FACTOR,
        ),
    }
    spent = {key: sum(c[key] for c in ledger["cells"].values()) for key in limits}
    print("quota ledger: " + " ".join(f"{k}={spent[k]}/{v[0]}" for k, v in limits.items()))
    for key, (cap, planned, factor) in limits.items():
        cell = measured[key] * factor if measured else planned
        need = cell * config.BENCH_LEDGER_HEADROOM
        if cap - spent[key] < need:
            raise SystemExit(
                f"refused: quota ledger has room for {cap - spent[key]} {key}, "
                f"a cell needs {need:.0f} ({config.BENCH_LEDGER_HEADROOM} x {cell:.0f})"
            )


class Cell:
    """One condition and seed: what an interrupted run must not lose."""

    def __init__(
        self, store: CountingStore, folder: Path, condition: str, seed: int, *,
        resume: bool, filled: bool, rounds: int, decoys: int, quick: bool, model: str | None,
    ) -> None:  # fmt: skip
        self.store, self.folder, self.condition = store, folder, condition
        self.name = f"{condition}_s{seed}"
        self.path = folder / f"progress_{self.name}.json"
        # A restart under a new namespace is a new ledger entry; the old one stays as spent.
        # Entries written before this have no "@namespace" and are never added to again.
        ns = namespace(store.inner)
        self.entry = self.name if ns is None else f"{self.name}@{ns}"
        self.full_size = rounds * decoys >= config.BENCH_CELL_CHATS
        shape = {
            "condition": condition, "seed": seed, "decoys": decoys, "quick": quick,
            "model": model, "namespace": ns, "learning_report": LEARNING_REPORT,
        }  # fmt: skip
        saved = _read(self.path, None) if resume else None
        if filled and saved is None:
            raise RuntimeError(
                f"{condition}: --resume needs {self.path.name}; without it the earlier "
                "promotions would be lost"
            )
        if saved:
            if differ := [k for k, v in shape.items() if saved.get(k) != v]:
                raise RuntimeError(f"{condition}: cannot resume, changed: {', '.join(differ)}")
            done = saved["rounds_done"]
            if done > rounds:
                raise RuntimeError(f"{condition}: {done} rounds are done, only {rounds} asked for")
            if done and not any(
                round_of(a.assign_id) == done - 1 for a in store.list_assignments()
            ):
                raise RuntimeError(f"{condition}: the store does not hold the rounds saved as done")
        self.metered = _metered(store.inner)
        check_ledger(folder)
        self.state: dict[str, Any] = saved or {
            **shape, "schema_version": SCHEMA_VERSION, "rounds_done": 0, "promoted_round": {},
            "calls_by_round": {}, "tokens_by_round": {}, "meko_calls": {}, "tokens": 0,
        }  # fmt: skip
        store.carry(
            self.state["rounds_done"], self.state["promoted_round"], self.state["calls_by_round"],
            self.state["tokens_by_round"], sum(self.state["meko_calls"].values()),
            self.state["tokens"], self.state["meko_calls"].get(self.metered.get("turns"), 0),
        )  # fmt: skip
        self._seen = Counter(store.inner.call_counts())
        self._complete = False
        self.save()
        store.watch = self.save
        # rows a crashed run leaves unsaved go out at exit, and are metered too
        store.inner.after_exit_save = lambda: self.save(self._complete)

    def save(self, complete: bool = False) -> None:
        self._complete |= complete
        now = Counter(self.store.inner.call_counts())
        new, self._seen = now - self._seen, now
        if new or complete:
            self.state["meko_calls"] = dict(Counter(self.state["meko_calls"]) + new)
            ledger = _ledger(self.folder)
            entry = ledger["cells"].setdefault(
                self.entry, {"turns": 0, "memory_adds": 0, "complete": False}
            )
            for key, call in self.metered.items():
                entry[key] += new[call]
            entry["complete"] = complete and self.full_size  # never carried from an earlier run
            # frozen once: a pilot is too small to count, and an extension must not move it
            if entry["complete"] and entry["turns"] and "measured_cell" not in ledger:
                ledger["measured_cell"] = {key: entry[key] for key in self.metered}
            _write(self.folder / LEDGER, ledger)
        self.state.update(
            promoted_round=self.store.promoted_round, calls_by_round=self.store.calls_by_round,
            tokens_by_round=self.store.tokens_by_round, tokens=self.store.tokens(),
        )  # fmt: skip
        _write(self.path, self.state)

    @contextmanager
    def rounds(self) -> Iterator[None]:
        """Leave out finished rounds, and save after each new one.

        The runner has no start index or per-round hook, so its round function is wrapped.
        A round with a skipped step stops the run at once: later rounds would build on it.
        """
        original = runner._run_round

        def one(store: Any, seed: int, index: int, **options: Any) -> dict[str, Any]:
            if index < self.state["rounds_done"]:
                zeros = dict.fromkeys(_SUMMARY.split(), 0)
                return {"round_id": options["round_id"], **zeros, "skipped": []}
            summary = original(store, seed, index, **options)
            if summary["skipped"]:
                stop_if_partial(self.condition, [*[{}] * index, summary])
            store.close_round()
            self.state["rounds_done"] = index + 1
            self.save()
            return summary

        runner._run_round = one
        try:
            yield
        finally:
            runner._run_round = original
