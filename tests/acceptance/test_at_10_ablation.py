"""AT-10 Shared-memory on/off ablation.

Reads the rows two finished benchmark runs left in live Meko; it does not spend lifetime
quota re-running them, and it never reads the fake store (I-14). To produce them, run once
per condition, each on an empty datapack (docs/evaluation.md section 9):

    python -m bench.run --llm --seed 7 --conditions shared_on     # MEKO_DATAPACK_OPS = A
    python -m bench.run --llm --seed 7 --conditions shared_off    # MEKO_DATAPACK_OPS = B

then set DV_AT10_DATAPACK_ON=A and DV_AT10_DATAPACK_OFF=B.
"""

import os

import pytest

from adapters.meko.records import BenchmarkRow
from adapters.meko.store import LiveStore
from tests.acceptance._support import live

pytestmark = live("DV_AT10_DATAPACK_ON", "DV_AT10_DATAPACK_OFF")


def _rows(monkeypatch: pytest.MonkeyPatch, env: str, condition: str) -> list[BenchmarkRow]:
    monkeypatch.setenv("MEKO_DATAPACK_OPS", os.environ[env])
    rows = LiveStore().list_benchmark_rows(source="simulated")
    return [r for r in rows if r.condition == condition]


def test_at_10_two_result_sets_from_live_meko(monkeypatch: pytest.MonkeyPatch) -> None:
    """AT-10: "Same seeds and session budget, sharing on then off -> Two result sets from
    live Meko with source, n, intervals"."""
    on = _rows(monkeypatch, "DV_AT10_DATAPACK_ON", "shared_on")
    off = _rows(monkeypatch, "DV_AT10_DATAPACK_OFF", "shared_off")
    assert on and off
    for rows in (on, off):
        assert all(r.source == "simulated" and r.n >= 0 for r in rows)
        assert all(r.ci_low <= r.value + 1e-9 and r.value <= r.ci_high + 1e-9 for r in rows)
        assert any(r.metric.startswith("next_top1@") and r.n > 0 for r in rows)

    assert {r.seed for r in on} == {r.seed for r in off}

    def budget(rows: list[BenchmarkRow]) -> dict:
        return {(r.seed, r.metric): r.value for r in rows if r.metric.startswith("sessions@")}

    assert budget(on) and budget(on) == budget(off)
