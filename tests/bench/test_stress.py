"""The stress scenario of docs/performance.md 6.3, on the fake store: logic only, no timings."""

import re
from collections.abc import Sequence

import pytest

from adapters.meko.fake import FakeStore
from adapters.meko.records import EdgeRow, Family, StartRow
from agents import checker
from bench import stress
from core import config

MOVE_A, MOVE_B = "mv_authority", "mv_payment"
DEVANAGARI = re.compile(r"[\u0900-\u097f]")


class _Tagger:
    def tag_many(
        self, texts: Sequence[str], max_sentences: int | None = None
    ) -> list[dict[str, float]]:
        return [{MOVE_A if len(t) % 2 else MOVE_B: 0.9} for t in texts]


def _store() -> FakeStore:
    """`config.BENCH_STRESS_MODELS` small models: scam families and hard negatives."""
    store = FakeStore()
    for i in range(config.BENCH_STRESS_MODELS):
        genuine = i >= config.BENCH_STRESS_MODELS // 2
        family = f"fam_{i}"
        scam_class = "genuine" if genuine else "impersonation"
        store.upsert_family(Family(family, family, scam_class, "2026-12-24T00:00:00Z"), "t")
        for a, b in ((MOVE_A, MOVE_B), (MOVE_B, MOVE_A)):
            store.upsert_edge(
                EdgeRow(
                    family_id=family,
                    from_move=a,
                    to_move=b,
                    response_class="rc_comply",
                    count=5,
                    shared_count=5,
                    weighted_count=5.0,
                ),
                "seed",
                "t",
            )
        store.upsert_start(StartRow(family_id=family, move=MOVE_A, count=5), "seed", "t")
    return store


def _run(store: FakeStore, **options) -> tuple:
    return stress.run_stress(
        store, _Tagger(), seed=7, run_id="st", timeout_s=0.01, **options
    )  # fmt: skip


def test_scenario_runs_end_to_end_and_survives_the_injected_failures() -> None:
    store = _store()
    rows, passed = _run(store, background_round=True)
    assert passed == dict.fromkeys(passed, True)
    named = {r.metric: r for r in rows}
    total = config.BENCH_STRESS_RUNS * config.BENCH_STRESS_CONCURRENT_CHECKS
    assert named["check_p95_ms"].n == total
    assert named["unplanned_degraded"].value == 0 and named["duplicate_traces"].value == 0
    assert all(r.source == "simulated" and r.schema_version for r in rows)

    faults = [(i, c.fault) for i, c in enumerate(stress.plan(7)) if c.fault]
    assert sorted(f for _, f in faults) == ["rate_limit", "timeout"]
    for i, _ in faults:
        trace = store.read_trace(f"st-{i}")
        assert trace.payload["degraded"] and trace.payload["reason"] == "MekoError"
    assert len(store.list_traces(prefix="st-")) == total  # the others finished too


def test_missing_background_round_and_models_are_not_passed() -> None:
    store = FakeStore()
    store.upsert_family(Family("fam_0", "f", "impersonation", "2026-12-24T00:00:00Z"), "t")
    _, passed = _run(store, runs=2)
    assert not passed["background_round"] and not passed["models_setting"]


def test_same_seed_gives_the_same_inputs() -> None:
    assert stress.plan(7) == stress.plan(7)
    assert stress.plan(7) != stress.plan(8)
    checks = stress.plan(7)
    for check in checks:
        lines = check.text.split("\n")
        assert len(lines) == config.BENCH_STRESS_TURNS
        assert (
            sum(bool(DEVANAGARI.search(x)) for x in lines) == config.BENCH_STRESS_DEVANAGARI_TURNS
        )
    assert sum(c.order_known for c in checks) == len(checks) // 2


def test_the_injected_timeout_waits_for_the_store_deadline() -> None:
    waited: list[float] = []
    faulty = stress.FaultStore(FakeStore(), "timeout", config.CHECK_STORE_BUDGET_S, waited.append)
    with pytest.raises(stress.MekoError) as error:
        faulty.list_edges()
    assert error.value.code == "timeout" and waited == [config.CHECK_STORE_BUDGET_S]
    assert faulty.list_edges() == []  # only one call fails


def test_the_command_refuses_the_fake_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DV_ENV", "test")
    with pytest.raises(SystemExit, match="live Meko"):
        stress.main(["--seed", "7"])


def test_each_check_is_scored_with_its_own_order_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, bool] = {}
    real = checker.align

    def spy(*args, **kwargs):
        seen[kwargs["check_id"]] = kwargs["order_known"]
        return real(*args, **kwargs)

    monkeypatch.setattr(checker, "align", spy)
    _run(_store(), runs=2)
    planned = {f"st-{i}": c.order_known for i, c in enumerate(stress.plan(7, 2))}
    assert set(planned.values()) == {True, False}
    assert seen == planned  # includes the retried fault checks, which run last
