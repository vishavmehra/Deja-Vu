"""AT-03: coverage-guided strategist."""

from __future__ import annotations

import random

import pytest

from adapters.meko.fake import FakeStore
from adapters.meko.records import EdgeRow, LearningGap
from adapters.meko.store import MekoError
from agents import strategist
from core import coverage
from core.taxonomy import FAMILIES, MOVES, RESPONSE_CLASSES

DECOYS = [f"decoy_{i:02d}" for i in range(1, 7)]


def _store() -> FakeStore:
    store = FakeStore()
    edge = EdgeRow(FAMILIES[0], "mv_threat", "mv_payment", "rc_refuse", count=9)
    store.upsert_edge(edge, "s1", "cartographer")
    return store


def _run(store: FakeStore, seed: int = 7, round_id: str = "r1", **kwargs) -> dict:
    args = {"n_assignments": 6, "decoy_ids": DECOYS, "families": list(FAMILIES)} | kwargs
    return strategist.run(store, random.Random(seed), round_id=round_id, **args)


@pytest.mark.parametrize("mode", ["thompson", "uniform"])
def test_same_seed_gives_identical_assignments(mode: str) -> None:
    assert _run(_store(), mode=mode) == _run(_store(), mode=mode)


def test_rows_are_stored_with_propensity_reason_and_trace() -> None:
    store = _store()
    result = _run(store)
    rows = store.list_assignments()
    assert result["written"] == len(rows) == 6
    assert [r.decoy_id for r in rows] == DECOYS
    assert {r.family_id for r in rows} == set(FAMILIES)
    for row in rows:
        assert 0 < row.propensity <= 1
        assert f"{row.move} answered with {row.response_class}" in row.reason
    trace = store.read_trace("strategist:r1")
    assert trace.agent_id == "strategist"
    assert trace.payload["assignments"] == result["assignments"]


def test_with_no_data_assignments_spread_across_pairs() -> None:
    rows = _run(FakeStore())["assignments"]
    assert len({(a["move"], a["response_class"]) for a in rows}) > 1
    assert all("never tried" in a["reason"] for a in rows)


def test_uniform_mode_has_exact_propensity_and_persona_filter() -> None:
    store = _store()
    first = _run(store, mode="uniform")["assignments"]
    assert {a["propensity"] for a in first} == {1 / 72}
    previous = {a["decoy_id"]: a["response_class"] for a in first}
    for seed in range(30):
        rows = _run(store, seed=seed, round_id=f"next{seed}", mode="uniform")["assignments"]
        for row in rows:
            complied = previous[row["decoy_id"]] == "rc_comply"
            assert not (complied and row["response_class"] == "rc_refuse")
            assert row["propensity"] == (1 / 60 if complied else 1 / 72)
            previous[row["decoy_id"]] = row["response_class"]


def test_edge_counts_steer_thompson_away_from_a_worn_arm() -> None:
    store = FakeStore()
    for rc in RESPONSE_CLASSES:
        edge = EdgeRow(FAMILIES[0], "mv_threat", "mv_payment", rc, count=500)
        store.upsert_edge(edge, "s1", "cartographer")
    for seed in range(5):
        result = _run(store, seed=seed, round_id=f"r{seed}", families=[FAMILIES[0]])
        assert all(a["move"] != "mv_threat" for a in result["assignments"])


def test_second_run_with_same_round_id_adds_nothing() -> None:
    store = _store()
    first = _run(store)
    again = _run(store, seed=99)
    assert again["written"] == 0
    assert again["assignments"] == first["assignments"]
    assert len(store.list_assignments()) == 6


def test_half_finished_round_resumes_identically() -> None:
    full = _run(_store())["assignments"]
    store = _store()
    _run(store, n_assignments=3)
    assert _run(store)["assignments"] == full


def test_global_random_state_is_neither_read_nor_changed() -> None:
    random.seed(1)
    first = _run(_store())
    random.seed(2)
    state = random.getstate()
    assert _run(_store()) == first
    assert random.getstate() == state


@pytest.mark.parametrize(
    "bad",
    [{"mode": "greedy"}, {"families": []}, {"n_assignments": 7}, {"decoy_ids": ["d"] * 6}],
)
def test_bad_arguments_are_refused(bad: dict) -> None:
    with pytest.raises(ValueError):
        _run(FakeStore(), **bad)


class _GapStore(FakeStore):
    def __init__(self, report: dict | Exception | None) -> None:
        super().__init__()
        self.report = report
        for rc in RESPONSE_CLASSES:
            edge = EdgeRow(FAMILIES[0], "mv_threat", "mv_payment", rc, count=500)
            self.upsert_edge(edge, "s1", "cartographer")

    def learning_gaps(self, datapack: str | None = None) -> list[LearningGap]:
        if isinstance(self.report, Exception):
            raise self.report
        return [] if self.report is None else [LearningGap("dv-pack", self.report)]


def _arms(result: dict) -> list[tuple]:
    return [(a["move"], a["response_class"], a["propensity"]) for a in result["assignments"]]


def test_meko_gaps_are_read_first_and_quoted() -> None:
    store = _GapStore({"todos": [{"query": " ".join(MOVES)}]})
    result = _run(store, families=[FAMILIES[0]])
    # Every move is named, so the worn history no longer counts: same draw as no history.
    assert _arms(result) == _arms(_run(FakeStore(), families=[FAMILIES[0]]))
    for row in result["assignments"]:
        assert 0 < row["propensity"] <= 1
        assert f"Meko learning report (dv-pack) names {row['move']}" in row["reason"]
    again = _run(_GapStore(store.report), families=[FAMILIES[0]])
    assert again == result


@pytest.mark.parametrize(
    "report", [None, {"todos": [], "quality": 0.4}, MekoError("not available", "forbidden")]
)
def test_without_usable_gaps_the_edge_table_decides(report: dict | Exception | None) -> None:
    result = _run(_GapStore(report), families=[FAMILIES[0]])
    for row in result["assignments"]:
        assert row["move"] != "mv_threat"
        assert 0 < row["propensity"] <= 1
        assert "Meko" not in row["reason"]


def _frequencies(store: FakeStore, seeds: int) -> dict[tuple, tuple[float, float]]:
    """arm -> (share of seeded rounds that chose it, mean propensity logged for it)."""
    logged: dict[tuple, list[float]] = {}
    for seed in range(seeds):
        # a new decoy each time, so no persona history changes the allowed arms
        [row] = _run(
            store,
            seed=seed,
            round_id=f"p{seed}",
            n_assignments=1,
            decoy_ids=[f"decoy_{seed}"],
            families=[FAMILIES[0]],
        )["assignments"]
        logged.setdefault((row["move"], row["response_class"]), []).append(row["propensity"])
    return {arm: (len(p) / seeds, sum(p) / len(p)) for arm, p in logged.items()}


def _wear(store: FakeStore, keep: dict[tuple, int]) -> None:
    """Every arm is seen 500 times with nothing new, except those in `keep` (times seen)."""
    for move, rc in coverage.ARMS:
        count = keep.get((move, rc), 500)
        if count:
            store.upsert_edge(
                EdgeRow(FAMILIES[0], move, "mv_payment", rc, count=count), "s1", "cartographer"
            )


def test_logged_propensity_is_the_true_choice_probability() -> None:
    # Posteriors Beta(2,1), Beta(1,1), Beta(1,1): the chance of being largest is 1/2, 1/4, 1/4.
    truth = {
        ("mv_threat", "rc_question"): 0.5,
        ("mv_urgency", "rc_stall"): 0.25,
        ("mv_reward", "rc_verify"): 0.25,
    }
    store = FakeStore()
    _wear(store, dict(zip(truth, (1, 0, 0), strict=True)))
    found = _frequencies(store, 300)
    assert set(found) == set(truth)
    for arm, p in truth.items():
        share, mean_logged = found[arm]
        assert share == pytest.approx(p, abs=0.08)
        assert mean_logged == pytest.approx(p, abs=0.02)


def test_logged_propensity_stays_true_after_a_learning_gap_reset() -> None:
    store = _GapStore({"todos": [{"query": "mv_threat"}]})  # its six arms go back to the prior
    for move, rc in coverage.ARMS:
        if move != "mv_threat":
            edge = EdgeRow(FAMILIES[0], move, "mv_payment", rc, count=500)
            store.upsert_edge(edge, "s1", "cartographer")
    found = _frequencies(store, 300)
    assert set(found) == {("mv_threat", rc) for rc in RESPONSE_CLASSES}
    for share, mean_logged in found.values():
        assert share == pytest.approx(1 / 6, abs=0.07)
        assert mean_logged == pytest.approx(1 / 6, abs=0.02)


@pytest.mark.parametrize("use", [True, False])
def test_the_learning_report_can_be_switched_off(use: bool) -> None:
    def worn(report: dict | None) -> _GapStore:
        store = _GapStore(report)
        _wear(store, {})  # every arm is worn, so only a report can favour one
        return store

    store, calls = worn({"todos": [{"query": "mv_threat"}]}), []
    read = store.learning_gaps
    store.learning_gaps = lambda datapack=None: calls.append(datapack) or read(datapack)
    result = _run(store, families=[FAMILIES[0]], use_learning_report=use)
    assert len(calls) == int(use)
    assert all(a["move"] == "mv_threat" for a in result["assignments"]) is use
    assert any("Meko" in a["reason"] for a in result["assignments"]) is use
    assert ("learning_report" in store.read_trace("strategist:r1").payload) is not use
    if not use:  # the store's own state alone decides
        assert result == _run(worn(None), families=[FAMILIES[0]])
