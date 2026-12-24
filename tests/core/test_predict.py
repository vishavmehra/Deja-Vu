"""Next-step prediction: technical-doc 5.5."""

import pytest

from core import config
from core.script_model import (
    Counts,
    next_dist,
    predict_next,
    predict_next_from_set,
    update_counts,
)
from core.types import Session, Turn

A, B, C, D, E = "mv_authority", "mv_accusation", "mv_threat", "mv_isolate", "mv_payment"
FAM = "fam_digital_arrest"


def chain(*moves: str, rc: str = "rc_comply") -> Session:
    turns = [Turn(speaker="scammer", text="", lang="en", moves={m: 0.9}) for m in moves]
    return Session(1, "s", FAM, "decoy_01", rc, 0.5, turns, "timeout", "simulated", "sim_1", None)


def build(branches: dict[str, int], shared: bool = True, rc: str = "rc_comply") -> Counts:
    counts = Counts()
    for move, n in branches.items():
        for _ in range(n):
            counts = update_counts(counts, chain(A, move, rc=rc), shared=shared)
    return counts


def test_top_three_ranked_with_probabilities():
    counts = build({B: 40, C: 30, D: 20, E: 10})
    got = predict_next(counts, FAM, A)
    assert [m for m, _ in got] == [B, C, D]
    dist = next_dist(counts, FAM, A)
    assert all(p == dist[m] for m, p in got)


def test_moves_below_predict_min_are_excluded():
    got = predict_next(build({B: 50}), FAM, A)
    assert [m for m, _ in got] == [B]
    assert all(p >= config.PREDICT_MIN for _, p in got)


def test_no_evidence_names_nothing():
    assert predict_next(Counts(), FAM, A) == []


def test_uncorroborated_sessions_are_not_predicted():
    assert predict_next(build({B: 50}, shared=False), FAM, A) == []


def test_response_class_conditions_the_prediction():
    counts = build({B: 20})
    for _ in range(6):
        counts = update_counts(counts, chain(A, D, rc="rc_refuse"), shared=True)
    assert predict_next(counts, FAM, A)[0][0] == B
    assert predict_next(counts, FAM, A, rc="rc_refuse")[0][0] == D


def test_set_prediction_is_the_weighted_mixture_without_present_moves():
    counts = build({B: 30, C: 30})
    for _ in range(30):
        counts = update_counts(counts, chain(B, D), shared=True)
    got = dict(predict_next_from_set(counts, FAM, {A: 0.9, B: 0.6}))
    assert set(got) == {C, D}  # B is present, so it is not named as a next step
    after_a, after_b = next_dist(counts, FAM, A), next_dist(counts, FAM, B)
    for move, p in got.items():
        assert p == pytest.approx((0.9 * after_a[move] + 0.6 * after_b[move]) / 1.5)
        assert p >= config.PREDICT_MIN


def test_set_prediction_with_nothing_to_say():
    assert predict_next_from_set(build({B: 5}), FAM, {}) == []
    assert predict_next_from_set(Counts(), FAM, {A: 0.9}) == []
