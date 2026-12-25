"""Script model: technical-doc 5.3, balance.md 7.2 to 7.4."""

import json
import random

import pytest

from core import config, script_model
from core._chain import effective, moves_present, top_move
from core.script_model import Counts, class_dist, next_dist, update_counts
from core.taxonomy import FAMILY_CLASS, MOVES, RESPONSE_CLASSES
from core.types import Session, Turn

A, B, C, D = "mv_authority", "mv_accusation", "mv_threat", "mv_isolate"
FAM = "fam_digital_arrest"


def turn(*moves: str, speaker: str = "scammer", p: float = 0.9) -> Turn:
    return Turn(speaker=speaker, text="", lang="en", moves={m: p for m in moves})


def session(
    turns: list[Turn], family: str = FAM, rc: str = "rc_comply", propensity: float = 0.5
) -> Session:
    return Session(
        schema_version=1,
        session_id="s",
        family_hint=family,
        decoy_id="decoy_01",
        response_class=rc,
        propensity=propensity,
        turns=turns,
        ended="timeout",
        source="simulated",
        scammer_id="sim_1",
        assign_id=None,
    )


def chain(*moves: str, **kw: object) -> Session:
    return session([turn(m) for m in moves], **kw)


def build(*sessions: Session, shared: bool = True) -> Counts:
    counts = Counts()
    for s in sessions:
        counts = update_counts(counts, s, shared=shared)
    return counts


def edge_rows(counts: Counts) -> dict[tuple[str, str, str], tuple[int, int, float]]:
    return {
        (r["from_move"], r["to_move"], r["response_class"]): (
            r["count"],
            r["shared_count"],
            r["weighted_count"],
        )
        for r in script_model.to_rows(counts)["edge"]
    }


def test_random_counts_give_valid_distributions():
    for seed in range(20):
        rng = random.Random(seed)
        counts = build(
            *(
                chain(
                    *rng.choices(MOVES, k=5),
                    family=rng.choice(list(FAMILY_CLASS)),
                    rc=rng.choice(RESPONSE_CLASSES),
                    propensity=rng.random(),
                )
                for _ in range(10)
            )
        )
        for rc in (None, *RESPONSE_CLASSES):
            dist = next_dist(counts, FAM, rng.choice(MOVES), rc=rc)
            assert set(dist) == set(MOVES), seed
            assert sum(dist.values()) == pytest.approx(1.0), seed
            assert min(dist.values()) > 0, seed


def test_no_counts_at_all_is_uniform():
    dist = next_dist(Counts(), FAM, A)
    assert dist == pytest.approx(dict.fromkeys(MOVES, 1 / 12))


@pytest.mark.parametrize("rc", [None, "rc_refuse"])
def test_zero_family_counts_gives_class_distribution(rc):
    base = build(chain(A, B), chain(A, B), chain(A, C))
    counts = Counts(base.edges, base.starts, {**FAMILY_CLASS, "fam_new": "impersonation"})
    got = next_dist(counts, "fam_new", A, rc=rc)
    assert got == pytest.approx(class_dist(counts, "impersonation", A))
    assert got[B] > got[C] > got["mv_payment"]


def test_backoff_formula_matches_hand_calculation():
    counts = build(chain(A, B, rc="rc_refuse"), chain(A, B, rc="rc_refuse"), chain(A, C))
    p_global = (2 + 1) / (3 + 12)
    p_class = (2 + config.BACKOFF_K3 * p_global) / (3 + config.BACKOFF_K3)
    p_family = (2 + config.BACKOFF_K2 * p_class) / (3 + config.BACKOFF_K2)
    p_refuse = (2 + config.BACKOFF_K1 * p_family) / (2 + config.BACKOFF_K1)
    assert next_dist(counts, FAM, A)[B] == pytest.approx(p_family)
    assert next_dist(counts, FAM, A, rc="rc_refuse")[B] == pytest.approx(p_refuse)


def test_update_returns_new_object():
    before = build(chain(A, B))
    rows = script_model.to_rows(before)
    after = update_counts(before, chain(A, B), shared=True)
    assert after is not before
    assert script_model.to_rows(before) == rows
    assert edge_rows(after)[(A, B, "rc_comply")][0] == 2


def test_self_transition_counted_and_no_move_turn_does_not_advance():
    weak = turn(C, p=config.TAG_MIN)  # "above" TAG_MIN is strict
    target = turn(C, speaker="target")
    counts = build(session([turn(A), turn(), weak, target, turn(A), turn(B)]))
    assert set(edge_rows(counts)) == {(A, A, "rc_comply"), (A, B, "rc_comply")}


def test_golden_counts():
    counts = build(
        chain(A, B, C, propensity=0.5),
        chain(A, B, propensity=0.25),
        chain(A, C, propensity=0.001, rc="rc_refuse"),  # floored to 0.01
    )
    assert edge_rows(counts) == {
        (A, B, "rc_comply"): (2, 2, 6.0),
        (B, C, "rc_comply"): (1, 1, 2.0),
        (A, C, "rc_refuse"): (1, 1, 100.0),
    }
    assert script_model.to_rows(counts)["start"] == [{"family_id": FAM, "move": A, "count": 3}]


def test_weights_are_self_normalised():
    counts = build(chain(A, B, propensity=0.5), chain(A, C, propensity=0.01))
    for use_shared in (True, False):
        eff = effective(counts, FAM, use_shared).sum(axis=2)
        assert eff.sum() == pytest.approx(2.0)
        assert eff[0, 2] == pytest.approx(2 * 100 / 102)


def test_unshared_sessions_never_change_the_shared_view():
    shared = build(chain(A, B))
    both = update_counts(shared, chain(A, C, propensity=0.01))
    assert next_dist(both, FAM, A) == pytest.approx(next_dist(shared, FAM, A))
    assert next_dist(both, FAM, A, use_shared=False)[C] > next_dist(both, FAM, A)[C]


def test_json_round_trip():
    counts = update_counts(build(chain(A, B, C)), chain(C, A, rc="rc_stall", propensity=0.1))
    rows = json.loads(json.dumps(script_model.to_rows(counts)))
    back = script_model.from_rows(rows["edge"], rows["start"])
    assert script_model.to_rows(back) == script_model.to_rows(counts)
    assert next_dist(back, FAM, A) == pytest.approx(next_dist(counts, FAM, A))


def test_every_session_records_its_start_move():
    counts = update_counts(Counts(), chain(B, A))
    counts = update_counts(counts, chain(C), shared=True)  # one move: a start, no edge
    assert script_model.to_rows(counts)["start"] == [
        {"family_id": FAM, "move": B, "count": 1},
        {"family_id": FAM, "move": C, "count": 1},
    ]


def test_session_transitions():
    s = session([turn(A), turn(), turn(C, speaker="target"), turn(A), turn(B)], rc="rc_stall")
    assert script_model.session_transitions(s) == [(A, A, "rc_stall"), (A, B, "rc_stall")]
    assert script_model.session_transitions(chain(A)) == []


def test_session_without_family_is_refused():
    with pytest.raises(ValueError):
        update_counts(Counts(), chain(A, B, family=None))


def test_shared_only_delta_rows_promote_without_recounting():
    counted = script_model.to_rows(update_counts(Counts(), chain(A, B)))["edge"]
    delta = {**counted[0], "count": 0, "shared_count": 1, "weighted_count": 0.0}
    start = {"family_id": FAM, "move": A, "count": 1}
    unmerged = script_model.from_rows([*counted, delta], [start, start])
    assert edge_rows(unmerged) == {(A, B, "rc_comply"): (1, 1, 2.0)}
    assert script_model.to_rows(unmerged)["start"] == [{**start, "count": 2}]
    promoted_at_once = build(chain(A, B))
    assert next_dist(unmerged, FAM, A) == pytest.approx(next_dist(promoted_at_once, FAM, A))


def test_move_occupancy_counts_turn_visits():
    counts = build(*[chain(A, B, C)] * 20)
    for use_shared in (True, False):
        occ = script_model.move_occupancy_dist(counts, FAM, use_shared)
        assert occ.sum() == pytest.approx(1.0)
        assert occ[0] == pytest.approx(occ[1]) == pytest.approx(occ[2])
        assert occ[2] > occ[3] > 0  # seen moves beat unseen ones; none is zero


def test_move_occupancy_ignores_uncorroborated_sessions_in_the_shared_view():
    shared = build(chain(A, B))
    both = update_counts(shared, chain(C, D))
    occ = script_model.move_occupancy_dist
    assert occ(both, FAM) == pytest.approx(occ(shared, FAM))
    assert occ(both, FAM, use_shared=False)[2] > occ(both, FAM)[2]


def test_move_occupancy_backs_off_to_the_scam_class():
    base = build(*[chain(A, B)] * 10)
    counts = Counts(base.edges, base.starts, {**FAMILY_CLASS, "fam_new": "impersonation"})
    new = script_model.move_occupancy_dist(counts, "fam_new")
    assert new[0] == pytest.approx(new[1])
    assert new[0] > new[2]


def test_moves_present_and_top_move():
    mixed = Turn("scammer", "", "en", {C: 0.9, A: 0.9, B: config.TAG_MIN})
    assert moves_present(mixed) == [A, C]  # taxonomy order; TAG_MIN itself is not enough
    assert top_move(mixed) == A  # a tie goes to taxonomy order
    assert top_move(turn()) is None


def test_start_distribution_is_add_alpha_smoothed():
    start = script_model.start_dist(build(chain(B, A), chain(B)), FAM)
    alpha = config.GLOBAL_ALPHA
    assert start.sum() == pytest.approx(1.0)
    assert start[1] == pytest.approx((2 + alpha) / (2 + 12 * alpha))


def test_transition_matrix_rows_sum_to_one():
    counts = build(chain(A, B, C))
    for rc in (None, "rc_refuse"):
        matrix = script_model.transition_matrix(counts, FAM, rc)
        assert matrix.shape == (12, 12)
        assert matrix.sum(axis=1) == pytest.approx([1.0] * 12)


def _random_history(rng: random.Random, propensity: float | None = None) -> Counts:
    return build(
        *(
            chain(
                *rng.choices(MOVES[:5], k=4),
                family=rng.choice(list(FAMILY_CLASS)),
                propensity=propensity or rng.uniform(0.01, 1),
            )
            for _ in range(8)
        )
    )


def test_more_evidence_for_a_step_never_lowers_it():
    """Equal propensities only: see the counterexample below."""
    for seed in range(50):
        rng = random.Random(seed)
        counts = _random_history(rng, propensity=0.5)
        a, b = rng.choice(MOVES[:5]), rng.choice(MOVES)
        more = update_counts(counts, chain(a, b, propensity=0.5), shared=True)
        assert next_dist(more, FAM, a)[b] >= next_dist(counts, FAM, a)[b] - 1e-12, seed


def test_counterexample_mixed_propensities_can_lower_a_seen_step():
    # D-21: weights are scaled to the number of observations. A new low-weight A -> B
    # sighting adds a whole observation to the row, mostly to the heavier A -> C.
    counts = build(chain(A, B, propensity=1.0), chain(A, C, propensity=0.01))
    more = update_counts(counts, chain(A, B, propensity=1.0), shared=True)
    assert next_dist(more, FAM, A)[B] < next_dist(counts, FAM, A)[B]


def test_more_family_data_moves_from_the_class_prior_towards_the_data():
    classes = {**FAMILY_CLASS, "fam_new": "impersonation"}
    prior = build(*[chain(A, B)] * 30)
    seen = []
    counts = Counts(prior.edges, prior.starts, classes)
    for _ in range(4):
        seen.append(next_dist(counts, "fam_new", A)[C])
        for _ in range(5):
            counts = update_counts(counts, chain(A, C, family="fam_new"), shared=True)
    assert seen == sorted(seen)
    assert seen[0] < seen[-1]
