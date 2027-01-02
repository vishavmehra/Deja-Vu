import json
import random

import pytest

from core import config
from core.coverage import (
    ARMS,
    Sighting,
    choose_assignment,
    choose_uniform,
    gap_list,
    missing_mass,
    posteriors_from_dict,
    posteriors_to_dict,
    propensity_vector,
    update_posteriors,
)

FAMILY = "fam_digital_arrest"
ARM = ("mv_isolate", "rc_refuse")


def test_update_returns_new_table():
    before = {}
    after = update_posteriors(before, FAMILY, ARM, found_new=True)
    again = update_posteriors(after, FAMILY, ARM, found_new=False)
    assert before == {}
    assert after[FAMILY][ARM] == (
        config.THOMPSON_ALPHA0 + 1,
        config.THOMPSON_BETA0,
    )
    assert again[FAMILY][ARM] == (
        config.THOMPSON_ALPHA0 + 1,
        config.THOMPSON_BETA0 + 1,
    )


def test_posteriors_json_round_trip():
    table = update_posteriors({}, FAMILY, ARM, found_new=True)
    text = json.dumps(posteriors_to_dict(table))
    assert posteriors_from_dict(json.loads(text)) == table


def test_newer_schema_refused():
    with pytest.raises(ValueError):
        posteriors_from_dict({"schema_version": 99, "families": {}})


def test_propensities_sum_to_one():
    vector = propensity_vector({}, random.Random(7))
    assert set(vector) == set(ARMS)
    assert sum(vector.values()) == pytest.approx(1.0)


def test_seeded_choice_is_reproducible_whatever_the_order_of_allowed():
    allowed = list(ARMS[:10])
    first = [choose_assignment({}, random.Random(7), allowed) for _ in range(3)]
    second = [choose_assignment({}, random.Random(7), set(allowed[::-1])) for _ in range(3)]
    assert first == second
    assert (first[0][0], first[0][1]) in allowed


def test_no_data_spreads_across_arms():
    rng = random.Random(7)
    chosen = {choose_assignment({}, rng)[:2] for _ in range(50)}
    assert len(chosen) > 20


def test_floor_respected(monkeypatch):
    # No estimation hit for the chosen arm must still give a usable divisor.
    monkeypatch.setattr("core.coverage.propensity_vector", lambda *a, **k: dict.fromkeys(ARMS, 0.0))
    assert choose_assignment({}, random.Random(7))[2] == config.PROPENSITY_FLOOR


def test_empty_or_unknown_allowed_rejected():
    with pytest.raises(ValueError):
        choose_uniform(random.Random(7), [])
    with pytest.raises(ValueError):
        choose_uniform(random.Random(7), [("mv_nope", "rc_refuse")])


def test_uniform_propensity_exact():
    assert choose_uniform(random.Random(7))[2] == 1 / len(ARMS)
    move, rc, propensity = choose_uniform(random.Random(7), ARMS[:4])
    assert propensity == 0.25
    assert (move, rc) in ARMS[:4]


def _sightings(transitions, propensity=0.5):
    return [Sighting(t, f"s{i}", propensity) for i, t in enumerate(transitions)]


def test_only_singletons_gives_one():
    estimate, (low, high) = missing_mass(_sightings("abcdef"), random.Random(7))
    assert estimate == 1.0
    assert low <= estimate <= high


def test_no_singletons_gives_zero():
    assert missing_mass(_sightings("aabb"), random.Random(7))[0] == 0.0


def test_falls_as_repeats_arrive():
    estimates = [
        missing_mass(_sightings(t), random.Random(7), n_boot=10)[0]
        for t in ("abcd", "abcda", "abcdab", "abcdabcd")
    ]
    assert estimates == sorted(estimates, reverse=True)
    assert estimates[0] == 1.0
    assert estimates[-1] == 0.0


def test_inverse_propensity_weights_applied():
    obs = [
        Sighting("a", "s1", 0.1),  # singleton, weight 10
        Sighting("b", "s2", 0.5),  # weight 2
        Sighting("b", "s3", 0.5),  # weight 2
    ]
    assert missing_mass(obs, random.Random(7))[0] == pytest.approx(10 / 14)


def test_transition_counts_once_per_chat():
    # Chat s1 loops on "a" three times; chat s2 has "a" and "b" once each.
    # Kept sightings (equal weights): (a,s1), (a,s2), (b,s2). "a" is in 2 chats, not 4 times;
    # "b" is the only singleton: 1/3. Counting occurrences would give 1/5.
    obs = [Sighting("a", "s1", 0.5)] * 3 + [Sighting("a", "s2", 0.5), Sighting("b", "s2", 0.5)]
    assert missing_mass(obs, random.Random(7))[0] == pytest.approx(1 / 3)


def test_loop_inside_one_chat_is_still_a_singleton():
    # "a" three times in s1 only, "b" once in s2: both are seen in one chat, so 2/2.
    # Counting occurrences would give 1/4.
    obs = [Sighting("a", "s1", 0.5)] * 3 + [Sighting("b", "s2", 0.5)]
    assert missing_mass(obs, random.Random(7))[0] == 1.0


@pytest.mark.parametrize("propensity", [0.0, -0.1, 1.5])
def test_bad_propensity_rejected(propensity):
    with pytest.raises(ValueError):
        missing_mass([Sighting("a", "s1", propensity)], random.Random(7))


def test_no_observations():
    assert missing_mass([], random.Random(7)) == (1.0, (1.0, 1.0))


def test_bootstrap_contains_estimate_and_repeats_with_seed():
    rng = random.Random(1)
    obs = [Sighting(rng.randrange(60), f"s{i // 4}", rng.choice([0.05, 0.3])) for i in range(200)]
    estimate, (low, high) = missing_mass(obs, random.Random(7))
    assert 0 <= low <= estimate <= high <= 1
    assert low < high
    assert missing_mass(obs, random.Random(7)) == (estimate, (low, high))


def test_gap_list_ranks_least_explored_first():
    table = update_posteriors({}, FAMILY, ARM, found_new=False)
    gaps = gap_list(table[FAMILY])
    assert len(gaps) == len(ARMS)
    assert gaps[-1].arm == ARM
    assert "tried 1 time(s), 0 revealed" in gaps[-1].reason
    assert "never tried" in gaps[0].reason
