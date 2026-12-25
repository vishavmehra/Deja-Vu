"""Fragment alignment: technical-doc 5.4, design-doc Appendix A.

The families here are tiny, hand-made and say nothing about real scams.
"""

import json
import random

import pytest

from core import config, replies
from core.align import align
from core.script_model import (
    Counts,
    move_occupancy_dist,
    predict_next_from_set,
    update_counts,
)
from core.types import (
    SCHEMA_VERSION,
    Session,
    Turn,
    Verdict,
    from_dict,
    to_dict,
)

SCAM = "fam_digital_arrest"
GENUINE = "gen_bank"
AUTH, ACC, THREAT, ISO = "mv_authority", "mv_accusation", "mv_threat", "mv_isolate"
URG, BLOCK, HAND, PAY = "mv_urgency", "mv_block_verify", "mv_handoff", "mv_payment"
PROOF = "mv_proof_prop"


def turn(moves: dict[str, float] | None = None, speaker: str = "unknown") -> Turn:
    return Turn(speaker=speaker, text="secret text", lang="en", moves=moves or {})


def one(*moves: str) -> Turn:
    return turn(dict.fromkeys(moves, 0.9))


def session(family: str, script: list[str]) -> Session:
    turns = [one(m) for m in script]
    return Session(
        1, "s", family, "decoy_01", "rc_comply", 0.5, turns, "timeout", "simulated", "sim_1", None
    )


def model(family: str, scripts: list[list[str]], n: int = 20) -> Counts:
    counts = Counts()
    for script in scripts * n:
        counts = update_counts(counts, session(family, script), shared=True)
    return counts


MODELS = {SCAM: model(SCAM, [[AUTH, ACC, BLOCK, ISO, THREAT, HAND, PAY, AUTH]])}
# Genuine bank desks claim authority and urgency; they never isolate or block checks.
NEGATIVES = {GENUINE: model(GENUINE, [[AUTH, URG, AUTH, URG]])}


def run(fragment: list[Turn], *, order_known: bool = False, **kw: object) -> Verdict:
    return align(fragment, MODELS, NEGATIVES, order_known=order_known, check_id="c1", **kw)


ARREST = turn({AUTH: 0.97, ACC: 0.94, BLOCK: 0.88, ISO: 0.91, THREAT: 0.83})
BANK = turn({AUTH: 0.95, URG: 0.9})


def test_appendix_a_digital_arrest_matches():
    v = run([ARREST], graph_version=7)
    assert (v.state, v.family_id, v.reply_key) == ("match", SCAM, "reply_match")
    assert (v.check_id, v.graph_version, v.evidence_obs) == ("c1", 7, [])
    assert v.next_moves == predict_next_from_set(MODELS[SCAM], SCAM, ARREST.moves)
    # A single linear script: only the step right after the message can be named.
    assert [m for m, _ in v.next_moves] == [HAND]
    assert "secret text" not in repr(v)


def test_appendix_a_next_steps_need_direct_transitions_in_the_counts():
    # The appendix's handoff, proof, payment come out when each of the three directly
    # follows some move in the message often enough; a first-order chain cannot see
    # two or three steps ahead.
    scripts = (
        [[AUTH, ACC, BLOCK, ISO, THREAT]] * 8
        + [[THREAT, HAND]] * 30
        + [[ISO, PROOF]] * 30
        + [[BLOCK, PAY]] * 20
    )
    models = {SCAM: model(SCAM, scripts, n=1)}
    v = align([ARREST], models, NEGATIVES, order_known=False, check_id="c1")
    assert v.state == "match"
    assert [m for m, _ in v.next_moves] == [HAND, PROOF, PAY]


def test_appendix_a_bank_message_does_not_match():
    v = run([BANK])
    assert (v.state, v.family_id, v.next_moves) == ("no_match", None, [])
    assert v.reply_key == "reply_no_match"
    assert v.score < 0


@pytest.mark.parametrize(
    "fragment",
    [[], [turn()], [turn({"mv_rapport": config.TAG_MIN / 2})], [turn({PAY: 0.9}, "target")]],
)
def test_nothing_kept_abstains(fragment):  # "Hello sir"
    v = run(fragment)
    assert (v.state, v.family_id, v.score) == ("no_match", None, 0.0)


def test_single_message_is_scored_the_same_whether_order_is_known():
    strong = turn({ISO: 0.95, BLOCK: 0.9})
    alone = run([strong], order_known=True, is_start=True)
    padded = run([strong, turn(), turn()], order_known=False)
    assert alone.state == "match"
    assert alone.score == padded.score


def test_ordered_fragment_matches_and_predicts_from_the_last_turn():
    v = run([one(AUTH), one(ACC), one(BLOCK), one(ISO)], order_known=True, is_start=True)
    assert (v.state, v.family_id) == ("match", SCAM)
    assert v.next_moves[0][0] == THREAT


def test_ordered_score_depends_on_order():
    turns = [one(BLOCK), one(ISO), one(THREAT)]
    assert run(turns, order_known=True).score > run(turns[::-1], order_known=True).score


def test_shuffled_unordered_fragment_scores_the_same():
    fragment = [one(AUTH), one(ISO), one(PAY), one(BLOCK)]
    for seed in range(5):
        shuffled = random.Random(seed).sample(fragment, k=len(fragment))
        got, want = run(shuffled), run(fragment)
        assert got.score == pytest.approx(want.score)
        assert dict(got.next_moves) == pytest.approx(dict(want.next_moves))


def test_gate_boundaries(monkeypatch):
    s = run([ARREST]).score
    monkeypatch.setattr(config, "GATE_MATCH", s)
    assert run([ARREST]).state == "match"
    monkeypatch.setattr(config, "GATE_MATCH", s + 1e-9)
    monkeypatch.setattr(config, "GATE_NEAR", s)
    near = run([ARREST])
    assert (near.state, near.family_id) == ("near_match", SCAM)
    monkeypatch.setattr(config, "GATE_NEAR", s + 1e-10)
    assert run([ARREST]).state == "no_match"


def test_match_and_near_match_reply_identically():
    moves = [(PAY, 0.5)]
    for lang in ("en", "hi"):
        match = replies.reply("match", SCAM, moves, lang)
        assert match == replies.reply("near_match", SCAM, moves, lang)


@pytest.mark.parametrize(
    "negatives",
    [{}, {GENUINE: Counts()}, {GENUINE: model(GENUINE, [[AUTH]])}],
    ids=["none", "no_counts", "starts_but_no_edges"],
)
def test_nothing_to_compare_with_abstains(negatives):
    v = align([ARREST], MODELS, negatives, order_known=False, check_id="c1")
    assert (v.state, v.family_id, v.score, v.next_moves) == ("no_match", None, 0.0, [])
    assert v.genuine_scores == {}


def test_models_without_data_are_skipped():
    empty = {"fam_empty": Counts(), "neg_empty": model("neg_empty", [[URG]])}
    v = align(
        [ARREST],
        {**MODELS, "fam_empty": empty["fam_empty"]},
        {**NEGATIVES, "neg_empty": empty["neg_empty"]},
        order_known=False,
        check_id="c1",
    )
    assert v == run([ARREST])
    none = align([ARREST], {"fam_empty": Counts()}, NEGATIVES, order_known=False, check_id="c1")
    assert (none.state, none.family_id, none.scam_scores) == ("no_match", None, {})


# Property "adding a genuine-contact turn never raises S" (technical-doc 5.4) is FALSE
# as documented, because S is divided by the number of kept turns. The two tests after
# this one are the counterexamples. What does hold: if S >= 0, the scoring rule does not
# change (order unknown, or order known with 2+ kept turns and the turn appended), and
# the added turn fits genuine contact at least as well as the scam, S does not rise.


def test_genuine_turn_does_not_raise_a_scam_leaning_score():
    rng = random.Random(0)
    scam_moves = [ACC, ISO, THREAT, BLOCK, HAND, PAY]
    genuine = one(URG)
    assert run([genuine]).score <= 0
    checked = 0
    for trial in range(30):
        fragment = [one(m) for m in rng.choices(scam_moves, k=rng.randint(1, 5))]
        before = run(fragment).score
        if before >= 0:
            checked += 1
            assert run([*fragment, genuine]).score <= before + 1e-12, trial
    assert checked > 10


def test_counterexample_negative_score_moves_towards_zero():
    bank = [one(AUTH, URG)]
    mild = one(AUTH)  # still genuine-leaning, but less so
    assert run([mild]).score < 0
    assert run([*bank, mild]).score > run(bank).score


def test_counterexample_second_ordered_turn_changes_the_scoring_rule():
    single = run([one(URG)], order_known=True)
    pair = run([one(URG), one(URG)], order_known=True)  # one transition over two turns
    # With these toy models the genuine pair even reaches "match": the scam family has
    # no row for URG, so it falls back to near-uniform and beats a well-observed model.
    assert pair.score > single.score


def test_one_way_script_with_three_genuine_shapes_judges_the_opening_message():
    # D-31: the script never returns to its opening move. Under the chain's true
    # stationary distribution mv_authority got 0.028 and this forward was no_match.
    scam_script = [AUTH, ACC, BLOCK, ISO, THREAT, HAND, PROOF, PAY]
    scam = model(SCAM, [scam_script])
    assert move_occupancy_dist(scam, SCAM)[0] > 0.1  # index 0 is mv_authority

    desk = [[AUTH, URG, AUTH, URG], [AUTH, URG], [AUTH, URG]]
    shapes = {"neg_bank": desk, "neg_courier": [[AUTH] * 3, [AUTH] * 2], "neg_kyc": desk}
    genuine = Counts(classes=dict.fromkeys(shapes, "genuine"))
    for family, scripts in shapes.items():
        for script in scripts:
            genuine = update_counts(genuine, session(family, script), shared=True)
    negatives = dict.fromkeys(shapes, genuine)

    got = {
        name: align([forward], {SCAM: scam}, negatives, order_known=True, check_id="c1")
        for name, forward in [("scam", ARREST), ("bank", BANK), ("hello", turn())]
    }
    assert {name: v.state for name, v in got.items()} == {
        "scam": "match",
        "bank": "no_match",
        "hello": "no_match",
    }
    assert got["bank"].score < 0 == got["hello"].score


def test_verdict_carries_raw_scores_per_model_for_the_trace():
    matched, missed = run([ARREST]), run([BANK])
    assert (matched.state, missed.state) == ("match", "no_match")
    for v, turns in ((matched, 1), (missed, 1), (run([one(PAY), one(ISO)]), 2)):
        assert set(v.scam_scores) == {SCAM}
        assert set(v.genuine_scores) == {GENUINE}
        gap = max(v.scam_scores.values()) - max(v.genuine_scores.values())
        assert v.score == pytest.approx(gap / turns)
    empty = run([turn()])
    assert (empty.scam_scores, empty.genuine_scores) == ({}, {})


def test_verdict_scores_round_trip_and_old_records_still_load():
    v = run([ARREST])
    data = json.loads(json.dumps(to_dict(v)))
    assert from_dict(Verdict, data) == v
    del data["scam_scores"], data["genuine_scores"]
    assert from_dict(Verdict, data).scam_scores == {}
    with pytest.raises(ValueError):
        from_dict(Verdict, {**data, "schema_version": SCHEMA_VERSION + 1})


ODD_TEXTS = ("", "\U0001f600" * 50, "x" * 100_000, "aapka आधार card 123 \u200d")


@pytest.mark.parametrize("text", ODD_TEXTS)
def test_never_raises_on_odd_text(text):
    for moves in ({}, {PAY: 0.9}):
        fragment = [Turn(speaker="unknown", text=text, lang="hi-Latn", moves=moves)]
        assert run(fragment, order_known=True).state in replies.STATE_KEYS


def test_repeating_a_no_move_turn_does_not_change_the_verdict():
    for order_known in (True, False):
        base = [one(BLOCK), one(ISO)]
        padded = [turn(), *base, turn(), turn(), turn()]
        assert run(padded, order_known=order_known) == run(base, order_known=order_known)


def test_state_is_monotonic_in_score():
    rank = {"no_match": 0, "near_match": 1, "match": 2}
    moves = [AUTH, ACC, THREAT, ISO, URG, BLOCK, HAND, PAY]
    for order_known in (True, False):
        rng = random.Random(3)
        got = [
            run([one(m) for m in rng.choices(moves, k=rng.randint(1, 5))], order_known=order_known)
            for _ in range(100)
        ]
        ranks = [rank[v.state] for v in sorted(got, key=lambda v: v.score)]
        assert ranks == sorted(ranks)
