import json
from dataclasses import fields

import pytest

from core.types import (
    SCHEMA_VERSION,
    Assignment,
    Entity,
    Observation,
    Session,
    Turn,
    Verdict,
    check_schema_version,
    from_dict,
    to_dict,
)


def _roundtrip(record):
    return from_dict(type(record), json.loads(json.dumps(to_dict(record))))


def test_session_and_verdict_roundtrip_through_json():
    session = Session(
        SCHEMA_VERSION,
        "s1",
        None,
        "decoy_01",
        "rc_refuse",
        0.5,
        [Turn("scammer", "hi", "en", {"mv_threat": 0.9})],
        "timeout",
        "simulated",
        "scm_1",
        None,
    )
    verdict = Verdict(1, "c1", "match", None, 1.3, [("mv_payment", 0.6)], 1, ["o1"], "reply_match")
    assert _roundtrip(session) == session
    assert _roundtrip(verdict) == verdict


def test_newer_schema_version_is_refused():
    check_schema_version(SCHEMA_VERSION)
    with pytest.raises(ValueError):
        check_schema_version(SCHEMA_VERSION + 1)
    with pytest.raises(ValueError):
        from_dict(Verdict, {"schema_version": SCHEMA_VERSION + 1})


def test_no_raw_text_on_verdict_and_no_score_on_entity():
    assert "text" not in {f.name for f in fields(Verdict)}
    assert not {"score", "risk", "verdict"} & {f.name for f in fields(Entity)}


@pytest.mark.parametrize("record", [Session, Observation, Entity, Assignment, Verdict])
def test_every_stored_record_carries_schema_version(record):
    assert fields(record)[0].name == "schema_version"


@pytest.mark.parametrize(
    "record",
    [
        Observation(1, "o1", "fam_digital_arrest", "slot", {}, "decoy_01", "s1", "private"),
        Entity(1, "ent_1", "upi", "h", "2026-12-25T00:00:00Z", ["s1"], "single"),
        Assignment(1, "a1", "decoy_01", "fam_investment", "mv_reward", "rc_stall", 0.5, "gap"),
    ],
)
def test_other_stored_records_roundtrip_through_json(record):
    assert _roundtrip(record) == record


_TURN = {"speaker": "scammer", "text": "-", "lang": "en", "moves": {"mv_other": 0.9}}


@pytest.mark.parametrize(
    ("cls", "data"),
    [
        (Session, {"turns": [_TURN]}),
        (Assignment, {"move": "mv_other"}),
        (Verdict, {"next_moves": [["mv_other", 0.5]]}),
        (Observation, {"kind": "transition", "payload": {"from": "mv_threat", "to": "mv_other"}}),
    ],
)
def test_unknown_move_name_in_stored_data_is_refused(cls, data):
    with pytest.raises(ValueError, match="unknown move name 'mv_other'"):
        from_dict(cls, {"schema_version": SCHEMA_VERSION, **data})


def test_a_turn_with_no_move_is_accepted():
    turn = Turn("target", "-", "en", {})
    session = Session(1, "s", "neg_bank", "decoy_01", "rc_refuse", 1.0, [turn], "timeout",
                      "simulated", "scm_1", None)  # fmt: skip
    assert _roundtrip(session) == session
