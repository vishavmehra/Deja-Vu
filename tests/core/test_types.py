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
