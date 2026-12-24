"""Entity extraction (I-9, I-10). Every value here is invented."""

from dataclasses import fields

import pytest

from core.entities import build_entity, extract_entities, hash_value
from core.types import Entity, EntityHit, Turn


def turn(text: str, speaker: str = "scammer") -> Turn:
    return Turn(speaker=speaker, text=text, lang="en", moves={})


def found(text: str) -> list[tuple[str, str]]:
    return [(h.kind, h.value) for h in extract_entities([turn(text)])]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Pay to Officer.Desk@dvtest now.", ("upi", "officer.desk@dvtest")),
        ("Send on sim.fake0000@okaxis", ("upi", "sim.fake0000@okaxis")),
        ("IFSC code is zzzz0000001", ("ifsc", "ZZZZ0000001")),
        ("Account number: 000011112222", ("account", "000011112222")),
        ("Transfer to a/c no. 1111 2222 3333", ("account", "111122223333")),
        ("paise is khate mein bhejo 222233334444", ("account", "222233334444")),
        ("इस खाते में भेजें: 333344445555", ("account", "333344445555")),
        ("खाता संख्या ३३३३४४४४५५५५ है", ("account", "333344445555")),
        ("999900001111 is the beneficiary", ("account", "999900001111")),
        ("account number 9000000001", ("account", "9000000001")),
        ("Call me on 9000000001.", ("phone", "9000000001")),
        ("WhatsApp +91 90000-00002", ("phone", "9000000002")),
        ("Your account is blocked, call 9000000003", ("phone", "9000000003")),
        (
            "Open http://fake-kyc.example.in/verify?x=1.",
            ("url", "http://fake-kyc.example.in/verify?x=1"),
        ),
        ("visit fake-bank-kyc.xyz/login today", ("url", "fake-bank-kyc.xyz/login")),
        ("USDT to 0x" + "ab12" * 10, ("wallet", "0x" + "ab12" * 10)),
        ("BTC: bc1" + "q" * 30, ("wallet", "bc1" + "q" * 30)),
    ],
)
def test_positives(text: str, expected: tuple[str, str]) -> None:
    assert found(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "Your OTP is 482913",
        "Order ID 9000000001 has shipped",
        "Transaction ref no: 123456789012 for your account",
        "UTR 123456789012 credited to account",
        "Pay Rs 900000000 from your account",
        "₹9000000001",
        "Deposit 500000000 rupees in the account",
        "Limit is 1,00,00,000 on the account",
        "Account blocked on 24-12-2026",
        "Parcel 123456789012 is held",
        "Call before 10:30 about case 4521/2026",
        "mail me at someone@example.com",
        "write to desk@sbi.co.example",
        "find me @fakehandle",
        "code ABCD1234567",
        "number 1234567890123",
    ],
)
def test_look_alike_negatives(text: str) -> None:
    assert [h for h in found(text) if h[0] != "url"] == []


def test_mixed_message_keeps_reading_order() -> None:
    text = "Account 000011112222 IFSC ZZZZ0000001 then call 9000000001 9000000002"
    assert found(text) == [
        ("account", "000011112222"),
        ("ifsc", "ZZZZ0000001"),
        ("phone", "9000000001"),
        ("phone", "9000000002"),
    ]


def test_target_turns_yield_nothing() -> None:
    assert extract_entities([turn("my upi is me@dvtest", "target")]) == []


@pytest.mark.parametrize(
    ("said", "repeated"),
    [
        ("my number is +91 90000 00001", "So 9000000001 is yours, call 9000000001"),
        ("mine is Me@dvtest", "I will refund me@dvtest"),
        ("000011112222", "your account 0000 1111 2222 is frozen"),
    ],
)
def test_value_first_seen_in_target_turn_is_never_extracted(said: str, repeated: str) -> None:
    assert extract_entities([turn(said, "target"), turn(repeated)]) == []


def test_value_first_seen_in_scammer_turn_survives_target_echo() -> None:
    turns = [
        turn("pay desk@dvtest"),
        turn("desk@dvtest?", "target"),
        turn("yes desk@dvtest"),
    ]
    assert extract_entities(turns) == [EntityHit("upi", "desk@dvtest", 0)]


def test_unknown_speaker_turns_are_ignored() -> None:
    turns = [turn("pay desk@dvtest", "unknown"), turn("pay desk@dvtest")]
    assert extract_entities(turns[:1]) == []
    assert extract_entities(turns) == [EntityHit("upi", "desk@dvtest", 1)]


def test_hash_is_deterministic_and_salted() -> None:
    digest = hash_value("desk@dvtest", "salt-a")
    assert digest == hash_value("desk@dvtest", "salt-a")
    assert digest != hash_value("desk@dvtest", "salt-b")
    assert len(digest) == 64
    with pytest.raises(ValueError):
        hash_value("desk@dvtest", "")


def test_build_entity_stores_hash_not_value() -> None:
    hits = extract_entities([turn("pay desk@dvtest")])
    entity = build_entity(hits, ["s2", "s1", "s2"], "salt-a", "2026-12-24T00:00:00Z")
    assert entity.kind == "upi"
    assert entity.value_hash == hash_value("desk@dvtest", "salt-a")
    assert entity.sessions == ["s1", "s2"]
    assert entity.tier == "single"
    assert "desk@dvtest" not in repr(entity)
    assert entity == build_entity(hits, ["s1", "s2"], "salt-a", "2026-12-24T00:00:00Z")


def test_build_entity_rejects_empty_or_mixed_hits() -> None:
    mixed = [EntityHit("upi", "a@dvtest", 0), EntityHit("upi", "b@dvtest", 0)]
    for hits in ([], mixed):
        with pytest.raises(ValueError):
            build_entity(hits, ["s1"], "salt-a", "2026-12-24T00:00:00Z")


def test_entity_record_has_no_score_risk_or_verdict_field() -> None:
    names = [f.name for f in fields(Entity)]
    assert not [n for n in names if any(w in n for w in ("score", "risk", "verdict"))]
