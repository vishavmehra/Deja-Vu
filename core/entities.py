"""Deterministic entity extraction (technical-doc section 5.9; constraints I-9, I-10).

Patterns only, scammer turns only. No model, network, clock, disk or environment.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence

from core.types import SCHEMA_VERSION, Entity, EntityHit, Turn

# UPI handles. Sources (checked 2026-12-24):
#   https://angelone.in/announcements/market/approved-upi-handles-list-for-ipo-application
#     (NPCI data as of 2022-10-03)
#   https://npci.org.in/what-we-do/upi/3rd-party-apps
#     (Paytm, WhatsApp, Amazon Pay handles; read through search results only)
# The list is not guaranteed complete. An unlisted handle is not extracted.
UPI_HANDLES = frozenset(
    """
    abcdicici allbank apl aubank axisbank axl bandhan barodampay citi citigold
    dbs dlb federal freecharge hsbc ibl icici idbi ikwik indianbank indus kbl
    kotak okaxis okhdfcbank okicici oksbi paytm pthdfc ptaxis ptsbi ptyes rapl
    rbl sbi sib uboi uco unionbank unionbankofindia upi waaxis wahdfcbank
    waicici wasbi yapl ybl yesbank
    """.split()
)
# Reserved for fixtures and simulators so no demo value can belong to a real person.
TEST_UPI_HANDLES = frozenset({"dvtest"})

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_URL = re.compile(
    r"(?<![\w@.\-])(?:(?:https?://|www\.)[^\s<>\"'।]+"
    r"|(?:[a-z0-9\-]+\.)+(?:com|in|net|org|info|xyz|top|online|site|live|shop|link|app|io|cc|ly|club)"
    r"(?![\w\-@])(?:/[^\s<>\"'।]*)?)",
    re.IGNORECASE,
)
# The lookahead rejects e-mail addresses such as name@sbi.co.in.
_UPI = re.compile(
    r"(?<![\w.\-@])([a-z0-9][a-z0-9.\-_]+)@([a-z]{2,64})(?![\w@\-]|\.\w)", re.IGNORECASE
)
_IFSC = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{4}0[A-Za-z0-9]{6}(?![A-Za-z0-9])")
_WALLETS = (
    re.compile(r"(?<!\w)0x[0-9a-fA-F]{40}(?!\w)"),  # Ethereum style
    re.compile(r"(?<!\w)bc1[02-9ac-hj-np-z]{25,59}(?!\w)"),  # Bitcoin bech32
    # Bitcoin legacy and Tron: base58, must mix digits, upper and lower case.
    re.compile(
        r"(?<!\w)(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z])"
        r"(?:[13][1-9A-HJ-NP-Za-km-z]{25,34}|T[1-9A-HJ-NP-Za-km-z]{33})(?!\w)"
    ),
)

_DIGIT_RUN = re.compile(r"(?<![\w+.,/])\+?\d+(?:[ \-]\d+)*(?![\w/]|[.,]\d)")
_DATE = re.compile(r"\d{1,4}-\d{1,2}-\d{1,4}(?!\d)")

_ACCOUNT_WORDS = (
    r"(?:(?<![a-z])(?:account|a/c|acct|acc|ac(?= no)|beneficiary|kh?aa?t[ae])(?![a-z])"
    r"|खाता|खाते|अकाउंट|अकाउन्ट)"
)
_NUMBER_WORDS = r"(?:number|num|no|nambar|नंबर|नम्बर|संख्या)"
_LINK_WORDS = r"(?:(?:is|hai|h)(?![a-z])|है|[:=#.\-]|\s)*"
_ACCOUNT_NEAR = re.compile(_ACCOUNT_WORDS)
_ACCOUNT_LABEL = re.compile(rf"{_ACCOUNT_WORDS}\s*{_NUMBER_WORDS}?{_LINK_WORDS}$")
# A number introduced by one of these is a reference, an amount or an ID.
_REFERENCE_LABEL = re.compile(
    r"(?:(?<![a-z])(?:order|otp|ref|reference|txn|transaction|utr|ticket|tracking|awb|pnr|fir"
    r"|complaint|case|consignment|invoice|booking|docket|parcel|aadhaa?r|id|rs|inr)(?![a-z])"
    r"|₹|ओटीपी|ऑर्डर|रुपये)"
    rf"\s*(?:id|code|{_NUMBER_WORDS})?{_LINK_WORDS}$"
)
_AMOUNT_SUFFIX = re.compile(r"\s*(?:(?:rupees|rupaye|rs|inr)(?![a-z])|/-|रुपये|रुपए)")
_WINDOW = 40  # characters each side that count as "near" account vocabulary


def _mask(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def _digit_candidates(text: str) -> Iterator[tuple[int, int]]:
    """Spans of digit runs; grouped writing (98765 43210) stays one span."""
    for run in _DIGIT_RUN.finditer(text):
        groups = list(re.finditer(r"\d+", run.group()))
        if any(len(g.group()) >= 9 for g in groups):
            for g in groups:
                yield run.start() + g.start(), run.start() + g.end()
        else:
            yield run.start(), run.end()


def _classify_number(text: str, start: int, end: int) -> tuple[str, str] | None:
    raw = text[start:end]
    digits = re.sub(r"\D", "", raw)
    if not 9 <= len(digits) <= 18 or _DATE.match(raw):
        return None
    before = text[max(0, start - _WINDOW) : start].lower()
    after = text[end : end + _WINDOW].lower()
    if _REFERENCE_LABEL.search(before) or _AMOUNT_SUFFIX.match(after):
        return None
    if _ACCOUNT_LABEL.search(before):
        return "account", digits
    phone = re.fullmatch(r"(?:91|0)?([6-9]\d{9})", digits)
    if phone:
        return "phone", phone.group(1)
    if _ACCOUNT_NEAR.search(before) or _ACCOUNT_NEAR.search(after):
        return "account", digits
    return None


def _scan(text: str) -> list[tuple[str, str]]:
    """All (kind, normalised value) pairs in one message, in reading order."""
    text = text.translate(_DEVANAGARI_DIGITS)
    found: list[tuple[int, str, str]] = []

    # Each match is blanked out so later patterns cannot re-read part of it.
    for m in _URL.finditer(text):
        url = m.group().rstrip(".,;:!?)]}")
        found.append((m.start(), "url", url))
        text = _mask(text, m.start(), m.end())
    for m in _UPI.finditer(text):
        if m.group(2).lower() in UPI_HANDLES | TEST_UPI_HANDLES:
            found.append((m.start(), "upi", m.group().lower()))
            text = _mask(text, m.start(), m.end())
    for m in _IFSC.finditer(text):
        found.append((m.start(), "ifsc", m.group().upper()))
        text = _mask(text, m.start(), m.end())
    for pattern in _WALLETS:
        for m in pattern.finditer(text):
            found.append((m.start(), "wallet", m.group()))
            text = _mask(text, m.start(), m.end())
    for start, end in _digit_candidates(text):
        hit = _classify_number(text, start, end)
        if hit:
            found.append((start, *hit))

    return [(kind, value) for _, kind, value in sorted(found)]


def _compact(text: str) -> str:
    return re.sub(r"[\s\-]", "", text.translate(_DEVANAGARI_DIGITS).lower())


def extract_entities(turns: Sequence[Turn]) -> list[EntityHit]:
    """First scammer-turn occurrence of each entity.

    A value the target wrote earlier is never extracted: it may be the target's own.
    Turns by "unknown" speakers are ignored.
    """
    hits: list[EntityHit] = []
    seen: set[tuple[str, str]] = set()
    target_texts: list[str] = []
    for index, turn in enumerate(turns):
        if turn.speaker == "target":
            target_texts.append(_compact(turn.text))
        if turn.speaker != "scammer":
            continue
        for kind, value in _scan(turn.text):
            if (kind, value) in seen:
                continue
            if any(_compact(value) in said for said in target_texts):
                continue
            seen.add((kind, value))
            hits.append(EntityHit(kind=kind, value=value, turn_index=index))
    return hits


def hash_value(value: str, salt: str) -> str:
    """Salted SHA-256, hex. The salt is a secret supplied by the caller."""
    if not salt:
        raise ValueError("salt must not be empty")
    return hashlib.sha256(f"{salt}\x00{value}".encode()).hexdigest()


def build_entity(
    hits: Sequence[EntityHit], session_ids: Sequence[str], salt: str, first_seen: str
) -> Entity:
    """Record for one entity seen in `session_ids`. Holds no raw value and no score.

    `first_seen` is ISO 8601 UTC. Tier promotion is P1, so every record is "single".
    """
    keys = {(h.kind, h.value) for h in hits}
    if len(keys) != 1:
        raise ValueError("hits must be non-empty and all describe one entity")
    kind, value = keys.pop()
    return Entity(
        schema_version=SCHEMA_VERSION,
        entity_id=f"ent_{hash_value(f'{kind}:{value}', salt)[:16]}",
        kind=kind,
        value_hash=hash_value(value, salt),
        first_seen=first_seen,
        sessions=sorted(set(session_ids)),
        tier="single",
    )
