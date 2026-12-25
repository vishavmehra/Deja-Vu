"""Record types shared by every module (technical-doc section 3.1). Standard library only."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypeVar, get_args

SCHEMA_VERSION = 1

Move = Literal[
    "mv_authority",
    "mv_accusation",
    "mv_threat",
    "mv_isolate",
    "mv_urgency",
    "mv_proof_prop",
    "mv_block_verify",
    "mv_reward",
    "mv_rapport",
    "mv_handoff",
    "mv_install",
    "mv_payment",
]

ResponseClass = Literal[
    "rc_comply", "rc_question", "rc_refuse", "rc_stall", "rc_verify", "rc_family"
]

EntityKind = Literal["upi", "account", "ifsc", "phone", "url", "app", "wallet"]


@dataclass(frozen=True)
class Turn:
    speaker: Literal["scammer", "target", "unknown"]
    text: str  # raw text; never logged outside Meko conversations
    lang: str  # "hi", "en", "hi-Latn"
    moves: dict[Move, float]  # calibrated probabilities from the tagger


@dataclass(frozen=True)
class Session:
    schema_version: int
    session_id: str
    family_hint: str | None
    decoy_id: str
    response_class: ResponseClass
    propensity: float  # probability the strategist gave this assignment
    turns: list[Turn]
    ended: Literal["payment_reached", "scammer_left", "timeout", "decoy_detected"]
    source: Literal["simulated", "real"]
    scammer_id: str
    assign_id: str | None


@dataclass(frozen=True)
class Observation:
    schema_version: int
    obs_id: str
    family_id: str
    kind: Literal["transition", "entity", "slot"]
    payload: dict  # e.g. {"from": "mv_isolate", "to": "mv_handoff", "given": "rc_refuse"}
    decoy_id: str
    session_id: str
    status: Literal["private", "shared", "quarantined"]


@dataclass(frozen=True)
class Entity:
    schema_version: int
    entity_id: str
    kind: EntityKind
    value_hash: str  # salted hash; raw value kept only in the evidence artifact
    first_seen: str  # ISO 8601 UTC
    sessions: list[str]
    tier: Literal["single", "provisional", "confirmed"]


@dataclass(frozen=True)
class EntityHit:
    """One extraction result. Holds the raw value: in memory only, before hashing."""

    kind: EntityKind
    value: str
    turn_index: int


@dataclass(frozen=True)
class Assignment:
    schema_version: int
    assign_id: str
    decoy_id: str
    family_id: str
    move: Move
    response_class: ResponseClass
    propensity: float
    reason: str


@dataclass(frozen=True)
class Verdict:
    schema_version: int
    check_id: str
    state: Literal["match", "near_match", "no_match"]  # near_match replies exactly as match
    family_id: str | None
    score: float  # length-normalised log-likelihood ratio
    next_moves: list[tuple[Move, float]]
    graph_version: int
    evidence_obs: list[str]
    reply_key: str  # key into core/replies.py
    # Operator trace only, never shown to a person: model id -> raw fragment score,
    # before the max and the length normalisation. Empty when no turn was scored.
    scam_scores: dict[str, float] = field(default_factory=dict)
    genuine_scores: dict[str, float] = field(default_factory=dict)


T = TypeVar("T")


def check_schema_version(v: int) -> None:
    """Refuse a record written by a newer schema than this reader knows (I-13)."""
    if v > SCHEMA_VERSION:
        raise ValueError(f"schema_version {v} is newer than supported {SCHEMA_VERSION}")


def _check_moves(cls: type, fields: dict[str, Any]) -> None:
    """Refuse a stored record naming a move outside the 12; never remap it (flow 12.4)."""
    names = [fields[k] for k in ("move", "from_move", "to_move") if k in fields]
    if cls is Session:
        names += [move for turn in fields["turns"] for move in turn["moves"]]
    elif cls is Verdict:
        names += [pair[0] for pair in fields["next_moves"]]
    elif cls is Observation and fields["kind"] == "transition":
        names += [fields["payload"][k] for k in ("from", "to") if k in fields["payload"]]
    for name in names:
        # core/taxonomy.py builds MOVES from this Literal (importing it here would be a cycle)
        if name not in get_args(Move):
            raise ValueError(f"unknown move name {name!r} in stored {cls.__name__}")


def to_dict(record: Any) -> dict[str, Any]:
    """Dataclass record to a JSON-serialisable dict."""
    return asdict(record)


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Rebuild a record from its JSON form. Checks schema_version and move names."""
    fields = dict(data)
    if "schema_version" in fields:
        check_schema_version(fields["schema_version"])
    _check_moves(cls, fields)
    if cls is Session:
        fields["turns"] = [Turn(**t) for t in fields["turns"]]
    elif cls is Verdict:
        fields["next_moves"] = [tuple(pair) for pair in fields["next_moves"]]
    return cls(**fields)
