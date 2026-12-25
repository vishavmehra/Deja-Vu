"""Store-only record shapes. Types shared with the rest of the system live in core/types.py."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from core.types import SCHEMA_VERSION, Move, ResponseClass

Marker = Literal["tagged", "traced"]
Source = Literal["real", "simulated"]


@dataclass(frozen=True)
class SearchHit:
    ref_id: str  # obs_id or knowledge document id
    kind: Literal["observation", "knowledge"]
    text: str
    score: float  # relevance, higher is better
    family_id: str | None = None


@dataclass(frozen=True)
class SearchMeta:
    """What Meko said about one datapack's last search (U-02, tokens per lookup). Not stored."""

    datapack: str
    match_quality: str | None = None  # "high" / "mid" / "low" band
    agent_hint: str | None = None
    token_savings: dict[str, Any] | None = None


@dataclass(frozen=True)
class LearningGap:
    """One datapack's self-learning report: quality and open to-dos, as Meko returned it."""

    datapack: str
    report: dict[str, Any]


@dataclass(frozen=True)
class Family:
    family_id: str
    label: str
    scam_class: str
    created_at: str  # ISO 8601 UTC, passed in by the caller
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class EdgeRow:
    """A stored edge, or (on write) the amounts to add to it."""

    family_id: str
    from_move: Move
    to_move: Move
    response_class: ResponseClass
    count: int = 0  # every session; the strategist reads this
    shared_count: int = 0  # corroborated only; checker, prediction and playbook read this
    weighted_count: float = 0.0  # propensity-weighted
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class StartRow:
    family_id: str
    move: Move
    count: int
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class GraphVersionRow:
    family_id: str
    version: int
    created_at: str
    artifact_hash: str
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class BenchmarkRow:
    run_id: str
    seed: int
    condition: str
    metric: str
    value: float
    n: int
    ci_low: float
    ci_high: float
    source: Source  # no default: a row is never silently real or simulated (I-8)
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class TraceRecord:
    trace_id: str
    agent_id: str
    payload: dict[str, Any]
    schema_version: int = SCHEMA_VERSION
