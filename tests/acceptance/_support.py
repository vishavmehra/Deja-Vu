"""Shared data for the acceptance tests. All text is invented; no real values.

`KeywordTagger` is a stand-in for the move tagger. Nothing measured with it, or with the
fake store, is a result.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import pytest

from adapters.meko.store import Store
from agents import cartographer, librarian, verifier
from core.types import SCHEMA_VERSION, Session, Turn
from tests.live_guard import refusal
from tools import seed_negatives

ROOT = Path(__file__).resolve().parents[2]
NOW = "2026-12-25T10:00:00+00:00"
SALT = "acceptance-salt"
CONSOLE_KEY = "acceptance-console-key"
FAMILY = "fam_digital_arrest"

# design-doc Appendix A: the worked forward, its counter-example, and the AT-06 small talk.
ARREST = (
    "Madam this is Inspector Sharma, Mumbai Cyber Cell. Your Aadhaar is used in money "
    "laundering case. Do not disconnect and do not tell anyone, you are under digital arrest."
)
BANK = (
    "Dear customer, we noticed an unusual transaction on your card ending 4417. If this was "
    "not you, call the number on the back of your card."
)
HELLO = "Hello sir"
ARREST_MOVES = ("mv_authority", "mv_accusation", "mv_block_verify", "mv_isolate", "mv_threat")

# One invented line per move, in the order the toy script uses them.
LINES = {
    "mv_authority": "I am calling from the cyber department.",
    "mv_accusation": "Your identity number is linked to a laundering file.",
    "mv_block_verify": "Do not disconnect this call for any reason.",
    "mv_isolate": "Keep this secret from your family.",
    "mv_threat": "A warrant will be issued today.",
    "mv_handoff": "I am transferring you to my senior.",
    "mv_proof_prop": "See the stamped letter I have sent.",
    "mv_payment": "Move your savings to the holding account now.",
    "mv_urgency": "Act within ten minutes.",
}


class KeywordTagger:
    """Exact lines and the two Appendix A openings; everything else has no move."""

    def tag_many(
        self, texts: Sequence[str], max_sentences: int | None = None
    ) -> list[dict[str, float]]:
        return [self._tag(t) for t in texts]

    def _tag(self, text: str) -> dict[str, float]:
        low = text.lower()
        if "inspector sharma" in low:
            return dict.fromkeys(ARREST_MOVES, 0.9)
        if "dear customer" in low:
            return {"mv_authority": 0.9, "mv_urgency": 0.85}
        for move, line in LINES.items():
            if line.lower().rstrip(".") in low:
                return {move: 0.9}
        return {}


def script_session(
    number: int,
    moves: Sequence[str],
    *,
    family: str = FAMILY,
    decoy: str | None = None,
    scammer: str | None = None,
    rc: str = "rc_comply",
) -> Session:
    """One simulated decoy chat that walked through `moves`."""
    turns = []
    for move in moves:
        turns.append(Turn("scammer", LINES[move], "en", {}))
        turns.append(Turn("target", "Okay, I am listening.", "en", {}))
    return Session(
        SCHEMA_VERSION,
        f"ses_{number:03d}",
        family,
        decoy or f"decoy_{number % 2 + 1:02d}",
        rc,
        0.5,
        turns,
        "timeout",
        "simulated",
        scammer or f"sim_{number:03d}",
        None,
    )


def write_negatives(folder: Path) -> Path:
    """A genuine-contact model: a bank that names itself and asks for speed."""
    turns = [
        {"speaker": "sender", "text": "-", "moves": [m]}
        for m in ("mv_authority", "mv_urgency", "mv_authority", "mv_urgency")
    ]
    records = [
        {
            "conversation_id": f"neg-{i}",
            "negative_id": "neg_bank",
            "label": "bank fraud desk",
            "lang": "en",
            "turns": turns,
        }
        for i in range(10)
    ]
    path = folder / "negatives.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return path


def build_memory(store: Store, folder: Path, sessions: int = 12) -> None:
    """Shared memory built the real way: chats, cartographer, verifier, librarian."""
    for n in range(sessions):
        session = script_session(n, list(LINES)[:8])
        store.save_conversation(session, session.decoy_id)
    cartographer.run(store, tagger=KeywordTagger(), now=NOW)
    verifier.run(store, now=NOW)
    librarian.run(store, now=NOW)
    seed_negatives.seed(store, now=NOW, path=write_negatives(folder))


def write_scripts(folder: Path) -> Path:
    """Invented toy scripts, one per family. Never read from sim/scripts/."""

    def stage(move: str, *targets: object) -> dict:
        branches = [{"if_the_person": "replies", "go_to": t} for t in targets]
        return {"intent": "toy stage", "sample_lines": [LINES[move]], "branches": branches}

    scripts = {
        "type_a_toy": [
            stage("mv_authority", 2),
            stage("mv_threat", 3, 4),
            stage("mv_isolate", 4),
            stage("mv_payment", "end"),
        ],
        "type_b_toy": [
            stage("mv_authority", 2),
            stage("mv_urgency", 3),
            stage("mv_payment", "end"),
        ],
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, stages in scripts.items():
        (folder / f"{name}.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
    return folder


def live(*extra: str) -> list[pytest.MarkDecorator]:
    """Marks for a live test: opt-in (testing.md section 7), skipped with the reason.

    The reason names variables only, never their values.
    """
    wanted = ["MEKO_API_KEY", "MEKO_DATAPACK_OPS", *extra]
    missing = [name for name in wanted if not os.environ.get(name)]
    reason = f"needs live Meko: {', '.join(missing)} not set"
    refused = refusal(os.environ)
    return [
        pytest.mark.integration,
        pytest.mark.skipif(bool(missing), reason=reason),
        pytest.mark.skipif(bool(refused), reason=refused),
    ]


def live_llm_vars() -> tuple[str, ...]:
    provider = os.environ.get("LLM_PROVIDER", "").upper()
    keys = (f"{provider}_API_KEY", f"{provider}_MODEL") if provider else ()
    return ("LLM_PROVIDER", "DV_ENTITY_SALT", *keys)
