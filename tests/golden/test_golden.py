"""Fixed inputs give fixed outputs (docs/testing.md section 4).

Tagger probabilities are stored as data, so no model is involved. A failure is a finding:
never regenerate the files in expected/ without the owner's yes.
"""

import json
import random
from pathlib import Path

import pytest

from core import replies
from core.align import align
from core.coverage import Sighting, missing_mass
from core.script_model import Counts, next_dist, session_transitions, to_rows, update_counts
from core.types import Session, Turn

HERE = Path(__file__).parent


def _session(family: str, moves: list[str], rc: str = "rc_comply", p: float = 0.5, sid: str = "s"):
    turns = [Turn("scammer", "", "en", {m: 0.9}) for m in moves]
    return Session(1, sid, family, "decoy_01", rc, p, turns, "timeout", "simulated", "sim_1", None)


def _sessions(rows: list[dict]) -> list[Session]:
    return [
        _session(r["family"], r["moves"], r["response_class"], r["propensity"], r["session_id"])
        for r in rows
    ]


def _counts(sessions: list[Session]) -> Counts:
    counts = Counts()
    for s in sessions:
        counts = update_counts(counts, s, shared=True)
    return counts


def _models(spec: dict[str, list]) -> dict[str, Counts]:
    return {
        family: _counts([_session(family, moves) for moves, n in scripts for _ in range(n)])
        for family, scripts in spec.items()
    }


def counts_small(data: dict) -> dict:
    return to_rows(_counts(_sessions(data["sessions"])))


def dist_small(data: dict) -> list:
    counts = _counts(_sessions(data["sessions"]))
    out = []
    for move, rc in data["pairs"]:
        family = "fam_investment" if move == "mv_reward" else "fam_digital_arrest"
        out.append(next_dist(counts, family, move, rc))
    return out


def verdict(data: dict) -> dict:
    v = align(
        [Turn("unknown", "", "en", moves) for moves in data["fragment"]],
        _models(data["scam"]),
        _models(data["negatives"]),
        order_known=False,
        check_id="c1",
    )
    return {
        "state": v.state,
        "family_id": v.family_id,
        "reply_key": v.reply_key,
        "next_moves": [move for move, _ in v.next_moves],
    }


def coverage_small(data: dict) -> dict:
    seen = [
        Sighting((s.family_hint, *t), s.session_id, s.propensity)
        for s in _sessions(data["sessions"])
        for t in session_transitions(s)
    ]
    estimate, (low, high) = missing_mass(seen, random.Random(data["seed"]))
    return {"estimate": estimate, "ci_low": low, "ci_high": high}


def replies_all(data: dict) -> dict:
    next_moves = [tuple(pair) for pair in data["next_moves"]]
    return {
        f"{state}/{lang}": replies.reply(state, None, next_moves, lang)
        for state in data["states"]
        for lang in data["langs"]
    }


CASES = {
    "counts_small": counts_small,
    "dist_small": dist_small,
    "verdict_arrest": verdict,
    "verdict_bank": verdict,
    "coverage_small": coverage_small,
    "replies_all": replies_all,
}


def _approx(value):
    """Floats compared to 1e-9 at any depth."""
    if isinstance(value, dict):
        return {k: _approx(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_approx(v) for v in value]
    return pytest.approx(value, abs=1e-9) if isinstance(value, float) else value


def _load(folder: str, name: str):
    return json.loads((HERE / folder / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", CASES)
def test_golden(name: str) -> None:
    assert CASES[name](_load("inputs", name)) == _approx(_load("expected", name))
