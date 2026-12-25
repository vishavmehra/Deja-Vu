"""Checker: the checking plane (technical-doc 5.4, 5.5 and Appendix B).

No language model is reachable from here (I-1) and every sentence returned comes from
`core.replies` (I-2). The forwarded text is normalised and tagged, then dropped: it is never
stored, searched, logged or traced. Anything that goes wrong ends in the fixed no-match
reply, which still says not to pay.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from adapters.meko.records import EdgeRow, StartRow
from adapters.meko.store import Store
from core import config, replies
from core.align import align
from core.script_model import Counts, from_rows
from core.types import SCHEMA_VERSION, Move, Turn, Verdict, to_dict
from tagger.model import get_tagger
from tagger.normalise import normalise

AGENT_ID = "checker"
GENUINE_CLASS = "genuine"  # `family.scam_class` of a genuine-contact (hard-negative) model
_DEFAULT_LANG = "en"

log = logging.getLogger(__name__)


class Tagger(Protocol):
    def tag_many(self, texts: Sequence[str], max_sentences: int = ...) -> list[dict[Move, float]]:
        """One {move: probability} per text."""
        ...


def check(
    text: str,
    lang: str,
    store: Store,
    *,
    check_id: str,
    money_moved: bool = False,
    tagger: Tagger | None = None,
    now: str | None = None,
) -> tuple[str, str]:
    """Return (fixed reply, check_id) for a forwarded message. Never raises on bad input
    or on a failing tagger or store. `now` (ISO 8601 UTC) is traced as `checked_at`."""
    if lang != "hi-Latn" and lang not in replies.REPLIES["reply_no_match"]:
        lang = _DEFAULT_LANG
    try:
        verdict = _verdict(text, lang, store, check_id, money_moved, tagger, now)
        reply = replies.reply(
            verdict.state, verdict.family_id, verdict.next_moves, lang, money_moved
        )
    except Exception as error:
        # The type only: an exception message can quote the forwarded text.
        log.warning("check %s degraded: %s", check_id, type(error).__name__)
        reply = replies.reply("no_match", None, [], lang, money_moved)
        _trace_degraded(store, check_id, type(error).__name__, money_moved, now)
    return reply, check_id


def _verdict(
    text: str,
    lang: str,
    store: Store,
    check_id: str,
    money_moved: bool,
    tagger: Tagger | None,
    now: str | None,
) -> Verdict:
    """Tag, align against shared memory and write the decision trace."""
    stage_ms: dict[str, float] = {}  # per-stage timings, for the trace only
    mark = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal mark
        previous, mark = mark, time.perf_counter()
        stage_ms[stage] = round((mark - previous) * 1000, 1)

    lines = [line for raw in text.splitlines() if (line := normalise(raw))]
    line_count = len(lines)
    if line_count > config.CHECK_MAX_LINES:  # bound the tagging work without dropping text
        last = config.CHECK_MAX_LINES - 1
        lines[last:] = [" ".join(lines[last:])]
    tagged = []
    if lines:
        tagger = tagger or get_tagger()
        tagged = tagger.tag_many(lines, max_sentences=config.CHECK_MAX_SENTENCES)
    turns = [
        # `text` stays empty: alignment does not need it, so it goes no further than the tagger.
        Turn("unknown", "", lang, {m: p for m, p in probs.items() if p > config.TAG_MIN})
        for probs in tagged
    ]
    seen = sorted({m for turn in turns for m in turn.moves})
    lap("tag")

    families = store.list_families()
    classes = {f.family_id: f.scam_class for f in families}
    genuine = sorted(f for f, c in classes.items() if c == GENUINE_CLASS)
    scam = sorted(f for f, c in classes.items() if c != GENUINE_CLASS)
    # Search by move names, not by the person's words.
    hits = store.search(" ".join(seen))[: config.CANDIDATE_TOP_N] if seen else []
    found = {hit.family_id for hit in hits}
    candidates = [f for f in scam if f in found] or scam
    lap("candidates")

    edges, starts = store.list_edges(), store.list_starts()  # one read each, all models
    scam_counts = _shared_counts(edges, starts, candidates, classes)
    genuine_counts = _shared_counts(edges, starts, genuine, classes)  # never pruned
    lap("counts")
    # Lines of one pasted chat are in the order written; align treats a lone line as unordered.
    verdict = align(
        turns,
        dict.fromkeys(scam_counts.edges, scam_counts),
        dict.fromkeys(genuine_counts.edges, genuine_counts),
        order_known=True,
        check_id=check_id,
    )
    if money_moved:  # the key of the reply actually shown
        verdict = replace(verdict, reply_key="reply_money_moved")

    if verdict.family_id is not None:
        versions = store.list_graph_versions(verdict.family_id)
        reached = {*seen, *(move for move, _ in verdict.next_moves)}
        evidence = [
            o.obs_id
            for o in store.list_observations(
                family=verdict.family_id, status="shared", kind="transition"
            )
            if o.payload.get("from") in seen and o.payload.get("to") in reached
        ]
        verdict = replace(
            verdict,
            graph_version=versions[-1].version if versions else 0,
            evidence_obs=sorted(evidence),
        )
    lap("align")

    store.write_trace(
        check_id,
        AGENT_ID,
        {
            "schema_version": SCHEMA_VERSION,
            "verdict": to_dict(verdict),
            "moves": [turn.moves for turn in turns],
            "lines": line_count,  # over CHECK_MAX_LINES the tail was tagged as one line
            "stage_ms": stage_ms,
            "candidates": sorted(scam_counts.edges),
            "genuine_models": sorted(genuine_counts.edges),
            "gate_match": config.GATE_MATCH,
            "gate_near": config.GATE_NEAR,
            "lang": lang,
            "money_moved": money_moved,
            "checked_at": now,
        },
    )
    return verdict


def _trace_degraded(
    store: Store, check_id: str, reason: str, money_moved: bool, now: str | None
) -> None:
    """A minimal trace so a degraded check can still be looked up. Best effort."""
    try:
        store.write_trace(
            check_id,
            AGENT_ID,
            {
                "schema_version": SCHEMA_VERSION,
                # Nested like a full check, which is how the trace readers recognise one.
                "verdict": {
                    "state": "no_match",
                    "evidence_obs": [],
                    "reply_key": "reply_money_moved" if money_moved else "reply_no_match",
                },
                "degraded": True,
                "reason": reason,
                "checked_at": now,
            },
        )
    except Exception as error:
        log.warning("check %s not traced: %s", check_id, type(error).__name__)


def _shared_counts(
    edges: list[EdgeRow], starts: list[StartRow], family_ids: list[str], classes: dict[str, str]
) -> Counts:
    """Counts built from corroborated rows only; a family with none is left out."""
    wanted = set(family_ids)
    return from_rows(
        [to_dict(e) for e in edges if e.family_id in wanted and e.shared_count > 0],
        [to_dict(s) for s in starts if s.family_id in wanted],
        classes,
    )
