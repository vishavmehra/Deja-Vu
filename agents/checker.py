"""Checker: the checking plane (technical-doc 5.4, 5.5 and Appendix B).

No language model is reachable from here (I-1) and every sentence returned comes from
`core.replies` (I-2). The forwarded text is normalised and tagged, then dropped: it is never
stored, searched, logged or traced. Anything that goes wrong ends in the fixed no-match
reply, which still says not to pay.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from adapters.meko.records import EdgeRow, StartRow
from adapters.meko.store import MekoError, Store
from core import config, replies, rules
from core.align import align
from core.lang import detect_lang
from core.script_model import Counts, from_rows
from core.types import SCHEMA_VERSION, Move, Turn, Verdict, to_dict
from tagger import split
from tagger.model import get_tagger
from tagger.normalise import normalise

AGENT_ID = "checker"
GENUINE_CLASS = "genuine"  # `family.scam_class` of a genuine-contact (hard-negative) model
_DEFAULT_LANG = "en"
_STRENGTH = {"no_match": 0, "near_match": 1, "match": 2}

log = logging.getLogger(__name__)


class Tagger(Protocol):
    def tag_many(self, texts: Sequence[str], max_sentences: int = ...) -> list[dict[Move, float]]:
        """One {move: probability} per text."""
        ...


def check(
    text: str,
    lang: str | None,
    store: Store,
    *,
    check_id: str,
    money_moved: bool = False,
    tagger: Tagger | None = None,
    now: str | None = None,
    order_known: bool = True,
) -> tuple[str, str]:
    """Return (fixed reply, check_id) for a forwarded message. Never raises on bad input
    or on a failing tagger or store. `now` (ISO 8601 UTC) is traced as `checked_at`.
    `order_known` False says the lines may not be in the order written.

    `lang` is the person's own choice; None replies in the language of the forward
    (design-doc 19.1 and 21)."""
    if lang is None:
        lang = forward_lang(text)
    elif lang != "hi-Latn" and lang not in replies.REPLIES["reply_no_match"]:
        lang = _DEFAULT_LANG
    try:
        verdict = _verdict(text, lang, store, check_id, money_moved, tagger, now, order_known)
        reply = replies.reply(
            verdict.state, verdict.family_id, verdict.next_moves, lang, money_moved
        )
    except Exception as error:
        # The type only: an exception message can quote the forwarded text.
        log.warning("check %s degraded: %s", check_id, type(error).__name__)
        reply = replies.reply("no_match", None, [], lang, money_moved)
        trace_degraded(store, check_id, type(error).__name__, money_moved, now)
    return reply, check_id


def forward_lang(text: str) -> str:
    """The reply language of a forwarded message, for a caller that builds a fixed reply itself
    (api/ may import only the checker and the store). The text is not stored or logged."""
    return detect_lang(text)


def _verdict(
    text: str,
    lang: str,
    store: Store,
    check_id: str,
    money_moved: bool,
    tagger: Tagger | None,
    now: str | None,
    order_known: bool,
) -> Verdict:
    """Tag, align against shared memory and write the decision trace."""
    stage_ms: dict[str, float] = {}  # per-stage timings, for the trace only
    mark = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal mark
        previous, mark = mark, time.perf_counter()
        stage_ms[stage] = round((mark - previous) * 1000, 1)

    pairs = [(raw, line) for raw in text.splitlines() if (line := normalise(raw))]
    raws = [raw for raw, _ in pairs]  # the rules read the line as written, in step with `lines`
    lines = [line for _, line in pairs]
    line_count = len(lines)
    if line_count > config.CHECK_MAX_LINES:  # bound the tagging work without dropping text
        last = config.CHECK_MAX_LINES - 1
        raws[last:] = [" ".join(raws[last:])]
        lines[last:] = [" ".join(lines[last:])]
    tagged = []
    if lines:
        tagger = tagger or get_tagger()
        tagged = tagger.tag_many(lines, max_sentences=config.CHECK_MAX_SENTENCES)
    scores, unasserted, layer = _rule_layer(raws, tagged, tagger, check_id)
    turns = _turns(scores, lang)
    seen = sorted({m for turn in turns for m in turn.moves})
    lap("tag")

    families = store.list_families()
    classes = {f.family_id: f.scam_class for f in families}
    genuine = sorted(f for f, c in classes.items() if c == GENUINE_CLASS)
    scam = sorted(f for f, c in classes.items() if c != GENUINE_CLASS)
    # balance.md 3: prune by search hits only when there are many families. Otherwise every
    # family is aligned anyway, so no search is made (each one is metered).
    many = len(scam) > config.CANDIDATE_TOP_N
    hits, searched = [], "used"
    if not many:
        searched = "skipped_all_families_aligned"
    elif not seen:
        searched = "skipped_no_moves"
    else:
        try:  # search by move names, not by the person's words
            hits = store.search(" ".join(seen))[: config.CANDIDATE_TOP_N]
        except MekoError as error:
            # Search only prunes: without it every family is scored, so the verdict is not weaker.
            log.warning("check %s searched without pruning: %s", check_id, type(error).__name__)
            searched = "failed_all_families_aligned"
    found = {hit.family_id for hit in hits}
    candidates = ([f for f in scam if f in found] or scam) if many else scam
    lap("candidates")

    edges, starts = store.list_edges(), store.list_starts()  # one read each, all models
    scam_counts = _shared_counts(edges, starts, candidates, classes)
    genuine_counts = _shared_counts(edges, starts, genuine, classes)  # never pruned
    lap("counts")

    # By default the lines of one pasted chat are in the order written; a lone line is unordered.
    def judge(fragment: list[Turn]) -> Verdict:
        return align(
            fragment,
            dict.fromkeys(scam_counts.edges, scam_counts),
            dict.fromkeys(genuine_counts.edges, genuine_counts),
            order_known=order_known,
            check_id=check_id,
        )

    verdict = judge(turns)
    # An assertion never lowers a verdict: the stronger state wins, a tie keeps the asserted one.
    if unasserted is not None and verdict.state != "match":
        other = judge(_turns(unasserted, lang))
        if _STRENGTH[other.state] > _STRENGTH[verdict.state]:
            verdict = other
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

    # balance.md 8, rows 5 and 6. Trace data only: neither changes the reply.
    ranked = sorted(verdict.scam_scores, key=verdict.scam_scores.__getitem__, reverse=True)
    top = [verdict.scam_scores[family] for family in ranked[:2]]
    # Every session with a move adds one start count, so their sum is the session count.
    sessions = sum(s.count for s in starts if s.family_id == ranked[0]) if ranked else None

    store.write_trace(
        check_id,
        AGENT_ID,
        {
            "schema_version": SCHEMA_VERSION,
            "verdict": to_dict(verdict),
            "top_tie": len(top) == 2 and math.isclose(*top, rel_tol=0.0, abs_tol=1e-9),
            "evidence_sessions": sessions,  # behind the best-scoring scam family
            "moves": [turn.moves for turn in turns],
            **layer,
            "lines": line_count,  # over CHECK_MAX_LINES the tail was tagged as one line
            "stage_ms": stage_ms,
            "candidates": sorted(scam_counts.edges),
            "search": searched,
            "genuine_models": sorted(genuine_counts.edges),
            "gate_match": config.GATE_MATCH,
            "gate_near": config.GATE_NEAR,
            "lang": lang,
            "money_moved": money_moved,
            "checked_at": now,
        },
    )
    return verdict


def _turns(scores: list[dict[Move, float]], lang: str) -> list[Turn]:
    # `text` stays empty: alignment does not need it, so it goes no further than the tagger.
    return [
        Turn("unknown", "", lang, {m: p for m, p in probs.items() if p > config.TAG_MIN})
        for probs in scores
    ]


def _rule_layer(
    raws: list[str], tagged: list[dict[Move, float]], tagger: Tagger | None, check_id: str
) -> tuple[list[dict[Move, float]], list[dict[Move, float]] | None, dict]:
    """The text rules of `core.rules`, between tagging and alignment.

    Returns the scores after the rules, the same without the assertions (None when no rule
    asserted) and the trace fields, which hold no forwarded text."""
    trace: dict = {}
    try:
        found = [rules.apply(split.sentences(raw)) for raw in raws]
    except Exception as error:  # a broken rule must not turn the check into a degraded one
        name = type(error).__name__
        log.warning("%s:%s:%s", check_id, "rules_error", name)
        found, trace["rules_error"] = [], name
    scores = [dict(probs) for probs in tagged]
    hits = [
        (i, move, rule_id, rest)
        for i, line in enumerate(found)
        for move, (rule_id, rest) in line.suppressed.items()
    ]
    # Suppression: one move on one line, rescored on the line without the rule's sentences.
    todo = [
        (i, move, normalise(rest))
        for i, move, _, rest in hits
        if scores[i].get(move, 0.0) > config.TAG_MIN
    ]
    remainders = [rest for *_, rest in todo if rest]
    rescored = iter(
        tagger.tag_many(remainders, max_sentences=config.CHECK_MAX_SENTENCES) if remainders else []
    )
    for i, move, rest in todo:
        new = next(rescored).get(move, 0.0) if rest else 0.0
        scores[i][move] = min(scores[i][move], new)
    asserted = [
        (i, move, rule_id)
        for i, line in enumerate(found)
        for move, rule_id in line.asserted.items()
    ]
    for i, move, _ in asserted:
        scores[i][move] = max(scores[i].get(move, 0.0), config.RULE_ASSERTED_P)
    # Guard (all lines): a forward that still asks for money or threatens keeps every score.
    lowered = any(scores[i][move] <= config.TAG_MIN for i, move, _ in todo)
    present = {m for probs in scores for m, p in probs.items() if p > config.TAG_MIN}
    guard = lowered and not rules.suppression_stands(present)
    if guard:
        for i, move, _ in todo:
            scores[i][move] = tagged[i][move]
    unasserted = None
    if asserted:
        unasserted = [dict(probs) for probs in scores]
        for i, move, _ in asserted:
            unasserted[i][move] = tagged[i].get(move, 0.0)
    fired = [
        {
            "line": i,
            "rule": rule_id,
            "move": move,
            "changed": tagged[i].get(move, 0.0) > config.TAG_MIN >= scores[i].get(move, 0.0),
        }
        for i, move, rule_id, _ in hits
    ] + [
        {
            "line": i,
            "rule": rule_id,
            "move": move,
            "changed": tagged[i].get(move, 0.0) <= config.TAG_MIN,
        }
        for i, move, rule_id in asserted
    ]
    trace["rules"] = {"version": rules.RULES_VERSION, "guard": guard, "fired": fired}
    return scores, unasserted, trace


def trace_degraded(
    store: Store, check_id: str, reason: str, money_moved: bool, now: str | None
) -> None:
    """Record that a check was degraded (flow.md 12.1), so its id can still be looked up.

    For `check` and for a caller that fails before reaching it. Writes trace `check_id` as
    `checker`: a `no_match` verdict with no evidence, the reply key, `degraded`, `reason`
    and `checked_at`. No forwarded text (D-22): `reason` must be an exception type name,
    never a message, which can quote the forward. Best effort: never raises on a failing store.
    """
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


_trace_degraded = trace_degraded  # old name, until api/ switches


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
