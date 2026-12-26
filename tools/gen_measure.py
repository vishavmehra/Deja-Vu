"""Counts over one synthetic set folder (v1 and v2 layouts are the same). No model calls."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from pathlib import Path

from core.taxonomy import MOVES
from tools.gen_support import HELDOUT, LANGUAGES, NEGATIVES, TRAIN, _read_jsonl, words

_TIME = {
    "today", "tonight", "now", "immediately", "urgent", "quickly", "hurry", "abhi", "aaj",
    "turant", "jaldi", "आज", "अभी", "तुरंत", "तुरन्त", "जल्दी",
}  # fmt: skip
_SELF = {"i", "main", "mai", "maine", "mein", "मैं", "मैंने"}
_ORGS = re.compile(
    r"\b(?:cbi|trai|rbi|sebi|fedex|skype|anydesk|whatsapp|telegram|paytm|phonepe|google pay|gpay"
    r"|sbi|hdfc|icici|axis|kotak|zerodha|groww|quicksupport|teamviewer|zoom|blue dart|amazon)\b"
    r"|सीबीआई|ट्राई|आरबीआई|फेडएक्स|स्काइप|एनीडेस्क|व्हाट्सऐप|व्हाट्सएप|टेलीग्राम|पेटीएम",
    re.IGNORECASE,
)


def median(values: list[int]) -> float:
    return statistics.median(values) if values else 0


def _share(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0.0


def _near(rows: list[dict], limit: float) -> float:
    """Share of lines with an earlier line of the same language at or above `limit` Jaccard."""
    hits = 0
    for language in LANGUAGES:
        seen: list[set[str]] = []
        for row in (r for r in rows if r["language"] == language):
            new = set(words(row["text"]))
            hits += any(len(new & old) >= limit * len(new | old) for old in seen)
            seen.append(new)
    return _share(hits, len(rows))


def measure(folder: Path) -> dict:
    """Main set = train + genuine; the held-out writer is counted separately."""
    rows = _read_jsonl(folder / TRAIN) + _read_jsonl(folder / NEGATIVES)
    held = _read_jsonl(folder / HELDOUT)
    lengths = {
        language: {
            name: median([len(r["text"]) for r in rows if r["language"] == language and test(r)])
            for name, test in (("move", lambda r: r["moves"]), ("none", lambda r: not r["moves"]))
        }
        for language in LANGUAGES
    }
    timed = [bool(_TIME & set(words(r["text"]))) for r in rows]
    urgent = ["mv_urgency" in r["moves"] for r in rows]
    scam = [r for r in rows if r["kind"] == "move"]
    first: dict[str, dict] = {}
    for writer, language in sorted({(r["writer"], r["language"]) for r in rows}):
        starts = [
            (words(r["text"]) or [""])[0]
            for r in rows
            if r["writer"] == writer and r["language"] == language
        ]
        token, count = Counter(starts).most_common(1)[0]
        first[f"{writer}|{language}"] = {
            "lines": len(starts),
            "self_word": _share(sum(s in _SELF for s in starts), len(starts)),
            "top": token,
            "top_share": _share(count, len(starts)),
        }
    moves = Counter(min(len(r["moves"]), 3) for r in rows)
    genuine = [r for r in rows if r["kind"] == "genuine"]
    cells = Counter(f"{m}|{r['language']}" for r in rows for m in (r["moves"] or [r["kind"]]))
    return {
        "lines": len(rows),
        "moves_per_line": {str(n): _share(moves[n], len(rows)) for n in range(4)},
        "median_length": lengths,
        "time_word_share": {
            "urgency": _share(
                sum(t and u for t, u in zip(timed, urgent, strict=True)), sum(urgent)
            ),
            "other": _share(
                sum(t and not u for t, u in zip(timed, urgent, strict=True)),
                len(rows) - sum(urgent),
            ),
        },
        "first_token": first,
        "near_duplicate_0.8": _near(rows, 0.8),
        "near_duplicate_0.6": _near(rows, 0.6),
        "real_name_share_scam": _share(sum(bool(_ORGS.search(r["text"])) for r in scam), len(scam)),
        "briefs_per_move": {
            m: len({r["brief_id"] for r in rows if m in r["moves"]}) for m in MOVES
        },
        "cells": dict(sorted(cells.items())),
        "genuine_topics": dict(Counter(r.get("topic") or "other" for r in genuine)),
        "genuine_moves": dict(Counter("+".join(r["moves"]) or "none" for r in genuine)),
        "heldout_cells": {
            f"{m}|{language}": {
                "lines": sum(m in r["moves"] and r["language"] == language for r in held),
                "briefs": len(
                    {r["brief_id"] for r in held if m in r["moves"] and r["language"] == language}
                ),
            }
            for m in MOVES
            for language in LANGUAGES
        },
    }
