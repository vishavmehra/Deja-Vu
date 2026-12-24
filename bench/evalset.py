"""Held-out simulated conversations and the move-level truth graph. Bench only.

Script content is never printed or logged. The only thing written is the move graph
(move -> move edges), which carries the tagger's labelling error.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path

from bench.metrics import EvalTurn, Item
from core import config
from core._chain import moves_present, top_move
from core.types import Turn
from sim.scammer import Scammer, Script

# The reply is ignored by an offline scammer (llm=None), which picks a branch from its rng.
_TARGET_REPLY = "Okay."


def tag_turns(texts: Sequence[str], tagger: object) -> list[Turn]:
    return [
        Turn("scammer", text, "", probs)
        for text, probs in zip(texts, tagger.tag_many(list(texts)), strict=True)
    ]


def eval_items(
    scripts: Sequence[Script], families: Sequence[str], per_family: int, seed: int, tagger: object
) -> list[Item]:
    """Offline conversations, identical for every condition with the same seed.

    Same scripts as training, different rng: held-out sessions, not held-out scripts.
    """
    items = []
    for family in families:
        mine = [s for s in scripts if s.family_hint == family]
        for i in range(per_family):
            session_id = f"eval-{family}-{seed}-{i}"
            rng = random.Random(session_id)
            scammer = Scammer(mine[i % len(mine)], None, rng, session_id)
            texts = [scammer.open()]
            while (text := scammer.reply(_TARGET_REPLY)) is not None:
                texts.append(text)
            turns = tuple(
                EvalTurn(t.text, top_move(t), frozenset(moves_present(t)))
                for t in tag_turns(texts, tagger)
            )
            items.append(Item(session_id, family, turns))
    return items


def truth_graph(
    scripts: Sequence[Script], families: Sequence[str], tagger: object, out_dir: Path
) -> set[tuple[str, str, str]]:
    """(family, from_move, to_move) implied by the stage graphs; one file per script."""
    truth: set[tuple[str, str, str]] = set()
    out_dir.mkdir(parents=True, exist_ok=True)
    for script in scripts:
        if script.family_hint not in families:
            continue
        scammer = Scammer(script, None, random.Random(0), "truth")
        labels = {
            stage: sorted(
                {
                    m
                    for probs in tagger.tag_many(list(lines))
                    for m, p in probs.items()
                    if p > config.TAG_MIN
                }
            )
            for stage, lines in scammer.stage_sample_lines().items()
        }
        edges = sorted(
            {
                (a, b)
                for source, target in scammer.true_transitions()
                if target in labels  # the "end" marker has no stage
                for a in labels[source]
                for b in labels[target]
            }
        )
        digest = hashlib.sha256(script.script_id.encode()).hexdigest()[:12]
        (out_dir / f"truth_{digest}.json").write_text(
            json.dumps({"edges": edges}), encoding="utf-8"
        )
        truth |= {(script.family_hint, a, b) for a, b in edges}
    return truth
