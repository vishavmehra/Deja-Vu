"""Real gold test split: next-step accuracy, detection and false alarms. Bench only.

The models are whatever the store holds (trained on simulated sessions unless stated), and
every row says so. Only counts and scores leave this module, never transcript text.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from adapters.llm.base import LLM
from bench import baselines
from bench.baseline_rows import raw_cost_rows
from bench.experiments import (
    _context_tokens,
    make_row,
    move_model,
    paired_difference,
    token_rows,
)
from bench.metrics import EvalTurn, Item, Row, bootstrap, score, upper_bound_95
from bench.tagger_eval import tagger_rows
from core import config
from core._chain import moves_present, top_move
from core.align import align
from core.script_model import Counts, from_rows
from core.taxonomy import FAMILIES
from core.types import Turn, to_dict
from tools import seed_gold

GENUINE_CLASS = "genuine"  # `family.scam_class` of a genuine-contact model, as the checker uses
TRAINED_ON = "train=simulated"


def _shared(store: object, family_ids: Sequence[str], classes: dict) -> Counts:
    edges = [to_dict(e) for f in family_ids for e in store.list_edges(f) if e.shared_count > 0]
    starts = [to_dict(s) for f in family_ids for s in store.list_starts(f)]
    return from_rows(edges, starts, classes)


def _is_negative(record: dict) -> bool:
    return bool(record.get("hard_negative")) or record.get("family") == GENUINE_CLASS


def evaluate_real(
    store: object, tagger: object, *, run_id: str, seed: int,
    gold_dir: str | Path = seed_gold.DEFAULT_DATA, llm: LLM | None = None,
    log: Path | None = None,
) -> list[Row]:  # fmt: skip
    """Tagger metrics, then next-step and detection on the frozen real test split.

    Gold format: one record per conversation {item_id, family, lang, source, turns:
    [{speaker, text, moves}]}. A hard negative (a genuine message) is marked
    `hard_negative: true` or `family: "genuine"`. Only `source: real` records count.
    """
    records = [r for r in seed_gold.load_split("test", gold_dir) if r.get("source") == "real"]
    if not records:
        print("real: n=0, not measured")
        return []
    rows = tagger_rows(records, tagger, run_id, seed)
    rows += evaluate_records(
        records, store, tagger, run_id=run_id, seed=seed, source="real", llm=llm, log=log
    )
    # Section 2.1: all items, and `verbatim` alone where there are any.
    verbatim = [r for r in records if r.get("fidelity") == "verbatim" or _is_negative(r)]
    if any(not _is_negative(r) for r in verbatim) and len(verbatim) < len(records):
        rows += evaluate_records(
            verbatim, store, tagger, run_id=run_id, seed=seed, source="real", llm=llm,
            log=log, prefix="verbatim_only;",
        )  # fmt: skip
    return rows


def evaluate_records(
    records: Sequence[dict], store: object, tagger: object, *, run_id: str, seed: int,
    source: str, llm: LLM | None = None, prefix: str = "", log: Path | None = None,
) -> list[Row]:  # fmt: skip
    """Labelled conversations against the store's model. `source` is that of the records."""
    classes = {f.family_id: f.scam_class for f in store.list_families()}
    scam = sorted(f for f, c in classes.items() if c != GENUINE_CLASS)
    counts = _shared(store, scam, classes)
    genuine = _shared(store, [f for f in classes if classes[f] == GENUINE_CLASS], classes)
    if not counts.edges:
        print(f"{prefix or 'real'}: the store holds no shared script model, not measured")
        return []

    items: list[Item] = []
    fragments: list[tuple[str, bool, list[Turn]]] = []  # (id, is negative, scammer turns)
    for record in records:
        negative = _is_negative(record)
        # A genuine public warning quotes scammers, and the checker sees those words too,
        # so a negative keeps its quoted turns (section 2.3).
        heard = [
            t for t in record["turns"]
            if t.get("speaker") != "target" and (negative or not t.get("quoted"))
        ]  # fmt: skip
        if not heard:
            continue
        tagged = [
            Turn("unknown", t["text"], record.get("lang", ""), probs)
            for t, probs in zip(heard, tagger.tag_many([t["text"] for t in heard]), strict=True)
        ]
        fragments.append((record["item_id"], negative, tagged))  # every family counts
        if not negative and record.get("family") in FAMILIES:
            turns = tuple(
                EvalTurn(t.text, top_move(t), frozenset(gold.get("moves", [])))
                for t, gold in zip(tagged, heard, strict=True)
            )
            items.append(Item(record["item_id"], record["family"], turns))

    label = (run_id, seed, prefix, source)
    rows = _accuracy(store, tagger, counts, items, label, llm, log)
    rows += _lookup_rows(counts, items, label)
    return rows + _detection(counts, genuine, fragments, label)


def _lookup_rows(counts, items, label) -> list[Row]:
    """Sessions scored, and what one of our lookups loads from memory."""
    run_id, seed, prefix, source = label
    base = (run_id, seed, f"{prefix}move_model;{TRAINED_ON}")
    rows = []
    if scored := [i for i in items if sum(bool(t.truth) for t in i.turns) > 1]:
        rows.append(make_row(*base, "sessions", len(scored), len(scored), source=source))
    loaded = [_context_tokens(counts, family) for family in sorted({i.family for i in items})]
    if loaded:
        metric = "context_tokens_per_lookup"
        rows.append(make_row(*base, metric, sum(loaded) / len(loaded), len(loaded), source=source))
        rows += token_rows(*base, metric, loaded, source)
        rows.append(make_row(*base, "model_tokens_per_lookup", 0, len(items), source=source))
    return rows


def _accuracy(store, tagger, counts, items, label, llm, log) -> list[Row]:
    run_id, seed, prefix, source = label
    sessions = [
        s for s in store.list_conversations()
        if s.family_hint and s.source == "simulated" and any(t.moves for t in s.turns)
    ]  # fmt: skip
    predictors = {"move_model": move_model(counts)}
    raw = ours = None
    if sessions:
        predictors["baseline_ngram"] = baselines.bigram(sessions)
        predictors["baseline_pooled"] = baselines.pooled(sessions, tagger.encoder)
        if llm is not None:
            raw = baselines.RawLLM(sessions, tagger.encoder, llm, log)
            predictors["baseline_raw_llm"] = raw.predict
    rows = []
    for name, predict in predictors.items():
        hits = score(items, [predict])
        if name == "baseline_raw_llm" and raw.unusable:
            print(f"{source} {name}: not measured (every call failed)")
            continue
        if name == "move_model":
            ours = hits
        elif ours:
            diff = f"{prefix}move_model-minus-{name};{TRAINED_ON}"
            rows += paired_difference(ours, hits, run_id, seed, diff, source)
        for k, metric in ((0, "next_top1"), (1, "next_top3")):
            if not hits:
                continue
            pairs = [(h[k], h[2]) for h in hits.values()]
            value, low, high = bootstrap(pairs, random.Random(f"{seed}:real:{metric}"))
            n = sum(h[2] for h in hits.values())
            rows.append(make_row(run_id, seed, f"{prefix}{name};{TRAINED_ON}", metric, value, n,
                                 low, high, source=source))  # fmt: skip
    if raw is not None:
        cost = raw_cost_rows(raw, run_id, seed, source)
        rows += [replace(r, condition=f"{prefix}{r.condition};{TRAINED_ON}") for r in cost]
    return rows


def _detection(counts, genuine, fragments, label) -> list[Row]:
    """Match or near-match counts as an alarm (evaluation.md section 6)."""
    run_id, seed, prefix, source = label
    if not genuine.edges:
        print(f"{source} detection: not measured (no genuine-contact model in the store)")
        return []
    flagged: dict[bool, list[int]] = {False: [], True: []}
    for item_id, negative, turns in fragments:
        kept = [replace(t, moves={m: t.moves[m] for m in moves_present(t)}) for t in turns]
        verdict = align(
            kept,
            dict.fromkeys(counts.edges, counts),
            dict.fromkeys(genuine.edges, genuine),
            order_known=True,
            check_id=item_id,
        )
        flagged[negative].append(int(verdict.state != "no_match"))
    rows = []
    condition = f"{prefix}move_model;{TRAINED_ON};gate={config.GATE_NEAR}"
    for negative, metric in ((False, "detection_rate"), (True, "false_alarm_rate")):
        results = flagged[negative]
        if not results:
            print(f"{source} {metric}: n=0, not measured")
            continue
        n = len(results)
        value, low, high = bootstrap([(r, 1) for r in results], random.Random(f"{seed}:{metric}"))
        rows.append(make_row(run_id, seed, condition, metric, value, n, low, high, source=source))
        if negative:
            bound = upper_bound_95(sum(results), n)
            rows.append(make_row(run_id, seed, condition, "false_alarm_upper95", bound, n,
                                 source=source))  # fmt: skip
    return rows
