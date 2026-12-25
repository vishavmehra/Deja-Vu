"""Rebuild every reported row from saved material: no language model, encoder or store.

Scores are computed again from saved conversations, answers and labels. Measurements (times,
Meko calls, live token counts, the test-run count) cannot be remade, so they are copied
from the saved rows. Real gold text is read from its own files, never copied here.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from adapters.meko.records import EdgeRow, Family, StartRow
from bench import seeds, transcripts
from bench.answers import Answers, SavedTagger
from bench.baseline_rows import baseline_rows
from bench.compare import coverage_groups
from bench.experiments import CONDITIONS
from bench.goldcheck import gold_rows
from bench.manifest import log_test_run
from bench.metrics import Row
from bench.outsider import evaluate_outsider
from bench.realeval import evaluate_calib, evaluate_real
from core.types import SCHEMA_VERSION, Observation, Session, from_dict, to_dict
from tools import seed_gold

# Row metrics that only the run itself could measure.
_MEASURED = (
    "meko_calls",
    "llm_tokens",
    "meko_token",
    "search_tokens_per_lookup",
    "searches_without_token_savings",
)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, **data}), encoding="utf-8")


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path.name}: unknown schema_version")
    return data


def save_answers(out_dir: Path, condition: str, seed: int, answers: Answers) -> None:
    """The baselines' answers on the simulated evaluation items."""
    _write(out_dir / f"answers_{condition}_s{seed}.json", {"answers": answers.dump()})


def snapshot(
    out_dir: Path, name: str, seed: int, store: object, tagger: SavedTagger,
    answers: Answers, rows: Sequence[Row],
) -> None:  # fmt: skip
    """What `real`, `calib`, `outsider` or `latency` needs to be rebuilt."""
    data: dict = {"rows": [asdict(r) for r in rows]}
    if name != "latency":
        families = store.list_families()
        data |= {
            "families": [to_dict(f) for f in families],
            "edges": [to_dict(e) for f in families for e in store.list_edges(f.family_id)],
            "starts": [to_dict(s) for f in families for s in store.list_starts(f.family_id)],
            "shared": [
                to_dict(o) for o in store.list_observations(status="shared", kind="transition")
            ],
            "sessions": [to_dict(s) for s in store.list_conversations() if s.source == "simulated"],
            "tags": tagger.tags,
            "meta": tagger.meta,
            "answers": answers.dump(),
        }
    _write(out_dir / f"snapshot_{name}_s{seed}.json", data)


class _Saved:
    """The reads `evaluate_records` makes, answered from a snapshot."""

    def __init__(self, data: dict) -> None:
        self.families = [from_dict(Family, x) for x in data["families"]]
        self.edges = [from_dict(EdgeRow, x) for x in data["edges"]]
        self.starts = [from_dict(StartRow, x) for x in data["starts"]]
        self.shared = [from_dict(Observation, x) for x in data["shared"]]
        self.sessions = [from_dict(Session, x) for x in data["sessions"]]

    def list_families(self) -> list:
        return self.families

    def list_edges(self, family: str) -> list:
        return [e for e in self.edges if e.family_id == family]

    def list_starts(self, family: str) -> list:
        return [s for s in self.starts if s.family_id == family]

    def list_observations(self, status: str, kind: str) -> list:
        return self.shared

    def list_conversations(self) -> list:
        return self.sessions

    def list_assignments(self) -> list:
        return []


def _condition(
    out_dir: Path, work: Path, condition: str, seed: int, run_id: str, size: int
) -> list[Row]:
    found = transcripts.stored(out_dir, [condition], [seed], size)
    if not found:
        print(f"{condition} seed {seed}: no saved transcripts, not recomputed")
        return []
    print(f"replaying stored sessions from {found[0].name} (no new conversations)")
    rows, by_round, replayed, items = transcripts.evaluate(found[0], run_id)
    count = len(replayed.sessions)
    answers = out_dir / f"answers_{condition}_s{seed}.json"
    if answers.is_file():
        rows += baseline_rows(
            replayed, SavedTagger(), None, items, run_id, seed,
            by_round.get(max(by_round, default=""), {}),
            answers=Answers(_read(answers)["answers"]),
        )  # fmt: skip
    original = seeds._load(out_dir, condition, seed, count) or {}
    rows += [
        replace(Row(**r), run_id=run_id)
        for r in original.get("rows", [])
        if r["metric"].startswith(_MEASURED)
    ]
    seeds.save(
        work, condition, seed, count, rows, by_round, [s.session_id for s in replayed.sessions],
        coverage_groups(replayed.sessions, CONDITIONS[condition][0]), original.get("prompts", []),
    )  # fmt: skip
    return rows


def _extra(
    out_dir: Path, name: str, seed: int, run_id: str, gold_dir: str | Path,
    outsider_root: str | Path | None,
) -> list[Row]:  # fmt: skip
    path = out_dir / f"snapshot_{name}_s{seed}.json"
    if not path.is_file():
        print(f"{name} seed {seed}: nothing saved, not recomputed")
        return []
    data = _read(path)
    saved = [replace(Row(**r), run_id=run_id) for r in data["rows"]]
    if name == "latency":
        return saved
    store = _Saved(data)
    tagger = SavedTagger(tags=data["tags"], meta=data["meta"])
    options = {"run_id": run_id, "seed": seed, "answers": Answers(data["answers"])}
    if name == "outsider":
        return evaluate_outsider(store, tagger, root=outsider_root, **options)
    if name == "calib":
        return evaluate_calib(store, tagger, gold_dir=gold_dir, **options)
    rows = evaluate_real(store, tagger, gold_dir=gold_dir, **options)
    rows += gold_rows(run_id, seed, gold_dir)
    if rows:  # this reads the test split too, so it is logged like any other run
        log_test_run(out_dir, run_id, gold_dir, "recompute from saved material",
                     tagger_meta=data["meta"])  # fmt: skip
    return rows + [r for r in saved if r.metric == "test_split_runs"]


def rebuild(
    out_dir: Path, names: Sequence[str], seed_list: Sequence[int], run_id: str, *, size: int,
    gold_dir: str | Path = seed_gold.DEFAULT_DATA, outsider_root: str | Path | None = None,
) -> list[Row]:  # fmt: skip
    """Per-seed rows, the differences and, for several seeds, the means."""
    simulated = [n for n in names if n in CONDITIONS]
    rows: list[Row] = []
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        for seed in seed_list:
            for condition in simulated:
                rows += _condition(out_dir, work, condition, seed, run_id, size)
            if simulated:
                rows += seeds.differences(work, seed, run_id)
            for name in names:
                if name not in CONDITIONS:
                    rows += _extra(out_dir, name, seed, run_id, gold_dir, outsider_root)
        if len(seed_list) > 1 and simulated:
            rows += seeds.aggregate(work, simulated, seed_list, run_id)
    return rows
