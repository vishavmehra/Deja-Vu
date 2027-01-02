"""Benchmark entry point: `python -m bench.run [--quick] --seed N | --seeds 7 8 9`.

`--aggregate` averages the rows saved by earlier single-seed runs and stores the means.
`--recompute` rebuilds every row from saved material, with no model, and stores nothing.
`--resume` continues a cell that stopped midway, from its progress file (bench/resume.py).
Each condition and seed needs its own empty store (docs/evaluation.md section 9). On live Meko that
means one simulated condition per invocation, each under its own run namespace (DV_RUN_NS).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from adapters.llm.base import LLM, get_llm
from adapters.meko.store import LiveStore, Store, get_store
from bench import evalset, replay, seeds, transcripts
from bench.answers import Answers, SavedTagger
from bench.baseline_rows import baseline_rows
from bench.compare import coverage_groups
from bench.counting import CountingStore
from bench.dryrun import (
    LABEL,
    is_dry_run,
    refusal,
    refuse_sample_scripts,
    refuse_sample_sessions,
    require_test_store,
)
from bench.experiments import CONDITIONS, evaluate_condition
from bench.goldcheck import gold_rows
from bench.latency import latency_rows
from bench.manifest import log_test_run, prompt_versions, write_manifest
from bench.metrics import Row, make_row
from bench.outsider import evaluate_outsider
from bench.realeval import evaluate_calib, evaluate_real
from bench.resume import LEARNING_REPORT, Cell, namespace
from bench.steps import (
    budget,
    emit,
    ensure_genuine_model,
    labelled,
    record,
    stop_if_partial,
    tables_filled,
)
from core import config
from core.taxonomy import FAM_DIGITAL_ARREST, FAMILIES
from orchestrate.runner import run_rounds
from sim.scammer import DEFAULT_SCRIPTS_DIR, load_scripts
from tagger.model import get_tagger
from tools import seed_gold, seed_negatives

OUT_DIR = Path(__file__).resolve().parents[1] / "scratch" / "bench_out"
EXTRA = ("real", "calib", "outsider", "latency")
ALL = (*CONDITIONS, *EXTRA)


def run_benchmark(
    store_factory: Callable[[str], Store], *, seed: int, quick: bool = False,
    conditions: Sequence[str] | None = None, max_sessions: int | None = None,
    llm: LLM | None = None, tagger: Any = None, scripts_dir: str | Path = DEFAULT_SCRIPTS_DIR,
    gold_dir: str | Path = seed_gold.DEFAULT_DATA, out_dir: Path = OUT_DIR,
    run_id: str | None = None, n_seeds: int = 1,
    negatives_path: str | Path = seed_negatives._DEFAULT_PATH,
    outsider_root: str | Path | None = None, why: str = "benchmark run",
    resume: bool = False, progress_dir: Path | None = None, **runner_options: Any,
) -> list[Row]:  # fmt: skip
    """Run the conditions, write rows to each condition's store, and return them.

    Offline or with the fake model this is a dry run: no benchmark rows and no files are kept.
    """
    dry = is_dry_run(llm)
    if dry:
        store_factory = _test_stores_only(store_factory, llm)
    store_factory = _namespaced(store_factory)
    with labelled(dry), tempfile.TemporaryDirectory() as scratch:
        return _run(
            store_factory, seed=seed, quick=quick, conditions=conditions,
            max_sessions=max_sessions, llm=llm, tagger=tagger, scripts_dir=scripts_dir,
            gold_dir=gold_dir, out_dir=Path(scratch) if dry else out_dir, run_id=run_id,
            n_seeds=n_seeds, negatives_path=negatives_path, outsider_root=outsider_root,
            dry=dry, why=why, resume=resume, progress_dir=progress_dir, **runner_options,
        )  # fmt: skip


def _test_stores_only(factory: Callable[..., Store], llm: LLM | None) -> Callable[..., Store]:
    def make(*key: Any) -> Store:
        store = factory(*key)
        require_test_store(store, llm)
        return store

    return make


def _namespaced(factory: Callable[..., Store]) -> Callable[..., Store]:
    def make(*key: Any) -> Store:
        store = factory(*key)
        namespace(store)  # refuses a live store without one, before its first call
        return store

    return make


def _run(
    store_factory: Callable[[str], Store], *, seed: int, quick: bool,
    conditions: Sequence[str] | None, max_sessions: int | None, llm: LLM | None, tagger: Any,
    scripts_dir: str | Path, gold_dir: str | Path, out_dir: Path, run_id: str | None,
    n_seeds: int, negatives_path: str | Path, outsider_root: str | Path | None, dry: bool,
    why: str, resume: bool, progress_dir: Path | None, **runner_options: Any,
) -> list[Row]:  # fmt: skip
    conditions = list(conditions or (("shared_on",) if quick else ALL))
    simulated = [c for c in conditions if c in CONDITIONS]
    mode = f"{'quick' if quick else 'full'}-{'offline' if llm is None else llm.provider}"
    run_id = run_id or f"bench-s{seed}-{mode}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    decoys, rounds = budget(quick, max_sessions, n_seeds)
    start = time.perf_counter()
    tagger = tagger or get_tagger()
    tagger.tag_many(["warm-up"])
    load_ms = (time.perf_counter() - start) * 1000
    model = None if llm is None else f"{llm.provider}:{getattr(llm, 'model', '')}"
    write_manifest(
        out_dir, run_id, gold_dir, seed=seed, conditions=conditions, decoys=decoys, rounds=rounds,
        quick=quick, model=model, learning_report=LEARNING_REPORT,
        dry_run=dry, tagger_meta=getattr(tagger, "meta", None),
    )  # fmt: skip
    meter = None if llm is None else lambda: llm.input_tokens + llm.output_tokens

    needs_items = bool(simulated) or "latency" in conditions
    scripts = load_scripts(scripts_dir) if needs_items else []
    refuse_sample_scripts(scripts)
    wanted = (FAM_DIGITAL_ARREST,) if quick else FAMILIES
    families = [f for f in wanted if any(s.family_hint == f for s in scripts)]
    items, truth = [], set()
    if needs_items:
        if not families:
            raise ValueError(f"no scripts for {', '.join(wanted)} in {scripts_dir}")
        per_family = config.BENCH_QUICK_EVAL_PER_FAMILY if quick else config.BENCH_EVAL_PER_FAMILY
        items = evalset.eval_items(scripts, families, per_family, seed, tagger)
        truth = evalset.truth_graph(scripts, families, tagger, out_dir)

    rows: list[Row] = []
    hits: dict[str, dict] = {}
    on_store: CountingStore | None = None
    for condition in simulated:
        store = CountingStore(store_factory(condition), meter)
        filled = bool(store.list_conversations() or store.list_assignments())
        if filled and not resume:
            raise RuntimeError(
                f"{condition}: the store is not empty; give each condition and seed its own "
                "empty datapack (docs/evaluation.md section 9)"
            )
        cell = Cell(
            store, progress_dir or out_dir, condition, seed, resume=resume, filled=filled,
            rounds=rounds, decoys=decoys, quick=quick, model=model,
        )  # fmt: skip
        ensure_genuine_model(store, tagger, negatives_path)
        sharing, strategy = CONDITIONS[condition]
        print(f"condition={condition} rounds={rounds} decoys={decoys} llm={mode}", flush=True)
        with store.purpose("learn"), cell.rounds():
            summaries = run_rounds(
                store, rounds=rounds, seed=seed, decoys=decoys, families=families,
                sharing_enabled=sharing, strategy=strategy, llm=llm, scripts_dir=scripts_dir,
                tagger=tagger, run_tag=condition, use_learning_report=LEARNING_REPORT,
                **runner_options,
            )  # fmt: skip
        stop_if_partial(condition, summaries)
        store.close_round()
        ids = {s.session_id for s in store.list_conversations()}
        seeds.check_isolation(out_dir, condition, seed, ids)
        transcripts.save(out_dir, condition, seed, rounds, store, items, truth)
        with store.purpose("test"):  # measuring, not a person's check
            mine, by_round = evaluate_condition(
                store, condition, run_id=run_id, seed=seed, rounds=rounds, items=items,
                truth=truth,
            )  # fmt: skip
        hits[condition] = by_round.get(f"r{rounds:02d}", {})
        if condition == "shared_on":
            on_store = store
            answers = Answers()
            mine += baseline_rows(store, tagger, llm, items, run_id, seed, hits[condition],
                                  out_dir / "model_calls_simulated.jsonl", answers)  # fmt: skip
            replay.save_answers(out_dir, condition, seed, answers)
        if resume:  # a smaller run of this cell (a pilot) is replaced, not kept beside it
            for old in out_dir.glob(f"seed_{condition}_s{seed}_n*.json"):
                old.unlink()
        groups = coverage_groups(store.list_conversations(), CONDITIONS[condition][0])
        seeds.save(out_dir, condition, seed, rounds * decoys, mine, by_round, sorted(ids),
                   groups, prompt_versions())  # fmt: skip
        record(store, mine, dry)
        store.flush()  # the rows' memory adds belong to this cell in the ledger
        rows += mine
        cell.save(complete=True)
        print(f"{condition}: {store.summary()}")

    # The other side of a comparison may come from an earlier invocation on another datapack.
    if simulated:
        diff = seeds.differences(out_dir, seed, run_id, rounds * decoys)
        record(store, diff, dry)
        store.flush()
        rows += diff

    other: CountingStore | None = on_store
    for name in EXTRA:
        if name not in conditions:
            continue
        other = other or CountingStore(store_factory(name))
        refuse_sample_sessions(other.list_conversations(), other.list_assignments())
        heard, answers = SavedTagger(tagger), Answers()  # noted, so the rows recompute
        if name == "real":
            extra = evaluate_real(
                other,
                heard,
                run_id=run_id,
                seed=seed,
                gold_dir=gold_dir,
                llm=llm,
                log=out_dir / "model_calls_real.jsonl",
                answers=answers,
            )
            extra += gold_rows(run_id, seed, gold_dir)
            if extra:
                runs = log_test_run(
                    out_dir, run_id, gold_dir, why, tables=tables_filled(extra),
                    tagger_meta=getattr(tagger, "meta", None), model=model,
                )  # fmt: skip
                extra.append(make_row(run_id, seed, "gold;test split", "test_split_runs", runs,
                                      runs, source="real"))  # fmt: skip
        elif name == "calib":
            extra = evaluate_calib(
                other, heard, run_id=run_id, seed=seed, gold_dir=gold_dir, answers=answers
            )
        elif name == "outsider":
            extra = evaluate_outsider(
                other, heard, run_id=run_id, seed=seed, root=outsider_root, answers=answers
            )
        else:
            extra = latency_rows(other, tagger, items, run_id=run_id, seed=seed, load_ms=load_ms)
        record(other, extra, dry)
        if extra:
            replay.snapshot(out_dir, name, seed, other, heard, answers, extra)
        rows += extra
        print(f"{name}: {other.summary()}")

    emit(rows, out_dir, dry)
    return rows


def run_seeds(
    store_factory: Callable[[str, int], Store], *, seed_list: Sequence[int],
    out_dir: Path = OUT_DIR, run_id: str | None = None, **options: Any,
) -> list[Row]:  # fmt: skip
    """One run per seed (per-seed rows kept), then the mean over seeds with its band."""
    dry = is_dry_run(options.get("llm"))
    if dry:
        store_factory = _test_stores_only(store_factory, options.get("llm"))
    rows: list[Row] = []
    stores: list[Store] = []

    def factory_for(seed: int) -> Callable[[str], Store]:
        def make(condition: str) -> Store:
            stores.append(store_factory(condition, seed))
            return stores[-1]

        return make

    for seed in seed_list:
        rows += run_benchmark(
            factory_for(seed), seed=seed, out_dir=out_dir, n_seeds=len(seed_list),
            run_id=None if run_id is None else f"{run_id}-s{seed}", **options,
        )  # fmt: skip
    simulated = [c for c in CONDITIONS if any(r.condition == c for r in rows)]
    if dry:
        print(f"[{LABEL}] no mean over seeds: nothing was saved")
    elif len(seed_list) > 1 and simulated:
        mean = seeds.aggregate(out_dir, simulated, seed_list, run_id or "bench-mean")
        record(CountingStore(stores[-1]), mean, dry)
        emit([*rows, *mean], out_dir)
        rows += mean
    return rows


def _replay(names: Sequence[str], seed_list: Sequence[int], size: int) -> None:
    """Recompute from saved material: no model, no store, nothing recorded again."""
    run_id = f"replay-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    emit(replay.rebuild(OUT_DIR, names, seed_list, run_id, size=size), OUT_DIR / "replay")


def _aggregate(conditions: Sequence[str], seed_list: Sequence[int]) -> None:
    """Report the saved per-seed rows, and store the means and differences (G-12)."""
    run_id = f"bench-mean-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    computed: list[Row] = []
    for seed in seed_list:
        # the store keys a row without its seed, so each seed needs its own run id
        computed += seeds.differences(OUT_DIR, seed, f"{run_id}-s{seed}")
    computed += seeds.aggregate(OUT_DIR, conditions, seed_list, run_id)
    if computed:  # the per-seed rows were stored by their own runs
        store = get_store()
        namespace(store)
        record(CountingStore(store), computed, dry=False)
        store.flush()
    emit([*seeds.saved_rows(OUT_DIR, conditions, seed_list), *computed], OUT_DIR)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bench.run")
    parser.add_argument(
        "--quick", action="store_true", help="replay stored sessions; with --llm, make 20 new"
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--seed", type=int)
    which.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--aggregate", action="store_true", help="only average saved runs, and store the means"
    )
    parser.add_argument(
        "--recompute", action="store_true", help="rebuild every row from saved material"
    )
    parser.add_argument("--resume", action="store_true", help="continue a cell that stopped midway")
    parser.add_argument("--conditions", nargs="+", choices=ALL)
    parser.add_argument("--max-sessions", type=int, help="cap on the total session budget")
    parser.add_argument("--why", default="benchmark run", help="noted in the test-run log")
    language = parser.add_mutually_exclusive_group()
    language.add_argument(
        "--offline", action="store_true", help="no language model: dry run, test fake store only"
    )
    language.add_argument(
        "--llm", action="store_true", help="use a real model with --quick (live store: required)"
    )
    args = parser.parse_args(argv)

    seed_list = args.seeds or [args.seed]
    quick_default = ["shared_on"]
    conditions = args.conditions or (quick_default if args.quick else list(ALL))
    simulated = [c for c in conditions if c in CONDITIONS]
    if args.aggregate:
        _aggregate(simulated, seed_list)
        return
    if args.recompute:
        _replay(conditions, seed_list, config.SESSIONS_TARGET)
        return
    live = os.environ.get("DV_ENV") != "test"
    # The quick benchmark replays stored sessions (performance.md 2.2); --llm makes new ones.
    if args.quick and not (args.llm or args.offline) and set(conditions) <= set(CONDITIONS):
        if transcripts.stored(OUT_DIR, conditions, seed_list, config.BENCH_QUICK_SESSIONS):
            _replay(conditions, seed_list, config.BENCH_QUICK_SESSIONS)
            return
        if live:
            sys.exit(
                "refused: no stored sessions to replay, and offline mode may not generate "
                "them on the live store; run once with --quick --llm"
            )
    if live and len(simulated) * len(seed_list) > 1:
        parser.error(
            "live Meko: run one simulated condition and seed per invocation, each on an empty "
            "datapack, then average with --aggregate --seeds ... --conditions ..."
        )
    use_llm = args.llm or not (args.quick or args.offline)
    llm = get_llm() if use_llm else None
    if live and is_dry_run(llm):
        sys.exit(refusal(llm))  # one line, exit code 1, before the store is touched
    store = get_store()  # the fake refuses to exist outside pytest (I-14)
    if isinstance(store, LiveStore):
        print("store: live Meko")
    run_seeds(
        lambda condition, seed: store if live else get_store(),
        seed_list=seed_list,
        quick=args.quick,
        conditions=conditions,
        max_sessions=args.max_sessions,
        llm=llm,
        why=args.why,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
