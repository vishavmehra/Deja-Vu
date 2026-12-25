"""Benchmark entry point: `python -m bench.run [--quick] --seed N | --seeds 7 8 9`.

`--aggregate` only reports and averages the rows saved by earlier single-seed runs.
Each condition and seed needs its own empty store (docs/evaluation.md section 9). On live Meko that
means one simulated condition per invocation, with the datapack changed between them.
"""

from __future__ import annotations

import argparse
import inspect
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
from agents.checker import GENUINE_CLASS
from bench import evalset, report, seeds, transcripts
from bench.baseline_rows import baseline_rows
from bench.counting import CountingStore
from bench.dryrun import (
    LABEL,
    is_dry_run,
    refusal,
    refuse_sample_scripts,
    require_test_store,
)
from bench.experiments import CONDITIONS, coverage_groups, evaluate_condition, make_row
from bench.goldcheck import gold_rows
from bench.latency import latency_rows
from bench.manifest import log_test_run, prompt_versions, write_manifest
from bench.metrics import Row
from bench.outsider import evaluate_outsider
from bench.realeval import evaluate_real
from core import config
from core.taxonomy import FAM_DIGITAL_ARREST, FAMILIES
from orchestrate.runner import run_rounds
from sim.scammer import load_scripts
from tagger.model import get_tagger
from tools import seed_gold, seed_negatives

OUT_DIR = Path(__file__).resolve().parents[1] / "scratch" / "bench_out"
AGENT_ID = "bench"
# The runner's own default, so that bench/ never names the hidden folder (checklist D-13).
SCRIPTS_DEFAULT = inspect.signature(run_rounds).parameters["scripts_dir"].default
QUICK_SESSIONS, QUICK_DECOYS = 20, 5
EVAL_PER_FAMILY, QUICK_EVAL_PER_FAMILY = 40, 10
EXTRA = ("real", "outsider", "latency")
ALL = (*CONDITIONS, *EXTRA)


def _budget(quick: bool, max_sessions: int | None, n_seeds: int = 1) -> tuple[int, int]:
    """(decoys, rounds) per condition and seed. The budget is a TOTAL over both."""
    total = QUICK_SESSIONS if quick else config.SESSIONS_TARGET
    total = total if max_sessions is None else min(total, max_sessions)
    total //= n_seeds
    per_condition = total if quick else total // len(CONDITIONS)
    decoys = min(QUICK_DECOYS if quick else config.DECOYS_PER_ROUND, per_condition)
    if decoys < 1:
        raise ValueError("session budget too small: no condition would get a session")
    return decoys, per_condition // decoys


def run_benchmark(
    store_factory: Callable[[str], Store], *, seed: int, quick: bool = False,
    conditions: Sequence[str] | None = None, max_sessions: int | None = None,
    llm: LLM | None = None, tagger: Any = None, scripts_dir: str | Path = SCRIPTS_DEFAULT,
    gold_dir: str | Path = seed_gold.DEFAULT_DATA, out_dir: Path = OUT_DIR,
    run_id: str | None = None, n_seeds: int = 1,
    negatives_path: str | Path = seed_negatives._DEFAULT_PATH,
    outsider_root: str | Path | None = None, why: str = "benchmark run",
    **runner_options: Any,
) -> list[Row]:  # fmt: skip
    """Run the conditions, write rows to each condition's store, and return them.

    Offline or with the fake model this is a dry run: no benchmark rows and no files are kept.
    """
    dry = is_dry_run(llm)
    if dry:
        store_factory = _test_stores_only(store_factory, llm)
    with tempfile.TemporaryDirectory() as scratch:
        return _run(
            store_factory, seed=seed, quick=quick, conditions=conditions,
            max_sessions=max_sessions, llm=llm, tagger=tagger, scripts_dir=scripts_dir,
            gold_dir=gold_dir, out_dir=Path(scratch) if dry else out_dir, run_id=run_id,
            n_seeds=n_seeds, negatives_path=negatives_path, outsider_root=outsider_root,
            dry=dry, why=why, **runner_options,
        )  # fmt: skip


def _test_stores_only(factory: Callable[..., Store], llm: LLM | None) -> Callable[..., Store]:
    def make(*key: Any) -> Store:
        store = factory(*key)
        require_test_store(store, llm)
        return store

    return make


def _run(
    store_factory: Callable[[str], Store], *, seed: int, quick: bool,
    conditions: Sequence[str] | None, max_sessions: int | None, llm: LLM | None, tagger: Any,
    scripts_dir: str | Path, gold_dir: str | Path, out_dir: Path, run_id: str | None,
    n_seeds: int, negatives_path: str | Path, outsider_root: str | Path | None, dry: bool,
    why: str, **runner_options: Any,
) -> list[Row]:  # fmt: skip
    conditions = list(conditions or (("shared_on",) if quick else ALL))
    simulated = [c for c in conditions if c in CONDITIONS]
    mode = f"{'quick' if quick else 'full'}-{'offline' if llm is None else llm.provider}"
    run_id = run_id or f"bench-s{seed}-{mode}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    decoys, rounds = _budget(quick, max_sessions, n_seeds)
    start = time.perf_counter()
    tagger = tagger or get_tagger()
    tagger.tag_many(["warm-up"])
    load_ms = (time.perf_counter() - start) * 1000
    write_manifest(
        out_dir, run_id, gold_dir, seed=seed, conditions=conditions, decoys=decoys, rounds=rounds,
        quick=quick, model=None if llm is None else f"{llm.provider}:{getattr(llm, 'model', '')}",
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
        per_family = QUICK_EVAL_PER_FAMILY if quick else EVAL_PER_FAMILY
        items = evalset.eval_items(scripts, families, per_family, seed, tagger)
        truth = evalset.truth_graph(scripts, families, tagger, out_dir)

    rows: list[Row] = []
    hits: dict[str, dict] = {}
    on_store: CountingStore | None = None
    for condition in simulated:
        store = CountingStore(store_factory(condition), meter)
        if store.list_conversations() or store.list_assignments():
            raise RuntimeError(
                f"{condition}: the store is not empty; give each condition and seed its own "
                "empty datapack (docs/evaluation.md section 9)"
            )
        _ensure_genuine_model(store, tagger, negatives_path)
        sharing, strategy = CONDITIONS[condition]
        print(f"condition={condition} rounds={rounds} decoys={decoys} llm={mode}", flush=True)
        with store.purpose("learn"):
            summaries = run_rounds(
                store, rounds=rounds, seed=seed, decoys=decoys, families=families,
                sharing_enabled=sharing, strategy=strategy, llm=llm, scripts_dir=scripts_dir,
                tagger=tagger, run_tag=condition, **runner_options,
            )  # fmt: skip
        _stop_if_partial(condition, summaries)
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
            mine += baseline_rows(store, tagger, llm, items, run_id, seed, hits[condition],
                                  out_dir / "model_calls_simulated.jsonl")  # fmt: skip
        seeds.save(out_dir, condition, seed, rounds * decoys, mine, by_round, sorted(ids),
                   coverage_groups(store, condition), prompt_versions())  # fmt: skip
        _record(store, mine, dry)
        rows += mine
        print(f"{condition}: {store.summary()}")

    # The other side of a comparison may come from an earlier invocation on another datapack.
    if simulated:
        diff = seeds.differences(out_dir, seed, run_id, rounds * decoys)
        _record(store, diff, dry)
        rows += diff

    other: CountingStore | None = on_store
    for name in EXTRA:
        if name not in conditions:
            continue
        other = other or CountingStore(store_factory(name))
        if name == "real":
            extra = evaluate_real(
                other,
                tagger,
                run_id=run_id,
                seed=seed,
                gold_dir=gold_dir,
                llm=llm,
                log=out_dir / "model_calls_real.jsonl",
            )
            extra += gold_rows(run_id, seed, gold_dir)
            if extra:
                runs = log_test_run(out_dir, run_id, gold_dir, why)
                extra.append(make_row(run_id, seed, "gold;test split", "test_split_runs", runs,
                                      runs, source="real"))  # fmt: skip
        elif name == "outsider":
            extra = evaluate_outsider(other, tagger, run_id=run_id, seed=seed, root=outsider_root)
        else:
            extra = latency_rows(other, tagger, items, run_id=run_id, seed=seed, load_ms=load_ms)
        _record(other, extra, dry)
        rows += extra
        print(f"{name}: {other.summary()}")

    _emit(rows, out_dir, dry)
    return rows


def _stop_if_partial(condition: str, summaries: Sequence[dict]) -> None:
    """flow.md 12.1: a run with a skipped step stops; no figure comes from part of a run."""
    skipped = [f"round {i}: {', '.join(s['skipped'])}" for i, s in enumerate(summaries)
               if s.get("skipped")]  # fmt: skip
    if skipped:
        raise RuntimeError(
            f"benchmark stopped, {condition} did not finish cleanly ({'; '.join(skipped)}); "
            "no figure is reported for it"
        )


def _emit(rows: Sequence[Row], out_dir: Path, dry: bool = False) -> None:
    prefix = f"[{LABEL}] " if dry else ""
    for row in rows:
        print(
            f"{prefix}run_id={row.run_id} seed={row.seed} condition={row.condition} "
            f"metric={row.metric} value={row.value:.4f} n={row.n} "
            f"ci=[{row.ci_low:.4f},{row.ci_high:.4f}] source={row.source}"
        )
    if rows and not dry:
        for path in report.write(rows, out_dir):
            print(f"wrote {path}")


def _ensure_genuine_model(store: CountingStore, tagger: Any, path: str | Path) -> None:
    """Seed the genuine-contact models once, so false alarms can be measured."""
    if any(f.scam_class == GENUINE_CLASS for f in store.list_families()):
        return
    try:
        seed_negatives.seed(store, tagger=tagger, now=datetime.now(UTC).isoformat(), path=path)
    except FileNotFoundError:
        print("genuine model not seeded: run python -m tools.make_negative_set first")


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
        _record(CountingStore(stores[-1]), mean, dry)
        _emit([*rows, *mean], out_dir)
        rows += mean
    return rows


def _record(store: CountingStore, rows: Sequence[Row], dry: bool) -> None:
    if dry:
        return
    for row in rows:
        store.add_benchmark_row(row, AGENT_ID)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bench.run")
    parser.add_argument(
        "--quick", action="store_true", help="20 sessions, one family; needs --llm on a live store"
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--seed", type=int)
    which.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--aggregate", action="store_true", help="only average saved runs")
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
        per_seed = seeds.saved_rows(OUT_DIR, simulated, seed_list)
        for seed in seed_list:
            per_seed += seeds.differences(OUT_DIR, seed, "bench-mean")
        mean = seeds.aggregate(OUT_DIR, simulated, seed_list, "bench-mean")
        _emit([*per_seed, *mean], OUT_DIR)
        return
    live = os.environ.get("DV_ENV") != "test"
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
    )


if __name__ == "__main__":
    main()
