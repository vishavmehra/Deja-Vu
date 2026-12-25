"""Runs learning rounds: starts each agent in a fixed order (technical-doc Appendix A).

The auditor goes last, so checks made since the previous round get their explanation
(planner decision D-49). The store is refreshed once, at the start of each round, to read what
other processes wrote (D-50): the agents share one store object, so writes made within a round
are already visible to them. Calls count as "learn".

The runner passes no data between agents. Each gets the store, its own config, a seeded rng
and the time; what an agent returns is only counted for the summary line. The one thing the
runner injects is a decoy's counterpart, and to pick it, it reads that decoy's open
assignment from the store. This is the only place the clock is read.

    python -m orchestrate.runner --rounds N --seed S [--no-sharing] [--strategy uniform] [--offline]
        [--run-tag TAG] [--max-calls N] [--scripts-dir DIR]

Sample scripts (`--scripts-dir sim/sample_scripts`) force a run tag starting "sample", so their
assignment, session and scammer ids all carry it. The aggregate counts carry no tag, so a store
holds sample sessions or hidden-script sessions, never both.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
import random
import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from adapters.llm.base import LLM, LLMError, get_llm
from adapters.meko.store import LiveStore, MekoError, Store, get_store
from agents import auditor, cartographer, decoy, librarian, strategist, tracer, verifier
from core import config
from sim.scammer import DEFAULT_SCRIPTS_DIR, Scammer, Script, load_scripts

# Rate limits and timeouts, plus the Meko failures below. Anything else stops the run.
TRANSIENT = (LLMError, TimeoutError, ConnectionError)
MEKO_TRANSIENT = {"network", "429", "500", "502", "503", "504", "session_expired"}
MEKO_REFUSED = {"401", "403", "no_key", "no_datapack"}  # plus any quota or limit code
ATTEMPTS = 3
SAMPLE_TAG = "sample"
_SAMPLE_ID = re.compile(rf"as:s-?\d+-{SAMPLE_TAG}-")  # an assignment made from sample scripts
BACKOFF_SECONDS = 30.0  # doubles; the LLM adapter has already made its own short retries

log = logging.getLogger(__name__)
T = TypeVar("T")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _refused(error: MekoError) -> bool:
    """A quota, auth or setup refusal: trying again cannot help and may spend quota."""
    code = error.code.lower()
    rate = code == "429" or "rate" in code
    return not rate and (code in MEKO_REFUSED or "limit" in code or "quota" in code)


def run_rounds(
    store: Store,
    *,
    rounds: int,
    seed: int,
    decoys: int = config.DECOYS_PER_ROUND,
    families: Sequence[str] | None = None,
    sharing_enabled: bool = True,
    strategy: Literal["thompson", "uniform"] = "thompson",
    llm: LLM | None = None,
    scripts_dir: str | Path = DEFAULT_SCRIPTS_DIR,
    clock: Callable[[], str] = _utc_now,
    salt: str | None = None,
    tagger: cartographer.Tagger | None = None,
    sleep: Callable[[float], None] = time.sleep,
    run_tag: str = "",
    max_calls: int = config.MAX_STORE_CALLS,
) -> list[dict[str, Any]]:
    """Run rounds 0..rounds-1 and return one summary per round.

    Round ids come from (seed, run_tag, index), so repeating a call repeats no work. Give a
    second condition on the same store its own `run_tag`; rng streams do not depend on it.
    `families=None` means every family the scripts cover. `llm=None` is offline,
    test store only.
    """
    if (llm is None or llm.provider == "fake") and isinstance(store, LiveStore):
        # Canned or placeholder lines would enter real shared memory and spend lifetime quota.
        what = "offline mode" if llm is None else "the fake language model"
        raise SystemExit(f"refused: {what} may not be used with the live store")
    if not re.fullmatch(r"[A-Za-z0-9_.-]*", run_tag):  # ":" separates the parts of an id
        raise ValueError("run_tag may hold only letters, digits, '_', '.' and '-'")
    salt = salt or os.environ.get("DV_ENTITY_SALT", "")
    if not salt:
        raise ValueError("set DV_ENTITY_SALT: the tracer needs it")  # fail before any write
    by_family: dict[str, list[Script]] = {}
    scripts = load_scripts(scripts_dir)
    sample = any(script.sample for script in scripts)
    if sample and not all(script.sample for script in scripts):
        raise SystemExit(f"refused: {scripts_dir} mixes sample and non-sample scripts")
    if sample:
        run_tag = f"{SAMPLE_TAG}-{run_tag}" if run_tag else SAMPLE_TAG
    elif run_tag.startswith(SAMPLE_TAG):
        raise ValueError(f'a run_tag starting "{SAMPLE_TAG}" is kept for sample scripts')
    unplaced = sum(not script.family_hint for script in scripts)  # never assigned
    for script in scripts:
        if script.family_hint:
            by_family.setdefault(script.family_hint, []).append(script)
    families = sorted(by_family) if families is None else list(families)
    missing = [f for f in families if f not in by_family]
    if missing or not families:
        raise ValueError(f"no scripts in {scripts_dir} for: {', '.join(missing) or 'any family'}")
    log.info("loaded %d scripts", len(scripts))
    decoy_ids = [f"decoy_{n:02d}" for n in range(1, decoys + 1)]

    summaries = []
    with store.purpose("learn"):
        if any(bool(_SAMPLE_ID.match(a.assign_id)) != sample for a in store.list_assignments()):
            raise SystemExit(
                "refused: this store already holds "
                + ("hidden-script" if sample else "sample")
                + " sessions; sample and benchmark data may not share a datapack"
            )
        try:
            for index in range(rounds):
                used = sum(store.call_counts().values())
                if used >= max_calls:
                    raise SystemExit(
                        f"stopped before round {index}: {used} Meko calls reached the limit of "
                        f"{max_calls}; ask the owner before raising --max-calls"
                    )
                summary = _run_round(
                    store,
                    seed,
                    index,
                    round_id=f"s{seed}-{run_tag}-r{index}" if run_tag else f"s{seed}-r{index}",
                    decoy_ids=decoy_ids,
                    families=families,
                    by_family=by_family,
                    sharing_enabled=sharing_enabled,
                    strategy=strategy,
                    llm=llm,
                    clock=clock,
                    salt=salt,
                    tagger=tagger,
                    sleep=sleep,
                )
                line = " ".join(f"{key}={value}" for key, value in summary.items())
                print(f"{line} scripts without family: {unplaced}", flush=True)
                summary["scripts_without_family"] = unplaced
                summaries.append(summary)
        finally:
            try:
                store.flush()
            except MekoError as error:  # never hide what stopped the run
                log.error("final flush failed (%s): buffered writes are unsaved", error.code)
            calls = store.call_counts()
            detail = "".join(f" {name}={n}" for name, n in sorted(calls.items()))
            spent = store.purpose_counts()
            if spent:
                totals = " ".join(f"{p}={sum(t.values())}" for p, t in sorted(spent.items()))
                detail += f"; by purpose: {totals}"
            print(f"store calls: total={sum(calls.values())}{detail}", flush=True)
    return summaries


def _run_round(
    store: Store,
    seed: int,
    index: int,
    *,
    round_id: str,
    decoy_ids: list[str],
    families: list[str],
    by_family: dict[str, list[Script]],
    sharing_enabled: bool,
    strategy: Literal["thompson", "uniform"],
    llm: LLM | None,
    clock: Callable[[], str],
    salt: str,
    tagger: cartographer.Tagger | None,
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    skipped: list[str] = []

    def step(name: str, call: Callable[[], T], final: tuple[type[Exception], ...] = ()) -> T | None:
        for attempt in range(ATTEMPTS):
            try:
                return call()
            except final:
                raise
            except (*TRANSIENT, MekoError) as error:
                meko = isinstance(error, MekoError)
                if meko and (_refused(error) or error.code not in MEKO_TRANSIENT):
                    raise
                # The type or code only: a message could quote a prompt.
                what = f"MekoError {error.code}" if meko else type(error).__name__
                log.warning("%s %s: %s", round_id, name, what)
                if attempt < ATTEMPTS - 1:
                    sleep(BACKOFF_SECONDS * 2**attempt)
        log.warning("%s %s: skipped; its work stays open", round_id, name)
        skipped.append(name)
        return None

    def rng(agent: str) -> random.Random:
        return random.Random(f"{seed}:{index}:{agent}")

    def chat(decoy_id: str) -> str | None:
        # Same rule as the decoy: it serves its first open assignment.
        waiting = store.list_open_assignments(decoy_id)
        if not waiting:
            return None
        script_rng = rng(f"{decoy_id}:script")
        script = script_rng.choice(by_family[waiting[0].family_id])
        # One simulator instance per conversation is one scammer identity (I-11).
        counterpart = Scammer(script, llm, script_rng, f"sim_{waiting[0].assign_id}")
        return decoy.run(store, counterpart, llm, rng(decoy_id), decoy_id=decoy_id, now=clock())

    # Without a fresh read no agent acts: the whole round is skipped.
    if not step("refresh", lambda: store.refresh() or True):
        counts = "assigned full_chats timeouts tagged promoted quarantined traced playbooks"
        zeros = dict.fromkeys([*counts.split(), "explained"], 0)
        return {"round_id": round_id, **zeros, "skipped": skipped}

    def assign() -> dict[str, int]:
        # A decoy still holding an assignment gets no new one, so at most one is ever open per
        # decoy, however many rounds fail.
        idle = [d for d in decoy_ids if not store.list_open_assignments(d)]
        return strategist.run(
            store,
            rng("strategist"),
            n_assignments=len(idle),
            decoy_ids=idle,
            families=families,
            mode=strategy,
            round_id=round_id,
        )

    planned = step("strategist", assign)
    ends: list[str] = []  # how each chat ended, read back from the store for the summary
    for name in decoy_ids:
        try:
            # No retries here: the LLM adapter has already waited and retried (flow 12.2).
            session_id = step(name, functools.partial(chat, name), final=(LLMError,))
        except LLMError:
            print(f"{round_id}: language model unavailable, no more chats this round", flush=True)
            skipped.append("decoys")
            break
        if session_id:
            session = store.get_conversation(session_id)
            ends.append(session.ended if session else "unknown")
    tagged = step("cartographer", lambda: cartographer.run(store, tagger=tagger, now=clock()))
    checked = step(
        "verifier",
        lambda: verifier.run(store, now=clock(), sharing_enabled=sharing_enabled),
    )
    traced = step("tracer", lambda: tracer.run(store, salt=salt, now=clock()))
    written = step("librarian", lambda: librarian.run(store, now=clock()))
    explained = step("auditor", lambda: auditor.run(store, now=clock()))
    step("flush", store.flush)  # once per round: each flush costs a metered turn

    return {
        "round_id": round_id,
        "assigned": planned["written"] if planned else 0,
        "full_chats": len(ends) - ends.count("timeout"),
        "timeouts": ends.count("timeout"),
        "tagged": tagged["sessions"] if tagged else 0,
        "promoted": len(checked["promoted"]) if checked else 0,
        "quarantined": len(checked["quarantined"]) if checked else 0,
        "traced": traced["sessions"] if traced else 0,
        "playbooks": len(written or {}),
        "explained": len(explained["written"]) if explained else 0,
        "skipped": skipped,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m orchestrate.runner")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--seed", type=int, default=int(os.environ.get("DV_SEED") or 7))
    parser.add_argument("--no-sharing", action="store_true", help="promote nothing")
    parser.add_argument("--strategy", choices=("thompson", "uniform"), default="thompson")
    parser.add_argument(
        "--offline", action="store_true", help="no language model (test store only)"
    )
    parser.add_argument("--run-tag", default="", help="separates conditions on one store")
    parser.add_argument(
        "--max-calls", type=int, default=config.MAX_STORE_CALLS, help="stop at this many Meko calls"
    )
    parser.add_argument(
        "--scripts-dir", default=DEFAULT_SCRIPTS_DIR, help="folder of scammer scripts"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        run_rounds(
            get_store(),  # the fake refuses to exist outside pytest (I-14)
            rounds=args.rounds,
            seed=args.seed,
            sharing_enabled=not args.no_sharing,
            strategy=args.strategy,
            llm=None if args.offline else get_llm(),
            run_tag=args.run_tag,
            max_calls=args.max_calls,
            scripts_dir=args.scripts_dir,
        )
    except MekoError as error:
        if not _refused(error):
            raise
        line = f"stopped: Meko refused further calls (limit or access: {error.code})"
        raise SystemExit(line) from None


if __name__ == "__main__":
    main()
