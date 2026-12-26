"""Version 2 of the synthetic tagger lines: the judge's fixes (scratch/judge_setb/verdict.md).

Everything here is synthetic, model-written and model-labelled. Reads data/synth (never
writes it) and writes data/synth/v2. Steps, each resumable:

    python -m tools.gen_v2 pilot --writer gptoss     # 30 lines of Hindi and Hinglish to read
    python -m tools.gen_v2 relabel                   # v1 label mismatches under PR-gen-label v2
    python -m tools.gen_v2 generate
    python -m tools.gen_v2 finish                    # seed v1 rows, balance, export, measure
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from adapters.llm.base import BadReply, LLMError
from core import config
from core.taxonomy import MOVES
from tools import gen_finish, gen_support, gen_turns, prelabel
from tools.gen_finish import FRESH, INDIC, RELABEL, USAGE, V1, V2, _append, briefs
from tools.gen_support import LANGUAGES, REJECTED, _read_jsonl

_REPO = Path(__file__).resolve().parents[1]
CAP_USD = 6.0  # per provider, for the whole v2 task
THIN_HELDOUT = ("mv_block_verify", "mv_reward", "mv_proof_prop")


class Budget:
    """Token usage across runs; stops at CAP_USD per provider."""

    def __init__(self, out: Path, models: gen_turns.Models) -> None:
        self.path, self.models = out / USAGE, models
        self.before = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def usage(self) -> dict:
        return gen_support._add_usage(self.before, self.models.usage())

    def spent(self) -> dict[str, float]:
        return gen_support.cost_by_provider(self.usage())

    def save(self) -> bool:
        self.path.write_text(json.dumps(self.usage()), encoding="utf-8")
        return max(self.spent().values()) < CAP_USD


def _run(jobs: list, work, keep, budget: Budget, workers: int) -> Counter:
    """Run `work(job)` in parallel; `keep(job, result)` is single-threaded. Stops at the cap."""
    errors: Counter = Counter()
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(jobs), workers * 4):
            futures = {pool.submit(work, job): job for job in jobs[start : start + workers * 4]}
            failed = 0
            for future in as_completed(futures):
                try:
                    keep(futures[future], future.result())
                except LLMError as error:
                    errors[str(error)] += 1
                    failed += 1
            if not budget.save():
                errors["stopped: cost cap"] += 1
                break
            if failed == len(futures):
                errors["stopped: every call of a batch failed"] += 1
                break
    return errors


def relabel(v1: Path, out: Path, models: gen_turns.Models, workers: int) -> Counter:
    """Ask the v2 labeller about every v1 label mismatch. No new writer call."""
    done = {r["v1_line"] for r in _read_jsonl(out / RELABEL)}
    jobs = [
        (number, row)
        for number, row in enumerate(_read_jsonl(v1 / REJECTED), 1)
        if row["rejected_by"] == "label_mismatch" and number not in done
    ]

    def work(job: tuple) -> list[str] | None:
        number, row = job
        labeller = gen_turns.LABELLER_FOR[row["writer"]]
        prompt = gen_turns.build_labeller_prompt(f"{row['brief_id']}-{number}", row["text"])
        try:
            reply = models.get(labeller).complete(prompt, prelabel.SCHEMA)
        except BadReply:
            return None
        return [m for m in MOVES if m in reply["moves"]]

    def keep(job: tuple, labelled: list[str] | None) -> None:
        number, row = job
        same = labelled == row["moves"]
        new = row | {
            "v1_line": number,
            "synthetic": True,
            "labeller": gen_turns.LABELLER_FOR[row["writer"]],
            "labelled_moves_v1": row["labelled_moves"],
            "labelled_moves": labelled,
            "labeller_prompt": gen_turns.LABELLER_PROMPT_ID,
            "rejected_by": None if same else "label_mismatch",
        }
        _append(out / RELABEL, [new])

    return _run(jobs, work, keep, Budget(out, models), workers)


def generate(out: Path, models: gen_turns.Models, workers: int) -> Counter:
    """New briefs, the replaced Hindi/Hinglish cells and the thin held-out cells."""
    old, new = briefs(V1, out)
    real_records = gen_support.load_real(_REPO / "data" / "raw")
    real = gen_support.real_shingles(real_records)
    bounds = gen_support.length_bounds(real_records)
    budget = Budget(out, models)
    errors: Counter = Counter()

    def work(job: tuple) -> list[dict]:
        return gen_turns.run_job(job, models, bounds, real)

    def keys() -> set:
        return {(r["brief_id"], r["language"], r["writer"], r["round"]) for r in fresh()}

    def fresh() -> list[dict]:
        return _read_jsonl(out / FRESH)

    def keep(job: tuple, records: list[dict]) -> None:
        brief, language, _, _ = job
        limit = config.GEN_LINES_PER_CALL if brief["kind"] == "genuine" else config.GEN_V2_KEEP
        kept = 0
        for record in records:
            record["topic"] = brief.get("topic")
            if record["rejected_by"] is None:
                words = set(gen_support.words(record["text"]))
                if kept >= limit:
                    record["rejected_by"] = "cell_full"
                elif gen_support.near_duplicate(record["text"], seen[language]):
                    record["rejected_by"] = "near_duplicate"
                else:
                    kept += 1
                    seen[language].append(words)
        _append(out / FRESH, records)

    seen: dict[str, list[set[str]]] = {lang: [] for lang in LANGUAGES}
    for row in gen_finish.carried(V1) + fresh():
        if not row["rejected_by"]:
            seen[row["language"]].append(set(gen_support.words(row["text"])))

    # 1. New briefs, both writers; later rounds only where nothing was accepted.
    for round_no in range(config.GEN_V2_ROUNDS):
        done = keys()
        have = {(r["brief_id"], r["language"]) for r in fresh() if not r["rejected_by"]}
        jobs = [
            (b, lang, w, round_no)
            for b in new
            for lang in LANGUAGES
            for w in ("gptoss", "haiku")
            if not (round_no and (b["brief_id"], lang) in have)
        ]
        jobs = [j for j in jobs if (j[0]["brief_id"], j[1], j[2], j[3]) not in done]
        random.Random(7 + round_no).shuffle(jobs)
        errors += _run(jobs, work, keep, budget, workers)

    # The two false alarms: more rounds until each language has enough accepted lines.
    for round_no in range(1, config.GEN_V2_PATTERN_ROUNDS):
        for topic in ("otp", "reach"):
            of_topic = [b for b in new if b.get("topic") == topic]
            ids = {b["brief_id"] for b in of_topic}
            have = Counter(
                r["language"] for r in fresh() if r["brief_id"] in ids and not r["rejected_by"]
            )
            done = keys()
            jobs = [
                (b, lang, w, round_no)
                for b in of_topic
                for lang in LANGUAGES
                for w in ("gptoss", "haiku")
                if have[lang] < config.GEN_V2_PATTERN_LINES
                and (b["brief_id"], lang, w, round_no) not in done
            ]
            errors += _run(jobs, work, keep, budget, workers)

    # 2. The gpt-oss Hindi and Hinglish cells, rewritten from the old briefs with writer v3.
    cells = gen_turns.Cells()
    old_ids = {b["brief_id"] for b in old}
    for r in fresh():
        if not r["rejected_by"] and r["brief_id"] in old_ids and r["writer"] == "gptoss":
            cells.add(r["kind"], r["moves"], r["language"], r["writer"])
    done = keys()
    pending = [
        (b, lang, "gptoss", 0)
        for b in old
        if b.get("topic") != "personal"
        for lang in INDIC
        if (b["brief_id"], lang, "gptoss", 0) not in done
    ]
    random.Random(17).shuffle(pending)

    def keep_cell(job: tuple, records: list[dict]) -> None:
        brief, language, writer, _ = job
        for record in records:
            record["topic"] = brief.get("topic")
            gen_turns._keep(record, cells, seen)
        _append(out / FRESH, records)

    step = workers * 4
    for start in range(0, len(pending), step):
        batch = [j for j in pending[start : start + step] if cells.wanted(j[0], j[1], j[2])]
        errors += _run(batch, work, keep_cell, budget, workers)
        if max(budget.spent().values()) >= CAP_USD:
            break

    # 3. Held-out writer: thin cells, only briefs the tagger never trains on.
    unseen = [
        b
        for b in old + new
        if b["kind"] == "move" and gen_support.split_of(b["brief_id"]) == "eval"
    ]
    random.Random(27).shuffle(unseen)
    for move in THIN_HELDOUT:
        for language in LANGUAGES:
            for round_no, brief in (
                (n, b) for n in range(config.GEN_V2_ROUNDS) for b in unseen if move in b["moves"]
            ):
                rows = gen_finish.carried(V1) + fresh()
                mine = [
                    r
                    for r in rows
                    if r["writer"] == "glm"
                    and not r["rejected_by"]
                    and r["language"] == language
                    and move in r["moves"]
                    and gen_support.split_of(r["brief_id"]) == "eval"
                ]
                if (
                    len(mine) >= config.GEN_HELDOUT_PER_CELL
                    and len({r["brief_id"] for r in mine}) >= config.GEN_V2_HELDOUT_BRIEFS
                ):
                    break
                if (brief["brief_id"], language, "glm", round_no) in keys():
                    continue
                errors += _run([(brief, language, "glm", round_no)], work, keep, budget, 1)
            if max(budget.spent().values()) >= CAP_USD:
                return errors
    return errors


def pilot(models: gen_turns.Models, writer: str) -> list[str]:
    """30 accepted-or-not lines of Hindi and Hinglish, for a person or agent to read."""
    old, _ = briefs()
    chosen = random.Random(7).sample([b for b in old if b["kind"] == "move"], 5)
    lines = []
    for brief in chosen:
        for language in INDIC:
            prompt = gen_turns.build_writer_prompt(brief, language, 0)
            reply = models.get(writer).complete(prompt, gen_turns.WRITER_SCHEMA)
            lines += [f"{language} | {brief['text']} | {x}" for x in reply["lines"]]
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Version 2 of the synthetic tagger lines.")
    parser.add_argument("step", choices=("pilot", "relabel", "generate", "finish"))
    parser.add_argument("--writer", default="gptoss")
    parser.add_argument("--workers", type=int, default=config.GEN_WORKERS)
    args = parser.parse_args(argv)
    V2.mkdir(parents=True, exist_ok=True)
    models = gen_turns.Models()
    budget = Budget(V2, models)
    errors: Counter = Counter()
    try:
        if args.step == "pilot":
            print("\n".join(pilot(models, args.writer)))
        elif args.step == "relabel":
            errors = relabel(V1, V2, models, args.workers)
        elif args.step == "generate":
            errors = generate(V2, models, args.workers)
        else:
            report = gen_finish.finish(V2)
            print(json.dumps(report["splits"]))
    except (LLMError, ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
    budget.save()
    print("errors:", dict(errors))
    print("cost_usd:", {k: round(v, 4) for k, v in budget.spent().items()})


if __name__ == "__main__":
    main()
