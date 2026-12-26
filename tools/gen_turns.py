"""Generate synthetic training turns for the move tagger (learning plane only).

Three roles that never share context: a step brief (data file), a writer that sees the brief
but no taxonomy, and a labeller of another model family that sees the move definitions but
not the brief. A turn is kept only when the labeller's set equals the brief's set.

    python -m tools.gen_turns --max-cost 6 [--rounds 2] [--pilot 20] [--heldout]

Resumable: a (brief, language, writer, round) already in the output is skipped, and money
spent in earlier runs counts against --max-cost. Only counts are printed.
Writes only under --out (data/synth). Nothing here touches the store.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from adapters.llm.base import LLM, BadReply, LLMError, get_llm
from core import config
from core.taxonomy import MOVES
from core.types import SCHEMA_VERSION
from tools import gen_support, prelabel
from tools.gen_support import (
    HELDOUT,
    HELDOUT_WRITERS,
    LANGUAGES,
    NEGATIVES,
    REJECTED,
    REPORT,
    TRAIN,
    WRITERS,
    Cells,
    _add_usage,
    _read_jsonl,
    build_report,
    cost_by_provider,
    export_tagger,
    load_briefs,
)

_REPO = Path(__file__).resolve().parents[1]

# The labeller is always of another family than the writer.
LABELLER_FOR = {"gptoss": "haiku", "haiku": "gptoss", "glm": "gptoss"}

WRITER_PROMPT_ID = "PR-gen-writer v2"
WRITER_PROMPT = """You write sample messages for a dataset that trains a filter protecting people \
in India from phone and message fraud. The samples are never sent to anyone.

Write {count} different versions of ONE message, exactly as the sender would {verb} it to the \
recipient.

What the message does: {brief}
(That line talks ABOUT the message. "The person", "them" and "their" mean the recipient, whom \
you address directly as "you". Do not swap who did, has or owns what.)
Language: {language}
Channel: {channel}
Style: {style}

Rules:
- Say ONLY what "What the message does" describes. NEVER add another claim, reason, request, \
warning, time limit, promise, reassurance or self-introduction. If it does not say that the \
sender identifies themselves, do not say who is speaking and do not name any organisation.
- Do not add words like "now", "immediately", "today", "turant" or "abhi" unless the \
description has time pressure.
- Only the words of the message: first person, no narration, no quotation marks, no speaker label.
- One to three sentences. The versions MUST differ clearly in wording, sentence shape and length.
- NEVER write a phone number, account number, card number, UPI id, reference number or web \
address. Use [PHONE], [ACCOUNT], [UPI], [LINK] or [NAME]. Money may be a plain rupee amount.

Return one JSON object: {{"lines": [ ... {count} strings ... ]}}"""

LABELLER_PROMPT_ID = "PR-gen-label v1"
PROMPTS = [WRITER_PROMPT_ID, LABELLER_PROMPT_ID]
# docs/glossary.md section 2: meaning, and what the move is not.
_GLOSSARY = """mv_authority: claims to be an official or an institution. Not proof of a scam: \
genuine bank desks claim authority too.
mv_accusation: says the target is implicated in something. Not a threat: the accusation says what \
you did, the threat says what will happen.
mv_threat: names a penalty. Not urgency: a penalty with no deadline is a threat only.
mv_isolate: forbids telling anyone. Not blocking verification: isolation cuts off people.
mv_urgency: imposes a deadline. Real couriers and banks use deadlines too.
mv_proof_prop: shows fake proof (badge photo, case number offered as proof, profit screenshots). \
A claimed number that is only a detail is not the move.
mv_block_verify: stops independent checking ("do not hang up", "do not call the bank"). Not \
mv_isolate.
mv_reward: promises gain or relief. Not a payment to the target that has already happened.
mv_rapport: builds trust. Not ordinary politeness in a greeting with no other purpose.
mv_handoff: passes the target to another role.
mv_install: asks the target to install an app or share the screen. Not merely sending a link.
mv_payment: demands money or payment details."""
_EXTRA_RULES = """Label only what this message itself does, whoever may have sent it. Many \
messages perform no move; then return an empty list.
- mv_authority needs the sender to say who they are or which organisation they act for. A message \
that names nobody is not authority.
- A warning never to share an OTP, PIN or password is not mv_isolate.
- A greeting, acknowledgement, question about hearing, or plain logistics has no move."""

_LANGUAGE = {
    "en": "English, as people in India speak and type it",
    "hi-Latn": "Hinglish: everyday Hindi mixed with English words, written ONLY in Latin letters "
    "(no Devanagari). Most words must be Hindi.",
    "hi": "Hindi written in Devanagari script, everyday words, not formal literary Hindi",
}
_CHANNEL = {"call": "phone call", "chat": "WhatsApp or SMS text", "video": "video call"}
_STYLES = {
    "call": (
        "Spoken and natural, with the small fillers and politeness of a real call.",
        "Spoken, brisk and confident, short sentences.",
        "Spoken, calm and patient, the way a clerk explains something.",
    ),
    "video": (
        "Spoken face to face on screen, firm and direct.",
        "Spoken, measured and formal, with occasional fillers.",
    ),
    "chat": (
        "Typed on a phone: informal, lower-case is fine, common abbreviations.",
        "Typed like a short business message, plain and to the point.",
        "Typed quickly and casually, the way people really chat in India.",
    ),
}
WRITER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lines"],
    "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
}


def build_writer_prompt(brief: dict, language: str, round_no: int) -> str:
    """The writer sees the brief, language, channel and style. Never a move name."""
    styles = _STYLES[brief["channel"]]
    pick = int(brief["brief_id"][2:], 16) + LANGUAGES.index(language) + round_no
    return WRITER_PROMPT.format(
        count=config.GEN_LINES_PER_CALL,
        verb="type" if brief["channel"] == "chat" else "say",
        brief=brief["text"],
        language=_LANGUAGE[language],
        channel=_CHANNEL[brief["channel"]],
        style=styles[pick % len(styles)],
    )


def build_labeller_prompt(turn_id: str, text: str) -> str:
    """The definitions, then the turn as quoted data. The brief and its label never appear."""
    data = prelabel._BLOCK_DATA.format(
        turn_id=turn_id, escaped_text=text.replace("<", "&lt;").replace(">", "&gt;")
    )
    return "\n\n".join(
        (
            prelabel._INSTRUCTION,
            _GLOSSARY,
            prelabel._BOUNDARIES,
            _EXTRA_RULES,
            prelabel._BLOCK_SCHEMA,
            data,
        )
    )


class Models:
    """One adapter per (thread, model): the adapter's counters are not thread-safe."""

    def __init__(self, factory: Callable[[str], LLM] | None = None) -> None:
        self._factory = factory or (lambda name: get_llm(WRITERS[name][0], model=WRITERS[name][1]))
        self._local = threading.local()
        self._all: list[tuple[str, LLM]] = []
        self._lock = threading.Lock()

    def get(self, name: str) -> LLM:
        cache = self._local.__dict__.setdefault("llms", {})
        if name not in cache:
            cache[name] = self._factory(name)
            with self._lock:
                self._all.append((name, cache[name]))
        return cache[name]

    def usage(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        with self._lock:
            for name, llm in self._all:
                row = out.setdefault(WRITERS[name][1], [0, 0, 0])
                row[0] += llm.requests
                row[1] += llm.input_tokens
                row[2] += llm.output_tokens
        return out


def run_job(job: tuple, models: Models, bounds: dict, real: set[str]) -> list[dict]:
    """One writer call, then one labeller call for each line that passes the cheap gates."""
    brief, language, writer, round_no = job
    prompt = build_writer_prompt(brief, language, round_no)
    lines = models.get(writer).complete(prompt, WRITER_SCHEMA)["lines"]
    labeller = LABELLER_FOR[writer]
    out = []
    for index, line in enumerate(lines[: config.GEN_LINES_PER_CALL]):
        text = " ".join(str(line).replace("。", "।").split())
        limits = bounds["call"]
        if brief["kind"] == "genuine" and brief["channel"] == "chat":
            # Real institutional messages run longer than spoken turns; short ones exist too.
            limits = (limits[0], max(limits[1], bounds["sms"][1]))
        reason = gen_support.first_failure(text, language, limits, real)
        labelled: list[str] | None = None
        if reason is None:
            try:
                reply = models.get(labeller).complete(
                    build_labeller_prompt(f"{brief['brief_id']}-{index}", text), prelabel.SCHEMA
                )
                labelled = [m for m in MOVES if m in reply["moves"]]
                reason = None if labelled == brief["moves"] else "label_mismatch"
            except BadReply:
                reason = "labeller_failed"
        out.append(
            {
                "schema_version": SCHEMA_VERSION,
                "source": "synthetic",
                "real_or_synthetic": "synthetic",
                "writer": writer,
                "writer_model": WRITERS[writer][1],
                "labeller_model": WRITERS[labeller][1],
                "language": language,
                "channel": brief["channel"],
                "family": brief["family"],
                "kind": brief["kind"],
                "moves": brief["moves"],
                "labelled_moves": labelled,
                "brief_id": brief["brief_id"],
                "round": round_no,
                "writer_prompt": WRITER_PROMPT_ID,
                "labeller_prompt": LABELLER_PROMPT_ID,
                "text": text,
                "rejected_by": reason,
            }
        )
    return out


def _destination(record: dict) -> str:
    if record["rejected_by"]:
        return REJECTED
    if record["writer"] in HELDOUT_WRITERS:
        return HELDOUT
    return NEGATIVES if record["kind"] == "genuine" else TRAIN


def generate(
    briefs: list[dict],
    out: Path,
    writers: list[str],
    models: Models,
    *,
    max_cost: float,
    rounds: int = 1,
    seed: int = 7,
    workers: int | None = None,
    raw: Path = _REPO / "data" / "raw",
) -> dict:
    """Run until the cells are full, the briefs are used up or a provider reaches `max_cost`."""
    out.mkdir(parents=True, exist_ok=True)
    real_records = gen_support.load_real(raw)
    real = gen_support.real_shingles(real_records)
    bounds = gen_support.length_bounds(real_records)
    previous = {}
    if (out / REPORT).is_file():
        previous = json.loads((out / REPORT).read_text(encoding="utf-8"))
    spent_before = previous.get("usage", {})

    done, cells, seen = set(), Cells(), {lang: [] for lang in LANGUAGES}
    for name in (TRAIN, HELDOUT, REJECTED, NEGATIVES):
        for r in _read_jsonl(out / name):
            done.add((r["brief_id"], r["language"], r["writer"], r["round"]))
            if not r["rejected_by"]:
                cells.add(r["kind"], r["moves"], r["language"], r["writer"])
                seen[r["language"]].append(set(gen_support.words(r["text"])))

    jobs = []
    for round_no in range(rounds):
        batch = [
            (brief, language, writer, round_no)
            for brief in briefs
            for language in LANGUAGES
            for writer in writers
            if (brief["brief_id"], language, writer, round_no) not in done
        ]
        random.Random(seed + round_no).shuffle(batch)
        jobs += batch

    workers = workers or config.GEN_WORKERS
    errors: Counter = Counter()
    stopped = None
    position = 0
    with ThreadPoolExecutor(workers) as pool:
        while position < len(jobs) and stopped is None:
            batch = []
            while position < len(jobs) and len(batch) < workers * 2:
                brief, language, writer, _ = jobs[position]
                if cells.wanted(brief, language, writer):
                    batch.append(jobs[position])
                position += 1
            futures = [pool.submit(run_job, job, models, bounds, real) for job in batch]
            failed = 0
            for future in as_completed(futures):
                try:
                    records = future.result()
                except LLMError as error:  # not written, so a later run retries it
                    errors[str(error)] += 1
                    failed += 1
                    continue
                for record in records:
                    _keep(record, cells, seen)
                    with (out / _destination(record)).open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            usage = _add_usage(spent_before, models.usage())
            report = build_report(out, usage, errors, PROMPTS)
            (out / REPORT).write_text(json.dumps(report, indent=1), encoding="utf-8")
            if max(cost_by_provider(usage).values()) >= max_cost:
                stopped = "max_cost"
            elif batch and failed == len(batch):
                stopped = "every call of a batch failed"
    usage = _add_usage(spent_before, models.usage())
    report = build_report(out, usage, errors, PROMPTS)
    report["stopped"] = stopped or "jobs exhausted"
    report["length_bounds_chars"] = bounds
    (out / REPORT).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _keep(record: dict, cells: Cells, seen: dict) -> None:
    """The gates that depend on the lines already kept. Single-threaded."""
    if record["rejected_by"]:
        return
    brief = {"kind": record["kind"], "moves": record["moves"]}
    if not cells.wanted(brief, record["language"], record["writer"]):
        record["rejected_by"] = "cell_full"
    elif gen_support.near_duplicate(record["text"], seen[record["language"]]):
        record["rejected_by"] = "near_duplicate"
    else:
        cells.add(record["kind"], record["moves"], record["language"], record["writer"])
        seen[record["language"]].append(set(gen_support.words(record["text"])))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic tagger training turns.")
    parser.add_argument("--out", type=Path, default=_REPO / "data" / "synth")
    parser.add_argument("--briefs", type=Path, default=_REPO / "data/synth/step_briefs.json")
    parser.add_argument("--writers", default="gptoss,haiku")
    parser.add_argument("--max-cost", type=float, default=config.GEN_MAX_COST_USD)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=config.GEN_WORKERS)
    parser.add_argument("--pilot", type=int, help="use only this many briefs, chosen by seed")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.export_only:
        briefs = load_briefs(args.briefs)
        if args.pilot:
            briefs = random.Random(args.seed).sample(briefs, args.pilot)
        try:
            report = generate(
                briefs,
                args.out,
                args.writers.split(","),
                Models(),
                max_cost=args.max_cost,
                rounds=args.rounds,
                seed=args.seed,
                workers=args.workers,
            )
        except (LLMError, ValueError, OSError) as error:
            parser.exit(1, f"error: {error}\n")
        keys = ("stopped", "writers", "gate_rejections", "cost_usd", "requests", "call_errors")
        print(json.dumps({k: report[k] for k in keys}, indent=1))
    print("tagger split:", dict(export_tagger(args.out, PROMPTS)))


if __name__ == "__main__":
    main()
