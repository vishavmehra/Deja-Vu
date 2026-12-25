"""The README templates of evaluation.md section 10, filled from rows of one source.

A cell without a row says "not measured". Nothing is computed here.
"""

from __future__ import annotations

from collections.abc import Sequence

from bench.metrics import MEAN_SEED, TOKENISER, TRUTH_NOTE, Row, shown

NONE = "not measured"
_SYSTEMS = (
    ("Move model with backoff", "move_model"),
    ("Move n-gram", "baseline_ngram"),
    ("Pooled transcripts", "baseline_pooled"),
    ("Raw-transcript LLM", "baseline_raw_llm"),
)


def _find(rows: Sequence[Row], condition: str, metric: str) -> Row | None:
    """The row of `condition` (its first ";" part) for `metric`, at the last round.

    The mean over seeds is preferred when it exists.
    """
    found = [
        r for r in rows
        if r.condition.split(";")[0] == condition and r.metric.partition("@")[0] == metric
        and ";family=" not in r.condition
    ]  # fmt: skip
    return max(found, key=lambda r: (r.metric, r.seed == MEAN_SEED, r.seed), default=None)


def _cell(row: Row | None) -> str:
    if row is None:
        return NONE
    if row.ci_low == row.ci_high:
        return shown(row)
    return f"{shown(row)} [{row.ci_low:.3f}, {row.ci_high:.3f}]"


def _n(row: Row | None) -> str:
    return NONE if row is None else str(row.n)


def _whole(row: Row | None) -> str:
    return NONE if row is None else f"{row.value:.0f}"


def _share(row: Row | None) -> str:
    return NONE if row is None else f"{round(row.value * row.n)} / {row.n}"


def _markdown(title: str, header: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
    lines = [f"**{title}**", "", "| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return [*lines, ""]


def _r1(rows: Sequence[Row]) -> list[str]:
    sessions = _whole(_find(rows, "move_model", "sessions"))
    body = []
    for name, key in _SYSTEMS:
        top1, top3 = _find(rows, key, "next_top1"), _find(rows, key, "next_top3")
        body.append([name, sessions, _n(top1), _cell(top1), _cell(top3)])
    header = ("System", "n sessions", "n transitions", "Top-1 [95% CI]", "Top-3 [95% CI]")
    return _markdown("Table R1: real data (gold test split)", header, body)


def _r2(rows: Sequence[Row]) -> list[str]:
    body = []
    for lang in ("en", "hi", "hi-Latn"):
        f1 = _find(rows, "tagger", f"tagger_macro_f1.{lang}")
        body.append([
            lang, _n(f1), _cell(f1),
            _whole(_find(rows, "tagger", f"moves_averaged.{lang}")),
            _cell(_find(rows, "tagger", f"ece_mean.{lang}")),
        ])  # fmt: skip
    header = ("Language", "n turns", "Macro-F1 [95% CI]", "Moves averaged", "ECE")
    return _markdown("Table R2: tagger on real test split", header, body)


def _r3(rows: Sequence[Row]) -> list[str]:
    alarms = _find(rows, "move_model", "false_alarm_rate")
    bound = _find(rows, "move_model", "false_alarm_upper95")
    body = [[
        _n(alarms),
        NONE if alarms is None else str(round(alarms.value * alarms.n)),
        NONE if bound is None else f"{bound.value:.3f}",
        _share(_find(rows, "move_model", "detection_rate")),
    ]]  # fmt: skip
    header = ("n negatives", "Alarms", "False-alarm upper bound (95%)", "Scam fragments detected")
    return _markdown("Table R3: hard negatives (real)", header, body)


def _seeds_of(row: Row | None) -> str:
    """The seeds behind the figures of a line, not every seed that happens to be around."""
    if row is None:
        return NONE
    if row.seed != MEAN_SEED:
        return str(row.seed)
    named = [p for p in row.condition.split(";") if p.startswith("mean of seeds ")]
    return named[0].removeprefix("mean of seeds ") if named else "mean"


def _s1(rows: Sequence[Row]) -> list[str]:
    conditions = (
        ("Shared ON (guided)", "shared_on"),
        ("Shared OFF (isolated decoys)", "shared_off"),
        ("Uniform (random), shared on", "uniform"),
        ("Pooled transcripts (baseline)", "baseline_pooled"),
        ("Difference: ON minus OFF", "shared_on-minus-shared_off"),
        ("Difference: guided minus uniform", "shared_on-minus-uniform"),
    )
    body = []
    for name, key in conditions:
        top1, mass = _find(rows, key, "next_top1"), _find(rows, key, "missing_mass")
        body.append([
            name, _seeds_of(mass or top1),
            _whole(_find(rows, key, "sessions")),
            _cell(mass),
            _cell(_find(rows, key, "missing_mass_error")),
            _cell(top1),
            _whole(_find(rows, key, "meko_calls")),
        ])  # fmt: skip
    header = ("Condition", "Seeds", "Sessions", "Missing mass [CI]", "Estimate error",
              "Top-1 [CI]", "Meko calls")  # fmt: skip
    lines = _markdown("Table S1: simulated, self-authored: shared memory on/off", header, body)
    note = f"Coverage figures: {TRUTH_NOTE}. The comparison is not exact: it carries "
    return [*lines, note + "the labeller's error.", ""]


def _s2(rows: Sequence[Row], source: str) -> list[str]:
    ours = "shared_on" if source == "simulated" else "move_model"
    body = []
    saved = _find(rows, ours, "meko_token_savings.tokens_saved")
    reported = "not returned by the store" if saved is None else _whole(saved)
    for name, key, latency_at, metric in (
        ("Ours", ours, "latency", "check_p95_ms"),
        ("Raw-transcript LLM", "baseline_raw_llm", "baseline_raw_llm", "latency_p95_ms"),
    ):
        median = _find(rows, key, "context_tokens_per_lookup_p50")
        high = _find(rows, key, "context_tokens_per_lookup_p95")
        body.append([
            name,
            f"{_whole(median)} / {_whole(high)}",
            _n(median),
            _cell(_find(rows, key, "model_tokens_per_lookup")),
            _cell(_find(rows, latency_at, metric)),
            _cell(_find(rows, key, "next_top1")),
            reported if name == "Ours" else "-",
        ])  # fmt: skip
    header = (
        "System",
        "Context tokens retrieved (median / p95)",
        "n lookups",
        "Model tokens",
        "p95 latency (ms)",
        "Top-1 [95% CI]",
        "Meko-reported tokens saved",
    )
    named = "simulated, self-authored" if source == "simulated" else source
    lines = _markdown(f"Table S2: cost per lookup ({named})", header, body)
    return [*lines, f"Tokens counted with the {TOKENISER} tokeniser.", ""]


def _s3(rows: Sequence[Row]) -> list[str]:
    named = {r.metric: r for r in rows if ";move_model;" in r.condition}
    body = [[
        _whole(named.get("sessions")),
        _share(named.get("detection_rate")),
        _cell(named.get("next_top3")),
    ]]  # fmt: skip
    header = ("n sessions", "Detected / total", "Top-3 [CI]")
    return _markdown("Table S3: outsider-style (simulated, self-authored)", header, body)


def readme_tables(rows: Sequence[Row], source: str) -> str:
    """Real and simulated templates are separate documents (I-8)."""
    if any(r.source != source for r in rows):
        raise ValueError(f"rows of source {source} only")
    if source == "real":
        lines = _r1(rows) + _r2(rows) + _r3(rows) + _s2(rows, source)
    else:
        # The outsider-style rows have their own table and stay out of the others.
        outsider = [r for r in rows if r.condition.startswith("outsider_style")]
        own = [r for r in rows if not r.condition.startswith("outsider_style")]
        lines = _s1(own) + _s2(own, source) + _s3(outsider)
    return "\n".join(lines)
