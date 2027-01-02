"""The README templates of evaluation.md section 10, filled from rows of one source.

A cell without a row says "not measured". Nothing is computed here.
"""

from __future__ import annotations

from collections.abc import Sequence

from bench.metrics import MEAN_SEED, TOKENISER, TRUTH_NOTE, Row, shown

NONE = "not measured"
SIMULATED_NOTE = "simulated, self-authored"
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
            _cell(top1),
            _whole(_find(rows, key, "meko_calls")),
        ])  # fmt: skip
    header = ("Condition", "Seeds", "Sessions", "Missing mass [CI]", "Top-1 [CI]",
              "Meko calls")  # fmt: skip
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


# The reduced benchmark's tables, from the rows of bench/paired.py. The row and note wording
# is fixed by the review of the reduced plan; change it only with the owner.
_ISOLATED_ROW = (
    "Isolated view: each decoy's own chats only. Same chats as the shared row, not a separate run."
)
_ISOLATED_NOTE = (
    "A separate run in which decoys are assigned without seeing each other's counts was not "
    "made. In these runs every assignment was made from all decoys' counts."
)
_PREDICTORS = (
    ("No memory", "paired_none"),
    (_ISOLATED_ROW, "paired_isolated"),
    (_ISOLATED_ROW + " Includes families the decoy never met.", "paired_isolated_all"),
    ("Shared memory, corroborated", "paired_shared"),
    ("All chats, no corroboration filter", "paired_unfiltered"),
    (
        "Difference: shared minus isolated view, includes families the decoy never met",
        "paired_p2b-minus-isolated",
    ),
)
_COVERAGE_NOTES = (
    "Coverage: share of script transitions seen, against an automatically labelled truth graph.",
    "Pooled chats contain each decoy's chats, so this line cannot be lower. It is shown as a "
    "ceiling, not as a finding.",
    "Coverage cannot reach 100%: the truth graph pairs every label of one stage with every label "
    "of the next, while a chat contributes only its top move per turn.",
)
# Addendum 2 of the review: rule names, caveats and forecasts, copied.
_M_CAVEAT = "the pool contains each decoy's observations, so this ratio cannot be below 1"
_H1_CAVEAT = (
    "H1 guards against one decoy's chance mis-tag. It does not guard against a mis-tag the "
    "tagger makes every time; two decoys would agree on it."
)


def paired_tables(rows: Sequence[Row]) -> str:
    """Every cell is shown; nothing is averaged over seeds and nothing is computed here."""
    if any(r.source != "simulated" for r in rows):
        raise ValueError("rows of source simulated only")
    named: dict[tuple, Row] = {}
    for r in rows:
        key, *parts = r.condition.split(";")
        family = next((p[7:] for p in parts if p.startswith("family=")), "")
        named[r.seed, key, family, r.metric] = r
    seeds = sorted({r.seed for r in rows} - {MEAN_SEED})
    chats = sorted({int(r.value) for r in rows if r.metric == "chats"})
    lines = _coverage_lines(named) + _m_lines(named) + _h1_lines(named)
    lines += _h2_h3_lines(named) + _c0_lines(named, seeds) + _predictor_lines(named)
    lines += [
        _ISOLATED_NOTE,
        "Intervals are over evaluation conversations with each trained memory held fixed, so "
        "they do not cover run-to-run variation.",
        "No significance is claimed.",
        "Guided against uniform assignment was not run at this size.",
        f"{SIMULATED_NOTE} · seeds {', '.join(map(str, seeds))} · n = "
        f"{', '.join(map(str, chats))} chats per seed",
    ]
    if len(seeds) == 1:
        lines.append("Demonstration on one seed, not evidence.")
    elif 7 in seeds:
        lines.append("Seed 7: demonstration on one seed, not evidence. It is not counted.")
    return "\n".join(lines)


def _keys(named: dict, key: str) -> list[tuple]:
    """(seed, family, round tag, row) of every row of `key`, in a stable order."""
    return [
        (seed, family, metric.partition("@")[2], named[seed, k, family, metric])
        for seed, k, family, metric in sorted(named)
        if k == key
    ]


def _at(named: dict, seed: int, key: str, metric: str, family: str = "") -> Row | None:
    return named.get((seed, key, family, metric))


def _coverage_lines(named: dict) -> list[str]:
    body = []
    for seed, family, tag, shared in _keys(named, "cov_shared"):
        get = lambda k, s=seed, f=family, t=tag: _at(named, s, k, f"coverage@{t}", f)  # noqa: E731
        best, mean = get("cov_decoy_best"), get("cov_decoy_mean")
        who = "" if best is None else best.condition.split(";decoy=")[1].split(";")[0]
        body.append([
            str(seed), family, tag,
            NONE if mean is None else f"{mean.value:.3f}",
            _of(get("cov_decoy_min")), _of(get("cov_decoy_max")),
            f"{_of(best)} ({who})" if who else NONE,
            _of(shared), _of(get("cov_pooled")),
        ])  # fmt: skip
    header = ("Seed", "Family", "Round", "One decoy, mean", "min", "max", "Best decoy",
              "Shared, corroborated", "All chats pooled")  # fmt: skip
    lines = _markdown(f"Script coverage ({SIMULATED_NOTE})", header, body)
    return [*lines, f"One decoy: {_ISOLATED_ROW}", *_COVERAGE_NOTES, ""]


def _m_lines(named: dict) -> list[str]:
    body = []
    for seed, family, tag, pooled in _keys(named, "m_pooled"):
        best = _at(named, seed, "m_best", f"transitions@{tag}", family)
        ratio = _at(named, seed, "m_ratio", f"ratio@{tag}", family)
        body.append([
            str(seed), family, tag, _whole(pooled), _whole(best),
            NONE if ratio is None else f"{ratio.value:.2f}", _M_CAVEAT,
        ])  # fmt: skip
    header = ("Seed", "Family", "Round", "Pooled", "Best single decoy", "Ratio", "Caveat")
    title = f"M, magnitude: distinct truth transitions ({SIMULATED_NOTE})"
    return _markdown(title, header, body)


def _h1_lines(named: dict) -> list[str]:
    body = []
    for seed, family, tag, corroborated in _keys(named, "h1_corroborated"):
        back, one, several = (
            _at(named, seed, f"h1_{group}", f"in_truth@{tag}", family)
            for group in ("held_back", "one_decoy", "several_decoys")
        )
        difference = verdict = None
        if not family:
            difference = _at(named, seed, "h1_difference", f"difference@{tag}")
            held = _at(named, seed, "h1_held", f"held@{tag}")
            verdict = "held" if held.value else "not held"
            if _at(named, seed, "h1_too_few", f"too_few@{tag}"):
                verdict = "too few corroborated transitions to compare"
        body.append([
            str(seed), family or "whole cell", tag,
            _of(corroborated), _of(back), _of(one), _of(several),
            "-" if difference is None else f"{difference.value:+.3f}", verdict or "-",
        ])  # fmt: skip
    header = ("Seed", "Family", "Round", "Corroborated in truth graph",
              "Held back by the filter, in truth graph", "of which one decoy only",
              "of which two or more decoys, not promoted", "Difference", "H1")  # fmt: skip
    title = f"H1, trust filter ({SIMULATED_NOTE})"
    lines = [*_markdown(title, header, body), _H1_CAVEAT]
    return [*lines, *_cells(named, "h1", "H1"), ""]


def _cells(named: dict, rule: str, name: str) -> list[str]:
    row = _at(named, MEAN_SEED, f"{rule}_cells", "cells_held")
    if row is None:
        return []
    return [
        f"{name}: Held in {round(row.value)} of {row.n} cells (final round; seed 7 not counted)."
    ]


def _h2_h3_lines(named: dict) -> list[str]:
    body = []
    for name, key in (
        ("H2: pooled model minus isolated decoy, own families", "paired_h2-minus-isolated"),
        ("H3: corroborated model minus isolated decoy. Forecast recorded now: negative.",
         "paired_h3-minus-isolated"),
        ("H3: corroborated model minus pooled. Forecast recorded now: negative.",
         "paired_h3-minus-pooled"),
    ):  # fmt: skip
        for seed, _, tag, top3 in _keys(named, key):
            if not top3.metric.startswith("next_top3"):
                continue
            verdict = "no bar"
            if key == "paired_h2-minus-isolated":
                held = _at(named, seed, "h2_held", f"held@{tag}")
                verdict = "held" if held.value else "No measurable difference at this size"
            body.append([name, str(seed), tag, str(top3.n), _cell(top3), verdict])
    header = ("Rule", "Seed", "Round", "n transitions", "Top-3 difference [95% CI]", "Result")
    lines = _markdown(f"H2 and H3, prediction ({SIMULATED_NOTE})", header, body)
    return [*lines, *_cells(named, "h2", "H2"), ""]


def _c0_lines(named: dict, seeds: Sequence[int]) -> list[str]:
    body = []
    for seed, family, tag, shared in _keys(named, "cov_shared"):
        if _at(named, seed, "h1_held", f"held@{tag}") is None:
            continue  # only at the rounds a cell is read
        get = lambda k, m, s=seed, f=family, t=tag: _at(named, s, k, f"{m}@{t}", f)  # noqa: E731
        body.append([
            str(seed), family, tag, _of(shared), _of(get("cov_decoy_best", "coverage")),
            _whole(get("cov_shared_not_best", "transitions")),
            _whole(get("cov_best_uncorroborated", "transitions")),
        ])  # fmt: skip
    header = ("Seed", "Family", "Round", "Corroborated", "Best single decoy",
              "Corroborated holds, best decoy lacks",
              "Best decoy holds, never corroborated")  # fmt: skip
    title = f"C0, old P1: corroborated coverage against the best single decoy ({SIMULATED_NOTE})"
    lines = _markdown(title, header, body)
    lines.append("Forecast recorded now: below the best decoy in every cell. No pass bar.")
    for seed in seeds:
        if left := _at(named, seed, "cov_left_family", "decoys_left_family"):
            lines.append(
                f"Seed {seed}: decoys that left their family in any round: {_share(left)}."
            )
    return [*lines, ""]


def _predictor_lines(named: dict) -> list[str]:
    body = []
    for name, key in _PREDICTORS:
        for seed, _, tag, top1 in _keys(named, key):
            if not top1.metric.startswith("next_top1"):
                continue
            top3 = _at(named, seed, key, f"next_top3@{tag}")
            body.append([name, str(seed), tag, _n(top1), _cell(top1), _cell(top3)])
    header = ("Row", "Seed", "Round", "n transitions", "Top-1 [95% CI]", "Top-3 [95% CI]")
    return [*_markdown(f"Next move ({SIMULATED_NOTE})", header, body)]


def _of(row: Row | None) -> str:
    return NONE if row is None else f"{round(row.value * row.n)} of {row.n}"
