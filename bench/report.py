"""Markdown tables and SVG curves. One output holds one source only (I-8)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from bench.metrics import MEAN_SEED, TOKENISER, Row
from bench.readme_tables import readme_tables

SIMULATED_LABEL = "simulated, self-authored scripts"
TRUTH_NOTE = "truth is tagger-labelled, simulated, self-authored scripts"
_TRUTH_METRICS = ("true_unseen_share", "missing_mass_error", "missing_mass")
_COLOURS = ("#1b6ca8", "#c2410c", "#15803d", "#7e22ce")
_W, _H, _PAD = 640, 360, 50
_RATES = ("next_top1", "next_top3", "detection_rate", "false_alarm_rate")
SMALL_N = 100  # below this a share is written as a count (evaluation.md 7.4)


def one_source(rows: Sequence[Row]) -> str:
    """The single source of `rows`; raises if there are none or they are mixed."""
    sources = {r.source for r in rows}
    if len(sources) != 1:
        raise ValueError(f"rows of one source only, got {sorted(sources) or 'none'}")
    return sources.pop()


def label(source: str) -> str:
    return SIMULATED_LABEL if source == "simulated" else "real gold test split"


def _value(row: Row) -> str:
    """ "7 of 12" for a share over few cases; three decimals otherwise."""
    count = row.value * row.n
    rate = row.metric.partition("@")[0] in _RATES and "-minus-" not in row.condition
    if rate and 0 < row.n < SMALL_N and abs(count - round(count)) < 1e-6:
        return f"{round(count)} of {row.n}"
    return f"{row.value:.3f}"


def _notes(rows: Sequence[Row], source: str) -> list[str]:
    """What the reader has to be told beside the figures (evaluation.md 7, 9, 11, 12)."""
    notes = []
    metrics = {r.metric for r in rows}
    if source == "simulated":
        notes.append("Simulators are more consistent than people: treat as an upper bound.")
        if len({r.seed for r in rows}) == 1:
            notes.append("One seed: a demonstration, not evidence.")
        if any(r.condition.startswith("shared_off") for r in rows):
            notes.append("Shared ON has more data per model because it shares.")
    else:
        notes.append("The real set is small: too small for firm conclusions; read n.")
        top1 = {r.condition.split(";")[0]: r.value for r in rows if r.metric == "next_top1"}
        if top1.get("baseline_raw_llm", 0) > top1.get("move_model", 1):
            notes.append("The raw-transcript LLM predicted the next move better than our model.")
    if failed := sum(r.value for r in rows if r.metric == "failed_lookups"):
        notes.append(f"{failed:.0f} raw-transcript LLM calls failed and count as misses.")
    if "detection_rate" in metrics and "false_alarm_rate" not in metrics:
        notes.append("False alarms were not measured, so the detection figure means little alone.")
    return notes


def table(rows: Sequence[Row]) -> str:
    source = one_source(rows)
    lines = [
        f"### Results: {label(source)}",
        "",
        "| run_id | seed | condition | metric | value | n | 95% interval | source |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {r.run_id} | {r.seed} | {r.condition} | {r.metric} | {_value(r)} | {r.n} "
        f"| [{r.ci_low:.3f}, {r.ci_high:.3f}] | {r.source} |"
        for r in rows
    ]
    lines += ["", f"Retrieved tokens counted with the {TOKENISER} tokeniser."]
    if source == "simulated" and any(r.metric.startswith(_TRUTH_METRICS) for r in rows):
        lines.append(f"Note on coverage figures: {TRUTH_NOTE}.")
    lines += _notes(rows, source)
    return "\n".join(lines) + "\n"


def curve_svg(rows: Sequence[Row], metric: str) -> str:
    """Value by round for rows named `<metric>@rNN`: a line per condition and seed.

    Mean rows (seed `MEAN_SEED`) also get their interval drawn as a shaded band.
    """
    source = one_source(rows)
    series: dict[str, list[tuple[int, float, float, float]]] = {}
    seeds = {r.seed for r in rows}
    for r in rows:
        name, _, tag = r.metric.partition("@r")
        if name == metric and tag and ";family=" not in r.condition:
            key = f"{r.condition} seed {r.seed}" if len(seeds) > 1 else r.condition
            series.setdefault(key, []).append((int(tag), r.value, r.ci_low, r.ci_high))
    every = [p for points in series.values() for p in points]
    last = max((p[0] for p in every), default=1)
    top = max([1.0, *(p[1] for p in every)])
    bottom = min([0.0, *(p[2] for p in every)])

    def at(x: int, y: float) -> str:
        px = _PAD + (x - 1) / max(last - 1, 1) * (_W - 2 * _PAD)
        py = _H - _PAD - (y - bottom) / (top - bottom) * (_H - 2 * _PAD)
        return f"{px:.1f},{py:.1f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_W} {_H}" '
        'font-family="sans-serif" font-size="12">',
        f'<rect width="{_W}" height="{_H}" fill="#ffffff"/>',
        f'<text x="{_PAD}" y="20">{metric} by round ({label(source)})</text>',
        f'<path d="M{_PAD},{_PAD} V{_H - _PAD} H{_W - _PAD}" fill="none" stroke="#444"/>',
        f'<text x="8" y="{_PAD + 4}">{top:.1f}</text>',
        f'<text x="8" y="{_H - _PAD + 4}">{bottom:.1f}</text>',
        f'<text x="{_PAD}" y="{_H - _PAD + 16}">1</text>',
        f'<text x="{_W - _PAD}" y="{_H - _PAD + 16}">{last}</text>',
    ]
    for i, (name, points) in enumerate(sorted(series.items())):
        colour = _COLOURS[i % len(_COLOURS)]
        points = sorted(points)
        if seeds == {MEAN_SEED}:
            band = [at(x, high) for x, _, _, high in points]
            band += [at(x, low) for x, _, low, _ in reversed(points)]
            parts.append(f'<polygon points="{" ".join(band)}" fill="{colour}" opacity="0.15"/>')
        path = " ".join(at(x, y) for x, y, _, _ in points)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2"/>')
        parts.append(f'<text x="{_W - 260}" y="{36 + 14 * i}" fill="{colour}">{name}</text>')
    if metric.startswith(_TRUTH_METRICS):
        parts.append(f'<text x="{_PAD}" y="{_H - 8}">Note: {TRUTH_NOTE}.</text>')
    return "\n".join([*parts, "</svg>"]) + "\n"


def write(rows: Sequence[Row], out_dir: Path) -> list[Path]:
    """Separate files per source: tables_<source>.md, <metric>_<source>.svg for per-seed
    lines and <metric>_mean_<source>.svg for the mean over seeds with its band."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for source in sorted({r.source for r in rows}):
        mine = [r for r in rows if r.source == source]
        path = out_dir / f"tables_{source}.md"
        path.write_text(table(mine), encoding="utf-8")
        written.append(path)
        path = out_dir / f"readme_tables_{source}.md"
        path.write_text(readme_tables(mine, source), encoding="utf-8")
        written.append(path)
        for suffix, averaged in (("", False), ("_mean", True)):
            part = [r for r in mine if (r.seed == MEAN_SEED) is averaged]
            for metric in sorted({r.metric.partition("@r")[0] for r in part if "@r" in r.metric}):
                path = out_dir / f"{metric}{suffix}_{source}.svg"
                path.write_text(curve_svg(part, metric), encoding="utf-8")
                written.append(path)
    return written
