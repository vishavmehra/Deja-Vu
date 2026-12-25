"""Markdown tables and SVG curves. One output holds one source only (I-8)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from bench.metrics import CALIB_PREFIX, MEAN_SEED, TOKENISER, TRUTH_NOTE, Row, shown
from bench.readme_tables import readme_tables

SIMULATED_LABEL = "simulated, self-authored scripts"
CALIB_LABEL = "real gold calib split, for tuning only, not a result"
_TRUTH_METRICS = ("true_unseen_share", "missing_mass_error", "missing_mass")
_COLOURS = ("#1b6ca8", "#c2410c", "#15803d", "#7e22ce")
_W, _H, _PAD = 640, 360, 50


def one_source(rows: Sequence[Row]) -> str:
    """The single source of `rows`; raises if there are none or they are mixed."""
    sources = {r.source for r in rows}
    if len(sources) != 1:
        raise ValueError(f"rows of one source only, got {sorted(sources) or 'none'}")
    return sources.pop()


def label(source: str) -> str:
    return SIMULATED_LABEL if source == "simulated" else "real gold test split"


def _notes(rows: Sequence[Row], source: str) -> list[str]:
    """What the reader has to be told beside the figures (evaluation.md 7, 9, 11, 12)."""
    notes = []
    metrics = {r.metric for r in rows}
    if any(m.startswith("next_top") for m in metrics):
        notes.append("A next turn with several moves is a hit if a guess is any one of them.")
    if source == "simulated":
        notes.append("Simulators are more consistent than people: treat as an upper bound.")
        if len({r.seed for r in rows}) == 1:
            notes.append("One seed: a demonstration, not evidence.")
        if any(r.condition.startswith("shared_off") for r in rows):
            notes.append("Shared ON has more data per model because it shares.")
    else:
        notes += [
            "The real set is small: too small for firm conclusions; read n.",
            "Published cases are mostly completed frauds, so early refusals are missing.",
            "Encoder or model pretraining may include public transcripts; this cannot be removed.",
        ]
        if "false_alarm_rate" in metrics:
            notes.append("The false-alarm bound covers only the kinds of message we sampled.")
        top1 = {r.condition.split(";")[0]: r for r in rows if r.metric == "next_top1"}
        raw, ours = top1.get("baseline_raw_llm"), top1.get("move_model")
        if raw and ours and raw.value > ours.value:
            notes.append(_lost_to_raw(raw, ours))
    if failed := sum(r.value for r in rows if r.metric == "failed_lookups"):
        notes.append(f"{failed:.0f} raw-transcript LLM calls failed and count as misses.")
    if "detection_rate" in metrics and "false_alarm_rate" not in metrics:
        notes.append("False alarms were not measured, so the detection figure means little alone.")
    return notes


def _lost_to_raw(raw: Row, ours: Row) -> str:
    """The wording of evaluation.md section 12 (risk R-04)."""
    return (
        "On our small real test set, a language model reading raw transcripts predicted the "
        f"next move better than our move model ({round(raw.value * raw.n)} of {raw.n} against "
        f"{round(ours.value * ours.n)} of {ours.n}). We keep the move model for the checking "
        "path because it uses no language model: it cannot be prompt-injected, it costs no "
        "model tokens per check, and the same input gives the same answer. Those are design "
        "properties, not an accuracy win."
    )


def table(rows: Sequence[Row]) -> str:
    source = one_source(rows)
    calib = {r.condition.startswith(CALIB_PREFIX) for r in rows}
    if len(calib) > 1:
        raise ValueError("calibration and test rows never share a table")
    lines = [
        f"### Results: {CALIB_LABEL if True in calib else label(source)}",
        "",
        "| run_id | seed | condition | metric | value | n | 95% interval | source |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {r.run_id} | {r.seed} | {r.condition} | {r.metric} | {shown(r)} | {r.n} "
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
    sizes: dict[str, tuple[int, int]] = {}  # series -> (last round, its n)
    for r in rows:
        name, _, tag = r.metric.partition("@r")
        if name == metric and tag and ";family=" not in r.condition:
            key = f"{r.condition} seed {r.seed}" if len(seeds) > 1 else r.condition
            series.setdefault(key, []).append((int(tag), r.value, r.ci_low, r.ci_high))
            sizes[key] = max(sizes.get(key, (0, 0)), (int(tag), r.n))
    same = f", seed {min(seeds)}" if len(seeds) == 1 and MEAN_SEED not in seeds else ""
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
        legend = f"{name}{same}, n={sizes[name][1]}"
        parts.append(f'<text x="{_W - 320}" y="{36 + 14 * i}" fill="{colour}">{legend}</text>')
    if metric.startswith(_TRUTH_METRICS):
        parts.append(f'<text x="{_PAD}" y="{_H - 8}">Note: {TRUTH_NOTE}.</text>')
    return "\n".join([*parts, "</svg>"]) + "\n"


def write(rows: Sequence[Row], out_dir: Path) -> list[Path]:
    """Separate files per source: tables_<source>.md, <metric>_<source>.svg for per-seed
    lines and <metric>_mean_<source>.svg for the mean over seeds with its band."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    calib = [r for r in rows if r.condition.startswith(CALIB_PREFIX)]
    for source in sorted({r.source for r in calib}):
        path = out_dir / f"calib_split_{source}.md"
        path.write_text(table([r for r in calib if r.source == source]), encoding="utf-8")
        written.append(path)
    rows = [r for r in rows if not r.condition.startswith(CALIB_PREFIX)]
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
