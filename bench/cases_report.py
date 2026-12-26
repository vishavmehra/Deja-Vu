"""Measures over evaluation items, and the printed tables. Nothing here trains a model."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

import numpy as np

from bench.metrics import bootstrap
from core import config

SYSTEMS = ("model", "table", "repeat", "frequent")
DISTRIBUTIONS = ("model", "table", "frequent")  # "repeat" is a ranking without probabilities
NAMES = {
    "model": "script model",
    "table": "first-order transition table, pooled",
    "repeat": "repeat the last move",
    "frequent": "most frequent move",
}


def data_line(cases: Sequence) -> str:
    whole = sum(c.fidelity == "verbatim" for c in cases)
    how = "reconstructed from public Indian news reports"
    if whole:
        how = (
            f"from public Indian news reports ({len(cases) - whole} reconstructed, "
            f"{whole} verbatim call transcript)"
        )
    return (
        f"{len(cases)} real cases {how}; move labels suggested by a model, not checked by a person"
    )


def position(index: int, length: int) -> str:
    """Where the predicted step sits; a short case's overlap counts as opening."""
    if index < config.BENCH_CASES_OPENING_STEPS:
        return "opening"
    return "ending" if index >= length - config.BENCH_CASES_ENDING_STEPS else "middle"


def share(items: Sequence, value: Callable) -> dict:
    """Mean of value per item, with a bootstrap interval over cases."""
    rows: dict[str, list] = {}
    for item in items:
        row = rows.setdefault(item.case_id, [0.0, 0])
        row[0] += value(item)
        row[1] += 1
    if not rows:
        return {"value": None, "low": None, "high": None, "items": 0, "cases": 0}
    pairs = [tuple(row) for row in rows.values()]
    point, low, high = bootstrap(pairs, random.Random(config.BENCH_CASES_SEED))
    return {"value": point, "low": low, "high": high, "items": len(items), "cases": len(rows)}


def rate(items: Sequence, system: str, k: int) -> dict:
    return share(items, lambda i: i.hit(system, k))


def difference(items: Sequence, first: str, second: str, k: int) -> dict:
    """Paired: both systems are scored on the same items of the same resampled cases."""
    return share(items, lambda i: i.hit(first, k) - i.hit(second, k))


def change(items: Sequence, k: int) -> dict:
    """Model top-k on all-high-confidence targets minus on all targets, over case resamples."""
    cells: dict[str, np.ndarray] = {}
    for i in items:
        row = cells.setdefault(i.case_id, np.zeros(4))
        row += (i.hit("model", k) * i.all_high, i.all_high, i.hit("model", k), 1)
    data = np.array(list(cells.values()))
    scored = sum(i.all_high for i in items)
    if not scored:
        return {"value": None, "low": None, "high": None, "items": 0, "cases": 0}
    rng = random.Random(config.BENCH_CASES_SEED)

    def moved(t: np.ndarray) -> float:
        return float(t[0] / t[1] - t[2] / t[3])

    reps = []
    for _ in range(config.BOOTSTRAP_SAMPLES):
        total = data[rng.choices(range(len(data)), k=len(data))].sum(axis=0)
        if total[1]:
            reps.append(moved(total))
    tail = (1 - config.CI_LEVEL) / 2
    low, high = np.quantile(reps, [tail, 1 - tail])
    return {
        "value": moved(data.sum(axis=0)),
        "low": float(low),
        "high": float(high),
        "items": scored,
        "cases": len(data),
    }


def table(items: Sequence) -> dict:
    """Top-1 and top-3 of every system and the paired model-minus-table differences."""
    out = {f"{s}_top{k}": rate(items, s, k) for s in SYSTEMS for k in (1, 3)}
    for k in (1, 3):
        out[f"model_minus_table_top{k}"] = difference(items, "model", "table", k)
    return out


def log_loss(item, system: str) -> float:
    """-log of the probability the system gives to "a move of the true next step"."""
    return -math.log(sum(item.dist[system].get(m, 0.0) for m in item.truth))


def rank_free(items: Sequence, given: Sequence) -> dict:
    """MRR and log loss; `given` are the same items with the true family supplied."""
    mrr = {s: share(items, lambda i, s=s: i.reciprocal(s)) for s in SYSTEMS}
    mrr["model, true family"] = share(given, lambda i: i.reciprocal("model"))
    mrr["model minus table"] = share(items, lambda i: i.reciprocal("model") - i.reciprocal("table"))
    scored = [i for i in items if i.dist["model"]]
    loss = {s: share(scored, lambda i, s=s: log_loss(i, s)) for s in DISTRIBUTIONS}
    loss["model, true family"] = share(
        [i for i in given if i.dist["model"]], lambda i: log_loss(i, "model")
    )
    loss["model minus table"] = share(scored, lambda i: log_loss(i, "model") - log_loss(i, "table"))
    return {"mrr": mrr, "log_loss": loss}


def verbatim(items: Sequence) -> dict:
    """Items whose predicted turn is verbatim speech. The unit is the call, not the item."""
    calls: dict[str, list] = {}
    for item in items:
        if item.verbatim:
            calls.setdefault(item.case_id, []).append(item)
    per_call = {
        cid: {"items": len(rows)}
        | {
            f"{s}_top{k}": sum(i.hit(s, k) for i in rows) / len(rows)
            for s in SYSTEMS
            for k in (1, 3)
        }
        for cid, rows in calls.items()
    }

    def pooled(ids: Sequence[str]) -> dict:
        out = {"calls": len(ids), "items": sum(per_call[c]["items"] for c in ids), "measures": {}}
        for s in SYSTEMS:
            for k in (1, 3):
                key = f"{s}_top{k}"
                if not ids:
                    continue
                cell = {"value": sum(per_call[c][key] for c in ids) / len(ids)}
                if len(ids) >= config.BENCH_CASES_MIN_CALLS:
                    pairs = [(per_call[c][key], 1) for c in ids]
                    _, low, high = bootstrap(pairs, random.Random(config.BENCH_CASES_SEED))
                    cell |= {"low": low, "high": high}
                out["measures"][key] = cell
        return out

    left = config.BENCH_CASES_WITHOUT_CALL
    return {
        "per_call": per_call,
        "with": pooled(list(per_call)),
        "without": pooled([c for c in per_call if c != left]),
        "without_call": left,
    }


def sensitivity(cases: Sequence, loo: Sequence, rerun: Callable) -> dict:
    """Headline again on less of the data. `rerun` evaluates a case list: a dropped case
    leaves training and test."""
    rows = {}
    for label, flag in (
        ("without thin records", "thin"),
        ("without romance-opening cases", "romance_opening"),
        ("without family-variant cases", "variant"),
        ("without second-hand records", "second_hand"),
    ):
        kept = [c for c in cases if flag not in c.flags]
        if len(kept) < len(cases):
            items = rerun(kept)
            rows[label] = {"cases": len(kept), **table(items)}
    stated = {
        (c.case_id, i): s for c in cases for i, s in enumerate(c.order_stated) if s is not None
    }
    if stated:
        items = [i for i in loo if stated.get((i.case_id, i.index))]
        rows["predicted step's order stated by the report"] = {
            "cases": len({i.case_id for i in items}),
            "steps with the flag": len(stated),
            "steps with stated order": sum(stated.values()),
            "items with the flag": sum((i.case_id, i.index) in stated for i in loo),
            **table(items),
        }
    high = [i for i in loo if i.all_high]
    rows["high-confidence labels only (predicted step)"] = {
        "cases": len({i.case_id for i in high}),
        **table(high),
    }
    return rows


def _cell(r: dict) -> str:
    if r["value"] is None:
        return "no items"
    return f"{r['value']:.3f} [{r['low']:.3f}, {r['high']:.3f}] n={r['items']}"


def _table(result: dict, title: str, header: Sequence[str], rows: Sequence[Sequence[str]]) -> list:
    """A titled table that names its data, so no table can travel without it."""
    return [
        "",
        f"## {title}",
        "",
        f"Data: {result['data']}. Real, not simulated.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + " --- |" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _headline(result: dict) -> list:
    t = result["leave_one_case_out"]
    rows = [[NAMES[s], _cell(t[f"{s}_top1"]), _cell(t[f"{s}_top3"])] for s in SYSTEMS]
    rows.append(
        [
            "script model minus table",
            _cell(t["model_minus_table_top1"]),
            _cell(t["model_minus_table_top3"]),
        ]
    )
    title = "Headline: shipped behaviour, leave one fold out (a case and any sharing its origin)"
    return _table(result, title, ("System", "top-1", "top-3"), rows)


def _ladder(result: dict) -> list:
    rows = [
        [
            name,
            _cell(r["model_top1"]),
            _cell(r["model_top3"]),
            _cell(r["model_minus_table_top1"]),
            _cell(r["model_minus_table_top3"]),
        ]
        for name, r in result["ladder"].items()
    ]
    title = "DIAGNOSIS ONLY (not the product): each row adds one change to the row above"
    header = ("Row", "model top-1", "model top-3", "minus table top-1", "minus table top-3")
    return _table(result, title, header, rows)


def _rank_free(result: dict) -> list:
    mrr, loss = result["rank_free"]["mrr"], result["rank_free"]["log_loss"]
    rows = [
        [NAMES.get(s, s), _cell(mrr[s]), _cell(loss[s]) if s in loss else "no probabilities"]
        for s in mrr
    ]
    title = "Equal terms: full 12-move ranking (mean reciprocal rank up, log loss down)"
    lines = _table(result, title, ("System", "MRR", "log loss"), rows)
    return lines + [
        "",
        "The model here is its probability row for the last move: no cut and no set rule, so "
        "this is not the shipped warning. Baseline log loss uses add-GLOBAL_ALPHA smoothing, "
        "a choice of this evaluation.",
    ]


def _family(result: dict) -> list:
    rows = [[k, _cell(v)] for k, v in result["family_naming"].items()]
    rows += [[f"after {n} steps", _cell(v)] for n, v in result["family_by_prefix"].items()]
    out = _table(result, "Claim 1: naming the family", ("Measure", "Share correct"), rows)
    given = [
        [name, _cell(r["model_top1"]), _cell(r["model_top3"])]
        for name, r in result["family_given"].items()
    ]
    title = "Claim 2: next move with the family given"
    return out + _table(result, title, ("Model", "top-1", "top-3"), given)


def _multi(result: dict) -> list:
    t = result["all_moves"]
    rows = [[NAMES[s], _cell(t[f"{s}_top1"]), _cell(t[f"{s}_top3"])] for s in SYSTEMS]
    rows.append(
        [
            "script model minus table",
            _cell(t["model_minus_table_top1"]),
            _cell(t["model_minus_table_top3"]),
        ]
    )
    title = "Separate row: training and prediction advance on all moves of a step"
    return _table(result, title, ("System", "top-1", "top-3"), rows)


def _verbatim(result: dict) -> list:
    v = result["verbatim"]
    header = ("Call", "items", *(f"{s} top-1 / top-3" for s in SYSTEMS))
    rows = [
        [cid, str(c["items"]), *(f"{c[f'{s}_top1']:.3f} / {c[f'{s}_top3']:.3f}" for s in SYSTEMS)]
        for cid, c in v["per_call"].items()
    ]
    for label, key in (("all calls", "with"), (f"without {v['without_call']}", "without")):
        group = v[key]
        cells = []
        for s in SYSTEMS:
            parts = []
            for k in (1, 3):
                m = group["measures"].get(f"{s}_top{k}")
                if m is None:
                    parts.append("no items")
                    continue
                ci = f" [{m['low']:.3f}, {m['high']:.3f}]" if "low" in m else ""
                parts.append(f"{m['value']:.3f}{ci}")
            cells.append(" / ".join(parts))
        note = "" if group["calls"] >= config.BENCH_CASES_MIN_CALLS else ", descriptive only"
        rows.append(
            [f"mean of {label} ({group['calls']} calls{note})", str(group["items"]), *cells]
        )
    title = "Verbatim speech only: items whose predicted turn is verbatim, unit = call"
    return _table(result, title, header, rows)


def _slices(result: dict) -> list:
    slices = {
        "grouped hold-out": result["grouped_hold_out"],
        "leave one publisher out": result["leave_one_publisher_out"],
        **{f"publisher: {n}": t for n, t in result["per_publisher"].items()},
        **{f"position: {n}": t for n, t in result["position"].items()},
        **{f"family: {n}": t for n, t in result["per_family"].items()},
        "high-confidence targets": result["high_confidence_targets"],
        "high-confidence minus all": result["high_minus_all"],
    }
    rows = [[s, m, _cell(r)] for s, t in slices.items() for m, r in t.items()]
    return _table(result, "Slices, shipped behaviour", ("Slice", "Measure", "Result"), rows)


def _sensitivity(result: dict) -> list:
    rows = [
        [name, str(r["cases"]), _cell(r["model_top1"]), _cell(r["model_top3"]),
         _cell(r["model_minus_table_top1"]), _cell(r["model_minus_table_top3"])]
        for name, r in result["sensitivity"].items()
    ]  # fmt: skip
    title = "Sensitivity: shipped behaviour on less of the data"
    header = ("Rows kept", "cases", "model top-1", "model top-3", "minus table top-1",
              "minus table top-3")  # fmt: skip
    return _table(result, title, header, rows)


def markdown(result: dict) -> str:
    families = ", ".join(f"{n} {f}" for f, n in result["families"].items())
    lines = [
        f"# Next-move prediction on {result['cases']} cases ({families}), {result['steps']} steps",
        "",
        f"Data: {result['data']}. Real, not simulated; never combined with simulator results.",
        f"Labels: {result['labels']}.",
        f"Left out (flagged for judging, no labels given): {result['left_out'] or 'none'}.",
        f"Value [95% bootstrap interval over cases] n = items. {result['items']} leave-one-out "
        f"items; the shipped model names {result['model_moves_named_per_item']:.2f} moves "
        "per item.",
        f"Held out together: {result['groups_larger_than_one']} ({result['groups']} groups).",
        f"Steps per move (counts only): {result['per_move_step_counts']}",
    ]
    for part in (_headline, _ladder, _rank_free, _family, _multi, _sensitivity, _verbatim, _slices):
        lines += part(result)
    return "\n".join(lines) + "\n"
