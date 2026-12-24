"""I-8: every benchmark row carries `source`, and no report mixes real with simulated.

Static: a row type is a class with `metric` and `value` fields. A report function that
aggregates must itself, or through a local helper, look at `source`.
"""

import ast

import pytest

from tests.contracts._scan import ROOT, dotted, py_files, rel, require, tree

AGGREGATORS = {
    "sum", "mean", "fmean", "median", "average", "stdev", "pstdev", "quantile", "percentile",
    "nanmean", "std", "groupby", "Counter", "len", "max", "min",
}  # fmt: skip
SOURCES = {"real", "simulated"}


def _row_classes() -> list[tuple[str, ast.ClassDef]]:
    found = []
    for path in py_files("bench", "core"):
        for node in ast.walk(tree(path)):
            if not isinstance(node, ast.ClassDef):
                continue
            names = {
                s.target.id
                for s in node.body
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            }
            if {"metric", "value"} <= names:
                found.append((rel(path), node))
    return found


def _literal_values(annotation: ast.expr) -> set[str]:
    """Values of `Literal[...]`, following a module-level alias such as `Source`."""
    name = dotted(annotation).rsplit(".", 1)[-1]
    if name:
        for path in py_files("bench", "core"):
            for node in tree(path).body:
                if isinstance(node, ast.Assign) and dotted(node.targets[0]) == name:
                    annotation = node.value
    if isinstance(annotation, ast.Subscript) and dotted(annotation.value).endswith("Literal"):
        return {n.value for n in ast.walk(annotation.slice) if isinstance(n, ast.Constant)}
    return set()


def test_row_type_requires_real_or_simulated_source():
    require("bench")
    rows = _row_classes()
    if not rows:
        if not ((ROOT / "bench/report.py").is_file() or (ROOT / "bench/run.py").is_file()):
            pytest.skip("bench/report.py and bench/run.py do not exist yet")
        pytest.fail("no benchmark row type (class with `metric` and `value`) in bench/ or core/")
    for where, node in rows:
        fields = {
            s.target.id: s
            for s in node.body
            if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
        }
        assert "source" in fields, f"{where}: {node.name} has no `source`"
        assert fields["source"].value is None, f"{where}: {node.name}.source must have no default"
        values = _literal_values(fields["source"].annotation)
        assert values == SOURCES, f"{where}: {node.name}.source is not Literal of {SOURCES}"


def test_no_report_function_aggregates_across_sources():
    path = require("bench/report.py")
    functions = {
        n.name: n
        for n in ast.walk(tree(path))
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }

    def calls(node) -> set[str]:
        return {
            dotted(c.func).rsplit(".", 1)[-1] for c in ast.walk(node) if isinstance(c, ast.Call)
        }

    def reachable(name: str, seen: set[str]) -> list:
        if name in seen or name not in functions:
            return []
        seen.add(name)
        node = functions[name]
        return [node] + [n for c in calls(node) for n in reachable(c, seen)]

    # A nested helper is not a report entry point; its body is scanned as part of its parent.
    nested = {
        inner.name
        for outer in functions.values()
        for inner in ast.walk(outer)
        if inner is not outer and isinstance(inner, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    offenders = []
    for name in functions:
        if name.startswith("_") or name in nested:
            continue
        nodes = reachable(name, set())
        aggregates = any(calls(n) & AGGREGATORS for n in nodes)
        looks = any(
            (isinstance(x, ast.Attribute) and x.attr == "source")
            or (isinstance(x, ast.Constant) and x.value == "source")
            for n in nodes
            for x in ast.walk(n)
        )
        if aggregates and not looks:
            offenders.append(name)
    assert offenders == [], "aggregating report functions that never look at `source`"
