"""I-1: no language model is reachable from the checking path (docs/constraints.md section 3)."""

import ast

import pytest

from tests.contracts._scan import PROVIDER_SDKS, dotted, py_files, reaches, rel, require, tree

BANNED = ("adapters.llm", *PROVIDER_SDKS)


def _check_route_modules() -> list:
    """api/ modules that declare a POST route on `/check`."""
    found = []
    for path in py_files("api"):
        prefixed = any(
            isinstance(n, ast.keyword)
            and n.arg == "prefix"
            and isinstance(n.value, ast.Constant)
            and n.value.value == "/check"
            for n in ast.walk(tree(path))
        )
        for node in ast.walk(tree(path)):
            if not (isinstance(node, ast.Call) and node.args):
                continue
            if dotted(node.func).rsplit(".", 1)[-1] not in {"post", "api_route", "add_api_route"}:
                continue
            route = node.args[0]
            if isinstance(route, ast.Constant) and (
                route.value == "/check" or (prefixed and route.value in {"", "/"})
            ):
                found.append(path)
                break
    return found


def test_core_reaches_no_model():
    require("core")
    assert [hit for path in py_files("core") for hit in reaches(path, BANNED)] == []


def test_checker_reaches_no_model():
    assert reaches(require("agents/checker.py"), BANNED) == []


def test_check_route_reaches_no_model():
    modules = _check_route_modules()
    if not modules:
        require("api/main.py")
        pytest.fail(f"no POST /check route found in {[rel(p) for p in py_files('api')]}")
    assert [hit for path in modules for hit in reaches(path, BANNED)] == []
