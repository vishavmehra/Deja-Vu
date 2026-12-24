"""I-12: every random choice goes through a passed-in, seeded generator."""

import ast

import pytest

from tests.contracts._scan import PACKAGES, dotted, py_files, rel, tree

NUMPY_SEEDABLE = {"default_rng", "Generator", "SeedSequence", "PCG64", "RandomState"}


def _offences(path) -> list[str]:
    module = tree(path)
    random_names, numpy_names, numpy_random, constructors = set(), set(), set(), set()
    found = []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "random":
                    random_names.add(alias.asname or "random")
                elif alias.name == "numpy":
                    numpy_names.add(alias.asname or "numpy")
                elif alias.name == "numpy.random":
                    if alias.asname:
                        numpy_random.add(alias.asname)
                    else:
                        numpy_names.add("numpy")
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module == "random":
                    if alias.name == "Random":
                        constructors.add(local)
                    else:
                        found.append(f"{node.lineno}: from random import {alias.name}")
                elif node.module == "numpy" and alias.name == "random":
                    numpy_random.add(local)
                elif node.module == "numpy.random":
                    if alias.name in NUMPY_SEEDABLE:
                        constructors.add(local)
                    else:
                        found.append(f"{node.lineno}: from numpy.random import {alias.name}")
    numpy_random |= {f"{n}.random" for n in numpy_names}

    for node in ast.walk(module):
        if isinstance(node, ast.Attribute):
            base = dotted(node.value)
            if base in random_names and node.attr != "Random":
                found.append(f"{node.lineno}: {base}.{node.attr}")
            elif base in numpy_random and node.attr not in NUMPY_SEEDABLE:
                found.append(f"{node.lineno}: {base}.{node.attr}")
        elif isinstance(node, ast.Call) and not node.args and not node.keywords:
            name = dotted(node.func)
            base, _, last = name.rpartition(".")
            unseeded = (
                name in constructors
                or (base in random_names and last == "Random")
                or (base in numpy_random and last in NUMPY_SEEDABLE)
            )
            if unseeded:
                found.append(f"{node.lineno}: unseeded {name}()")
    return [f"{rel(path)}:{item}" for item in found]


def test_no_module_level_randomness():
    paths = py_files(*PACKAGES)
    if not paths:
        pytest.skip("no package source exists yet")
    assert [o for path in paths for o in _offences(path)] == []
