"""I-7: `core/` reads no clock, network, environment or disk.

An allow-list, so a new impure module is refused without anyone having to name it.
"""

import ast

from tests.contracts._scan import dotted, py_files, rel, require, tree, under

ALLOWED = (
    "__future__", "abc", "array", "bisect", "collections", "contextlib", "copy", "core",
    "dataclasses", "datetime", "decimal", "difflib", "enum", "fractions", "functools",
    "hashlib", "heapq", "hmac", "ipaddress", "itertools", "json", "math", "numbers", "numpy",
    "operator", "random", "re", "statistics", "string", "textwrap", "types", "typing",
    "unicodedata",
)  # fmt: skip
BANNED_CALLS = {"open", "input", "eval", "exec", "__import__"}
BANNED_METHODS = {
    "now", "utcnow", "today", "open", "read_text", "read_bytes", "write_text", "write_bytes",
    "loadtxt", "genfromtxt", "fromfile", "tofile", "savez", "savetxt", "memmap",
    "import_module",
}  # fmt: skip
BANNED_NUMPY_IO = {"np.load", "np.save", "numpy.load", "numpy.save"}


def test_core_imports_only_pure_modules():
    require("core")
    offenders = []
    for path in py_files("core"):
        for node in ast.walk(tree(path)):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            else:
                continue
            offenders += [f"{rel(path)}:{node.lineno}: {n}" for n in names if not under(n, ALLOWED)]
    assert offenders == []


def test_core_makes_no_impure_call():
    require("core")
    offenders = []
    for path in py_files("core"):
        for node in ast.walk(tree(path)):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            bad = (
                (isinstance(func, ast.Name) and func.id in BANNED_CALLS)
                or (isinstance(func, ast.Attribute) and func.attr in BANNED_METHODS)
                or dotted(func) in BANNED_NUMPY_IO
            )
            if bad:
                offenders.append(f"{rel(path)}:{node.lineno}: {ast.unparse(func)}")
    assert offenders == []
