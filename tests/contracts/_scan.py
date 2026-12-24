"""Static-scan helpers for the contract tests. Reads source text; imports no project code.

`sim/scripts/` and `data/` are never listed, resolved or read (docs/constraints.md section 1).
"""

import ast
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = (
    "core",
    "tagger",
    "adapters",
    "agents",
    "agents_support",
    "orchestrate",
    "sim",
    "bench",
    "api",
    "tools",
)
PROVIDER_SDKS = (
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "cohere",
    "mistralai",
    "groq",
    "litellm",
    "together",
    "ollama",
    "replicate",
    "llama_api_client",
)
_SKIP_DIRS = {"__pycache__", "node_modules", ".venv"}


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _hidden(path: Path) -> bool:
    parts = path.relative_to(ROOT).parts
    return parts[:2] == ("sim", "scripts") or parts[0] == "data" or bool(_SKIP_DIRS & set(parts))


def py_files(*folders: str) -> list[Path]:
    found: list[Path] = []
    for folder in folders:
        found += [p for p in (ROOT / folder).rglob("*.py") if not _hidden(p)]
    return sorted(found)


def require(path: str) -> Path:
    """Return the repo path, or skip the test naming what is missing."""
    target = ROOT / path
    if target.is_dir():
        # A bare package marker would let a scan pass while checking nothing.
        if all(p.name == "__init__.py" for p in py_files(path)):
            pytest.skip(f"{path}/ has no modules yet (only __init__.py)")
    elif not target.is_file():
        pytest.skip(f"{path} does not exist yet")
    return target


@cache
def tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def module_path(name: str) -> Path | None:
    base = ROOT.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file() and not _hidden(candidate):
            return candidate
    return None


def imports(path: Path) -> set[str]:
    """Absolute names a file imports. `from a import b` yields both `a` and `a.b`."""
    package = list(path.relative_to(ROOT).parts[:-1])
    found: set[str] = set()
    for node in ast.walk(tree(path)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            if module:
                found.add(module)
                found.update(f"{module}.{a.name}" for a in node.names if a.name != "*")
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            first = node.args[0]
            if called in {"import_module", "__import__"} and isinstance(first, ast.Constant):
                found.add(str(first.value))
    return found


def closure(path: Path) -> dict[str, str]:
    """Every module reachable from `path` through repo modules, mapped to who imported it."""
    reached: dict[str, str] = {}
    queue, seen = [path], {path}
    while queue:
        current = queue.pop()
        for name in imports(current):
            reached.setdefault(name, rel(current))
            parts = name.split(".")
            # Importing a.b.c also runs a/__init__ and a/b/__init__.
            for end in range(1, len(parts) + 1):
                target = module_path(".".join(parts[:end]))
                if target and target not in seen:
                    seen.add(target)
                    queue.append(target)
    return reached


def under(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def reaches(path: Path, banned: tuple[str, ...]) -> list[str]:
    hits = [
        f"{name} (imported by {by})" for name, by in closure(path).items() if under(name, banned)
    ]
    return sorted(f"{rel(path)} -> {hit}" for hit in hits)


def strings(path: Path) -> list[tuple[int, str, ast.Constant]]:
    """String literals, including f-string parts, excluding docstrings and bare strings."""
    bare = {
        id(node.value)
        for node in ast.walk(tree(path))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [
        (node.lineno, node.value, node)
        for node in ast.walk(tree(path))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in bare
    ]


def dotted(node: ast.AST) -> str:
    """`a.b.c` for a Name/Attribute chain, else an empty string."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    return ".".join([node.id, *reversed(parts)])
