"""Check the layer walls of docs/constraints.md sections 2 and 3 by reading source.

Run: python -m tools.check_boundaries
Imports no project code. `sim/scripts/` and `data/` are never opened. The contract tests
in tests/contracts/ remain the authority; this is the same walls as one command.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "core", "tagger", "adapters", "agents", "agents_support",
    "orchestrate", "sim", "bench", "api", "tools",
)  # fmt: skip
PROVIDER_SDKS = (
    "openai", "anthropic", "google.genai", "google.generativeai", "cohere", "mistralai",
    "groq", "litellm", "together", "ollama", "replicate", "llama_api_client",
)  # fmt: skip
MEKO_CLIENTS = (
    "mcp", "fastmcp", "mcp_use",
    "adapters.meko.client", "adapters.meko._transport",
)  # fmt: skip
CORE_ALLOWED = sys.stdlib_module_names | {"core", "numpy"}
# Grouped so this source file does not itself match the tool-name searches.
TOOL_PATTERN = (
    r"\b(context_(search)|memory_(add|search|get_by_id|get_all|promote)"
    r"|conversation_(create|add_message|list|get|update)|artifact_(put|get)"
    r"|knowledgebase_(upload_document|document_status|search)"
    r"|selflearning_(status|query_log|shortfalls|verify)|datapack_[a-z]+)\b|mcp\.mekodata\.ai"
)
_TOOL_TEXT = re.compile(TOOL_PATTERN)
_SKIP = {"__pycache__", "node_modules", ".venv"}


def _py_files(root: Path, folder: str) -> list[Path]:
    found: list[Path] = []
    for here, dirs, files in os.walk(root / folder):
        relative = Path(here).relative_to(root).parts
        dirs[:] = [d for d in dirs if d not in _SKIP and (*relative, d)[:2] != ("sim", "scripts")]
        found += [Path(here) / f for f in files if f.endswith(".py")]
    return sorted(found)


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def _imports(root: Path, path: Path, tree: ast.Module) -> set[str]:
    """Absolute module names a file imports. `from a import b` yields `a` and `a.b`."""
    package = list(path.relative_to(root).parts[:-1])
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            if module:
                found.add(module)
                found.update(f"{module}.{a.name}" for a in node.names if a.name != "*")
        elif isinstance(node, ast.Call) and node.args:
            called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            first = node.args[0]
            if called in ("import_module", "__import__") and isinstance(first, ast.Constant):
                found.add(str(first.value))
    return found


def _under(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _module_path(root: Path, name: str) -> Path | None:
    base = root.joinpath(*name.split("."))
    if name.startswith("sim.scripts"):
        return None
    return next((c for c in (base.with_suffix(".py"), base / "__init__.py") if c.is_file()), None)


def _reaches_llm(root: Path, start: Path) -> str | None:
    """The file through which `start` imports adapters.llm, directly or indirectly."""
    queue, seen = [start], {start}
    while queue:
        current = queue.pop()
        for name in _imports(root, current, _parse(current)):
            if _under(name, ("adapters.llm",)):
                return current.relative_to(root).as_posix()
            parts = name.split(".")
            for end in range(1, len(parts) + 1):
                target = _module_path(root, ".".join(parts[:end]))
                if target and target not in seen:
                    seen.add(target)
                    queue.append(target)
    return None


def _tool_names(tree: ast.Module) -> list[tuple[int, str]]:
    """Meko tool names in string literals (not docstrings) or used as identifiers."""
    bare = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in bare:
            if match := _TOOL_TEXT.search(node.value):
                hits.append((node.lineno, match.group()))
        else:
            name = getattr(node, "attr", None) or getattr(node, "id", None)
            # datapack_* as an identifier is an ordinary variable name, not a tool call.
            if name and not name.startswith("datapack_") and _TOOL_TEXT.fullmatch(name):
                hits.append((node.lineno, name))
    return hits


def violations(root: Path = ROOT) -> list[str]:
    """One line per broken wall; empty when all hold."""
    out: list[str] = []
    for folder in PACKAGES:
        for path in _py_files(root, folder):
            rel = path.relative_to(root).as_posix()
            tree = _parse(path)
            names = _imports(root, path, tree)
            if folder == "agents":
                own = "agents." + path.stem
                out += [
                    f"I-6 {rel}: imports agent {n}"
                    for n in sorted(names)
                    # `agents.x.thing` is reported once, as `agents.x`.
                    if n.startswith("agents.") and n.count(".") == 1 and n != own
                ]
            if not rel.startswith("adapters/meko/"):
                out += [
                    f"MEKO {rel}: imports {n}"
                    for n in sorted(names)
                    # `from client import X` also yields `client.X`: report the module once.
                    if _under(n, MEKO_CLIENTS) and not _under(n.rpartition(".")[0], MEKO_CLIENTS)
                ]
                out += [f"MEKO {rel}:{line}: names {name}" for line, name in _tool_names(tree)]
            if not rel.startswith("adapters/llm/"):
                out += [
                    f"LLM-SDK {rel}: imports {n}" for n in sorted(names) if _under(n, PROVIDER_SDKS)
                ]
            if folder == "core":
                extra = sorted({n.split(".")[0] for n in names} - CORE_ALLOWED)
                out += [f"CORE {rel}: imports {n}" for n in extra]
            if folder == "api" or rel == "agents/checker.py":
                if through := _reaches_llm(root, path):
                    out.append(f"I-1 {rel}: reaches adapters.llm (imported in {through})")
    return out


def main() -> int:
    found = violations()
    print("\n".join(found) if found else "boundaries: no violations")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
