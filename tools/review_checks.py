"""Run the command sequences of docs/checklist.md before approving a diff.

Run: python -m tools.review_checks [--base main]
Each check prints PASS (nothing found) or REVIEW followed by what was found. Exit 1 if
any needs review. It only reads git; it changes nothing. Searches name their folders, so
sim/scripts and data/ are never searched (checklist 1.2). The secret searches print file
names only, never the matching line.

D-13 is narrower than the checklist's pattern, which also matches the ordinary word
"scripts": it looks for the sim/scripts path, however it is spelled, and for the simulator's
loader being used by code an agent can reach.

Not here: ruff and pytest (A-5), the items a person has to read, and F-2
(python -m tools.hash_manifest).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from tools.check_boundaries import TOOL_PATTERN

ROOT = Path(__file__).resolve().parents[1]
NO_SCRIPTS = ":!sim/scripts"
NO_LINT_CONFIG = ":!*/ruff.toml"  # the ban lists name what they ban
PROTECTED = (
    "core/replies.py", "core/taxonomy.py", "tests/contracts", "tests/golden",
    ".gitignore", "LICENSE",
)  # fmt: skip
PRIVATE = ("docs", "data", "scratch", "sim/scripts", ".env", "CLAUDE.md")
KEY_PATTERN = (
    r"mko_tkn_[A-Za-z0-9]|sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}"
)
# `sim/scripts`, `sim\\scripts`, `sim.scripts`, `"sim", "scripts"`, `"sim" / "scripts"`.
SCRIPTS_PATH = (
    r"""sim[./\\]+scripts|["']sim["'][[:space:]]*[,/+][[:space:]]*["']scripts"""
    r"|from sim import .*scripts"
)
SCRIPTS_LOADER = r"load_scripts|DEFAULT_SCRIPTS_DIR"
# Checklist command A-6, with its bare "skip" narrowed: it also matched `# fmt: skip` and
# any name holding "skipped".
_WEAKENING = re.compile(
    r"^-(?!--).*assert"
    r"|^\+(?!\+\+).*(pytest\.(mark\.)?(skip|skipif|xfail|importorskip)\b|unittest\.skip)"
)
MAX_LINES = 40  # printed per check; the rest is counted, never silently dropped


def _grep(pattern: str, *paths: str, flags: str = "-nE") -> list[str]:
    return ["grep", "--untracked", flags, pattern, "--", *paths, NO_SCRIPTS, NO_LINT_CONFIG]


def checks(base: str) -> list[tuple[str, list[str]]]:
    """(check id, git arguments). A check passes when the command prints nothing."""
    since = f"{base}...HEAD"
    seeded = "core tagger adapters agents bench sim".split()
    return [
        ("A-4 protected files, committed", ["diff", "--stat", since, "--", *PROTECTED]),
        ("A-4 protected files, working tree", ["status", "--short", "--", *PROTECTED]),
        ("B-4 config.py (never inside PROTECTED)", ["diff", since, "--", "core/config.py"]),
        ("A-6 removed asserts or new skips", ["diff", since, "--", "tests"]),
        ("A-6 deleted tests", ["diff", "--stat", "--diff-filter=D", since, "--", "tests"]),
        ("A-7 package manifests", ["diff", since, "--", "pyproject.toml", "web/package.json"]),
        ("A-8 global random", _grep(
            r"(^|[^._[:alnum:]])random\.(random|choice|choices|shuffle|sample|randint"
            r"|randrange|uniform|gauss|betavariate|seed)\(",
            *seeded, "adapters",
        )),
        ("A-8 numpy global random", _grep(
            r"np\.random\.(rand|randn|choice|shuffle|permutation|beta|seed)\b", *seeded,
        )),
        ("A-8 unseeded generator", _grep(
            r"from random import|default_rng\(\)|Random\(\)", *seeded,
        )),
        ("A-11 staged private files", [
            "diff", "--cached", "--name-only", "--diff-filter=d", "--",
            *PRIVATE, "*.md", ":!README.md",
        ]),
        ("B-1 core imports", _grep(
            r"^[[:space:]]*(import|from)[[:space:]]+(adapters|agents|tagger|sim|bench|api|os"
            r"|time|socket|subprocess|urllib|http|requests|httpx)\b",
            "core",
        )),
        ("B-1 core reads disk, clock or env", _grep(
            r"\bopen\(|datetime\.now|utcnow|date\.today|os\.environ", "core",
        )),
        ("C-8 second store", _grep(
            r"\b(mem0|cognee|mempalace|haystack|langchain|llama_index|chromadb|faiss"
            r"|supabase|sqlite3|redis|shelve|pickle)\b",
            "core", "tagger", "adapters", "agents", "api", "bench", "sim", flags="-niE",
        )),
        ("D-1 Meko names outside the adapter", _grep(
            TOOL_PATTERN, "core", "tagger", "agents", "api", "bench", "sim",
        )),
        ("D-2 provider SDK outside adapters/llm", _grep(
            r"^[[:space:]]*(import|from)[[:space:]]+(openai|google\.genai"
            r"|google\.generativeai)\b|from google import genai",
            "core", "tagger", "agents", "api", "bench", "sim", "adapters/meko",
        )),
        ("D-9 possible key (file names only)", _grep(
            KEY_PATTERN,
            "core", "tagger", "adapters", "agents", "api", "bench", "web", "tests",
            flags="-lE",
        )),
        ("D-11 promote() outside the verifier", [
            *_grep(r"\.promote\(", "agents", "api", "bench", "sim"), ":!agents/verifier.py",
        ]),
        ("D-13 hidden scripts path outside sim/", _grep(
            SCRIPTS_PATH,
            "core", "tagger", "agents", "agents_support", "orchestrate", "api", "bench",
            "adapters",
        )),
        # bench/ and orchestrate/ load scripts through the simulator by design.
        ("D-13 script loader reachable by agents", _grep(
            SCRIPTS_LOADER,
            "core", "tagger", "agents", "agents_support", "api", "adapters",
        )),
        # Split so this file does not match its own search.
        ("F-1 frozen split outside bench/", _grep(
            r"gold." r"{1,6}test", "core", "tagger", "adapters", "agents", "api", "sim", "tools",
        )),
        ("G-3 tracked Markdown", ["ls-files", "*.md", ":!README.md"]),
        ("G-4 tracked private paths", ["ls-files", "--", *PRIVATE]),
        ("G-5 private paths or Markdown in history", [
            "log", "--all", "--name-only", "--format=", "--", *PRIVATE, "*.md", ":!README.md",
        ]),
        ("G-6 possible key in history (commit and file names only)", [
            "log", "--all", "--name-only", "--format=%h", "-G", KEY_PATTERN,
        ]),
    ]  # fmt: skip


def weakened(diff: str) -> str:
    """The removed asserts and added skips of a diff, each with its file."""
    found, name = [], "?"
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            name = line.rpartition(" b/")[2]
        elif _WEAKENING.search(line):
            found.append(f"{name}: {line}")
    return "\n".join(found)


def shown(found: str) -> list[str]:
    lines = found.splitlines()
    if len(lines) <= MAX_LINES:
        return lines
    return [*lines[:MAX_LINES], f"... {len(lines) - MAX_LINES} more lines not shown"]


def run(git_args: list[str], root: Path = ROOT) -> str:
    """The command's output; empty when nothing was found."""
    done = subprocess.run(
        ["git", "-c", "core.quotepath=off", *git_args],
        cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )  # fmt: skip
    # `git grep` exits 1 for "no match"; anything above that is a failed check, not a pass.
    if done.returncode > (1 if git_args[0] == "grep" else 0):
        return f"git failed: {done.stderr.strip()}"
    return done.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the docs/checklist.md commands.")
    parser.add_argument("--base", default="main", help="branch the diff is compared with")
    base = parser.parse_args(argv).base
    review = 0
    for name, git_args in checks(base):
        found = run(git_args)
        if name.startswith("A-6 removed") and not found.startswith("git failed"):
            found = weakened(found)
        review += bool(found)
        print(f"{'REVIEW' if found else 'PASS  '} {name}")
        if found:
            print("\n".join(f"    {line}" for line in shown(found)))
    print(f"{review} to review")
    return 1 if review else 0


if __name__ == "__main__":
    sys.exit(main())
