"""The layer table of docs/technical-doc.md section 1.2."""

import ast
import re
import sys

import pytest

from tests.contracts._scan import (
    PACKAGES,
    PROVIDER_SDKS,
    ROOT,
    imports,
    py_files,
    reaches,
    rel,
    require,
    strings,
    tree,
    under,
)

MCP_CLIENTS = ("mcp", "fastmcp", "mcp_use")
TOOL_NAMES = (
    "context_search", "memory_add", "memory_search", "memory_get_by_id", "memory_promote",
    "conversation_create", "conversation_add_message", "conversation_list", "artifact_put",
    "artifact_get", "knowledgebase_upload_document", "knowledgebase_search",
    "memory_get_all", "conversation_get", "conversation_update", "knowledgebase_document_status",
    "selflearning_status", "selflearning_query_log", "selflearning_shortfalls",
    "selflearning_verify",
)  # fmt: skip
# Same pattern as docs/checklist.md command D-1.
TOOL_TEXT = re.compile(rf"\b({'|'.join(TOOL_NAMES)}|datapack_[a-z]+)\b|mcp\.mekodata\.ai")
API_ALLOWED = (
    "api", "agents.checker", "adapters.meko", "core.types", "core.config", "core.replies",
    "core.taxonomy",
)  # fmt: skip
REPO_ROOTS = (*PACKAGES, "web")


def _outside(folder: str) -> list:
    paths = py_files(*PACKAGES)
    if not paths:
        pytest.skip("no package source exists yet")
    return [p for p in paths if not rel(p).startswith(folder)]


def test_only_meko_adapter_imports_an_mcp_client():
    assert [
        f"{rel(p)} -> {n}"
        for p in _outside("adapters/meko/")
        for n in imports(p)
        if under(n, MCP_CLIENTS)
    ] == []


def test_only_meko_adapter_names_meko_tools():
    offenders = []
    for path in _outside("adapters/meko/"):
        offenders += [
            f"{rel(path)}:{line}: {text!r}"
            for line, text, _ in strings(path)
            if TOOL_TEXT.search(text)
        ]
        for node in ast.walk(tree(path)):
            name = getattr(node, "attr", None) or getattr(node, "id", None)
            if name in TOOL_NAMES:
                offenders.append(f"{rel(path)}:{node.lineno}: {name}")
    for path in (ROOT / "web" / "src").rglob("*.ts*"):
        if TOOL_TEXT.search(path.read_text(encoding="utf-8")):
            offenders.append(rel(path))
    assert offenders == []


def test_only_llm_adapter_imports_a_provider_sdk():
    assert [
        f"{rel(p)} -> {n}"
        for p in _outside("adapters/llm/")
        for n in imports(p)
        if under(n, PROVIDER_SDKS)
    ] == []


def test_tagger_reaches_no_agent_or_adapter():
    require("tagger")
    assert [h for p in py_files("tagger") for h in reaches(p, ("agents", "adapters"))] == []


def test_agents_support_imports_only_stdlib_and_core():
    require("agents_support")
    allowed = sys.stdlib_module_names | {"core", "agents_support"}
    assert [
        f"{rel(p)} -> {n}"
        for p in py_files("agents_support")
        for n in imports(p)
        if n.split(".")[0] not in allowed
    ] == []


def test_orchestrate_imports_only_its_layers_and_names_no_tool_or_provider():
    require("orchestrate")
    layers = ("orchestrate", "agents", "sim", "adapters", "core")
    offenders = []
    for path in py_files("orchestrate"):
        offenders += [
            f"{rel(path)} -> {n}"
            for n in imports(path)
            if under(n, PROVIDER_SDKS) or (under(n, REPO_ROOTS) and not under(n, layers))
        ]
        offenders += [
            f"{rel(path)}:{line}: {text!r}"
            for line, text, _ in strings(path)
            if TOOL_TEXT.search(text)
        ]
        offenders += [
            f"{rel(path)}:{node.lineno}: {name}"
            for node in ast.walk(tree(path))
            if (name := getattr(node, "attr", None) or getattr(node, "id", None)) in TOOL_NAMES
        ]
    assert offenders == []


def test_api_imports_only_checker_and_store():
    require("api")
    offenders = []
    for path in py_files("api"):
        names = imports(path)
        for name in sorted(names):
            if not under(name, REPO_ROOTS) or under(name, API_ALLOWED):
                continue
            # `from agents import checker` also yields the bare package name.
            if any(n.startswith(name + ".") and under(n, API_ALLOWED) for n in names):
                continue
            # `from agents.checker import check` style names are covered by the parent.
            offenders.append(f"{rel(path)} -> {name}")
    assert offenders == []


def test_web_imports_nothing_outside_web():
    web = ROOT / "web"
    sources = [p for p in (web / "src").rglob("*") if p.suffix in {".ts", ".tsx", ".js", ".jsx"}]
    if not sources:
        pytest.skip("web/src/ does not exist yet")
    offenders = []
    for path in sources:
        for spec in re.findall(
            r"""(?:from|import\()\s*['"](\.[^'"]*)['"]""", path.read_text(encoding="utf-8")
        ):
            if not (path.parent / spec).resolve().is_relative_to(web):
                offenders.append(f"{rel(path)} -> {spec}")
    assert offenders == []
