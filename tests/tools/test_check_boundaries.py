"""Each wall is broken once in a throwaway tree."""

from pathlib import Path

import pytest

from tools.check_boundaries import violations


def _tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("path", "source", "rule"),
    [
        ("agents/a.py", "from agents import b\n", "I-6"),
        ("agents/a.py", "from agents.b import thing\n", "I-6"),
        ("agents/a.py", "import mcp\n", "MEKO"),
        ("bench/a.py", "from adapters.meko.client import X\n", "MEKO"),
        ("orchestrate/a.py", "TOOL = 'memory_add'\n", "MEKO"),
        ("agents/a.py", "client.memory_promote(1)\n", "MEKO"),
        ("sim/a.py", "import openai\n", "LLM-SDK"),
        ("core/a.py", "import httpx\n", "CORE"),
        ("core/a.py", "from tagger import model\n", "CORE"),
        ("agents/checker.py", "from adapters.llm import base\n", "I-1"),
        ("api/main.py", "def f():\n    import adapters.llm.base\n", "I-1"),
    ],
)
def test_broken_wall_is_reported(tmp_path: Path, path: str, source: str, rule: str) -> None:
    found = violations(_tree(tmp_path, {path: source}))
    assert [line.split()[0] for line in found] == [rule]


def test_llm_reached_through_another_module(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "agents/checker.py": "from core import helper\n",
            "core/helper.py": "from adapters.llm import base\n",
        },
    )
    assert any(line.startswith("I-1 agents/checker.py") for line in violations(root))


def test_allowed_imports_and_hidden_scripts(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "core/a.py": '"""memory_add in a docstring is fine."""\nimport math\nimport numpy\n',
            "agents/a.py": "from adapters.meko.store import Store\ndatapack_id = 1\n",
            "adapters/meko/client.py": "import mcp\nTOOL = 'memory_add'\n",
            "adapters/llm/base.py": "import openai\n",
            "sim/scripts/hidden.py": "this is not python (",  # must not be opened
        },
    )
    assert violations(root) == []


@pytest.mark.parametrize(
    "name",
    [
        "memory_get_all",
        "conversation_get",
        "conversation_update",
        "selflearning_status",
        "selflearning_query_log",
        "selflearning_shortfalls",
        "selflearning_verify",
        "knowledgebase_document_status",
    ],
)
def test_every_adapter_tool_name_is_guarded(tmp_path: Path, name: str) -> None:
    root = _tree(tmp_path, {"orchestrate/a.py": f"TOOL = '{name}'\n"})
    assert violations(root) == [f"MEKO orchestrate/a.py:1: names {name}"]
