"""I-6: agents coordinate only through Meko. No exception inside `agents/`.

The runner lives in `orchestrate/runner.py` (owner's decision).
"""

from tests.contracts._scan import closure, imports, module_name, py_files, rel, require


def test_no_agent_imports_another_agent():
    require("agents")
    offenders = []
    for path in py_files("agents"):
        own = module_name(path)
        # Direct imports catch modules not written yet; the closure catches detours.
        direct = imports(path)
        indirect = {n for n in closure(path) if n != "agents"}
        offenders += [
            f"{rel(path)} -> {name}"
            for name in sorted(direct | indirect)
            if (name == "agents" or name.startswith("agents."))
            and name != own
            and not name.startswith(own + ".")
        ]
    assert offenders == []


def test_agents_do_not_import_sim():
    require("agents")
    offenders = [
        f"{rel(path)} -> {name} (imported by {by})"
        for path in py_files("agents")
        for name, by in closure(path).items()
        if name == "sim" or name.startswith("sim.")
    ]
    assert offenders == []
