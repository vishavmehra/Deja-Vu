"""I-5: `POST /check` answers with `reply` and `check_id` only. Static, so no server or keys."""

import ast

from tests.contracts._scan import dotted, py_files, rel, require, tree
from tests.contracts.test_checker_no_llm import _check_route_modules


def _classes() -> dict[str, tuple[str, ast.ClassDef]]:
    return {
        node.name: (rel(path), node)
        for path in py_files("core", "agents", "adapters", "api")
        for node in ast.walk(tree(path))
        if isinstance(node, ast.ClassDef)
    }


def _fields(name: str, classes: dict) -> set[str]:
    if name not in classes:
        return set()
    node = classes[name][1]
    found = {
        s.target.id
        for s in node.body
        if isinstance(s, ast.AnnAssign)
        and isinstance(s.target, ast.Name)
        and s.target.id != "model_config"
        and "ClassVar" not in ast.unparse(s.annotation)
    }
    for base in node.bases:
        found |= _fields(dotted(base).rsplit(".", 1)[-1], classes)
    return found


def _response_model(path) -> str | None:
    """Name of the response model on the POST /check handler."""
    for node in ast.walk(tree(path)):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for deco in node.decorator_list:
            if not (isinstance(deco, ast.Call) and dotted(deco.func).endswith(".post")):
                continue
            route = deco.args[0] if deco.args else None
            if not (isinstance(route, ast.Constant) and route.value in {"/check", "/", ""}):
                continue
            for keyword in deco.keywords:
                if keyword.arg == "response_model":
                    return dotted(keyword.value).rsplit(".", 1)[-1]
            if node.returns is not None:
                return dotted(node.returns).rsplit(".", 1)[-1]
    return None


def test_check_response_model_is_reply_and_check_id_only():
    require("api/main.py")
    modules = _check_route_modules()
    assert modules, "no POST /check route found in api/"
    classes = _classes()
    for path in modules:
        model = _response_model(path)
        assert model, f"{rel(path)}: POST /check declares no response model"
        assert _fields(model, classes) == {"reply", "check_id"}, f"response model {model}"
        source = ast.unparse(classes[model][1])
        assert "allow" not in source, f"{model} must not allow extra fields"
