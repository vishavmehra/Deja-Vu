"""I-14: the in-memory Meko stand-in cannot be constructed outside pytest."""

import importlib
import inspect

import pytest

from tests.contracts._scan import require


def _fake_classes() -> list[type]:
    require("adapters/meko/fake.py")
    module = importlib.import_module("adapters.meko.fake")
    found = [
        obj
        for name, obj in vars(module).items()
        if inspect.isclass(obj)
        and obj.__module__ == module.__name__
        and not name.startswith("_")
        and any(word in name for word in ("Fake", "Store", "Client"))
    ]
    assert found, "no Fake/Store/Client class in adapters/meko/fake.py"
    return found


def _build(cls: type):
    """Construct with None for every required parameter."""
    required = {
        p.name: None
        for p in inspect.signature(cls).parameters.values()
        if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    return cls(**required)


def test_fake_builds_under_pytest_and_refuses_outside(monkeypatch):
    classes = _fake_classes()
    for cls in classes:
        _build(cls)  # control: a failure below is then the guard, not a bad signature
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    for cls in classes:
        with pytest.raises(Exception, match=r"(?i)pytest|fake|test"):
            _build(cls)
