"""I-13: stored records carry `schema_version`; a newer one is refused (technical-doc 3.4)."""

import dataclasses
import importlib
from typing import Literal, get_args, get_origin, get_type_hints

from tests.contracts._scan import require

# Never stored alone: Turn lives inside a Session; EntityHit is in memory only, before hashing.
NOT_STORED = {"Turn", "EntityHit"}
REQUIRED = {"Session", "Observation", "Entity", "Verdict"}


def _types():
    require("core/types.py")
    return importlib.import_module("core.types")


def _stored(module) -> list[type]:
    return [
        obj
        for name, obj in vars(module).items()
        if isinstance(obj, type)
        and dataclasses.is_dataclass(obj)
        and obj.__module__ == module.__name__
        and name not in NOT_STORED
    ]


def _dummy(hint):
    if get_origin(hint) is Literal:
        return get_args(hint)[0]
    if type(None) in get_args(hint):
        return None
    kind = get_origin(hint) or hint
    return {str: "x", int: 1, float: 0.5, bool: False, list: [], dict: {}, tuple: ()}[kind]


def test_every_stored_record_has_schema_version():
    stored = _stored(_types())
    assert REQUIRED <= {c.__name__ for c in stored}
    missing = [
        c.__name__
        for c in stored
        if "schema_version" not in {f.name for f in dataclasses.fields(c)}
    ]
    assert missing == []


def test_newer_schema_version_is_refused():
    module = _types()
    accepted = []
    for cls in _stored(module):
        hints = get_type_hints(cls)
        data = {f.name: _dummy(hints[f.name]) for f in dataclasses.fields(cls)}
        module.from_dict(cls, dict(data))  # control: the current version reads
        data["schema_version"] = 99
        try:
            module.from_dict(cls, data)
        except Exception as error:  # any refusal counts, if it is about the version
            assert "schema" in f"{type(error).__name__} {error}".lower(), repr(error)
        else:
            accepted.append(cls.__name__)
    assert accepted == []
