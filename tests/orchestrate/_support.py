"""Toy scripts and a one-call runner shared by the runner tests."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from adapters.meko.fake import FakeStore
from orchestrate import runner

NOW = "2026-12-24T10:00:00+00:00"
LINES = {
    "authority": "I am calling from the department.",
    "threat": "A case will be filed today.",
}


class Tagger:
    def tag_many(self, texts: Sequence[str]) -> list[dict[str, float]]:
        return [{"mv_threat" if "case" in t else "mv_authority": 0.9} for t in texts]


def write_scripts(tmp_path: Path) -> Path:
    stages = [
        {
            "intent": name,
            "sample_lines": [line],
            "branches": [{"if_the_person": "replies", "go_to": go_to}],
        }
        for (name, line), go_to in zip(LINES.items(), (2, "END"), strict=True)
    ]
    for name in ("digital_arrest", "digital_arrest_2"):
        (tmp_path / f"{name}.json").write_text(json.dumps(stages), encoding="utf-8")
    return tmp_path


def run(store: FakeStore, scripts: Path, **kwargs: Any) -> list[dict[str, Any]]:
    options = {
        "rounds": 1,
        "seed": 7,
        "scripts_dir": scripts,
        "clock": lambda: NOW,
        "salt": "test-salt",
        "tagger": Tagger(),
    }
    return runner.run_rounds(store, **options | kwargs)


def state(store: FakeStore) -> tuple[Any, ...]:
    return (
        store.list_conversations(),
        store.list_edges(),
        store.list_assignments(),
        store.list_observations(include_superseded=True),
        store.list_graph_versions(),
    )
