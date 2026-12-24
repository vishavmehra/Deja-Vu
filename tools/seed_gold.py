"""Load a gold split for the benchmark (docs/evaluation.md section 5).

A split is `<data>/<split>.jsonl` or a folder `<data>/<split>/` of .json and .jsonl files.
The frozen test split is readable only when the caller is a module under `bench/`.
Nothing is printed here: test transcript text never reaches a log.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "gold"


def _is_test(path: Path) -> bool:
    parts = [p.lower() for p in path.resolve().parts]
    return any(
        parts[i : i + 2] == ["data", "gold"] and parts[i + 2].split(".")[0] == "test"
        for i in range(len(parts) - 2)
    )


def load_split(split: str, data_dir: str | Path = DEFAULT_DATA) -> list[dict[str, Any]]:
    """Every record of `split`; [] when the split does not exist or is empty."""
    caller = sys._getframe(1).f_globals.get("__name__", "")
    from_bench = caller == "bench" or caller.startswith("bench.")
    data = Path(data_dir)
    single, folder = data / f"{split}.jsonl", data / split
    if not from_bench and (split.lower() == "test" or _is_test(folder) or _is_test(data)):
        raise PermissionError("the frozen test split may only be read by bench/ code")
    if single.is_file():
        files = [single]
    else:
        files = sorted(p for p in folder.glob("*") if p.suffix in (".json", ".jsonl"))
    records: list[dict[str, Any]] = []
    for path in files:
        if not from_bench and _is_test(path):
            raise PermissionError("the frozen test split may only be read by bench/ code")
        content = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".jsonl":
            records += [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            loaded = json.loads(content)
            records += loaded if isinstance(loaded, list) else [loaded]
    return records
