"""What a head was trained from, written next to it as `<head>.provenance.json`, and the check
that retraining gives the same head.

Training is deterministic, so a head that cannot be reproduced means an input changed: the data,
the code (normalise.py decides what the encoder sees) or a library. The record holds all three.
A sidecar, not head metadata, so the head file is the same with or without it.
"""

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path
from typing import Final

import numpy as np

from core.taxonomy import MOVES
from tagger import model

_REPO: Final = Path(__file__).resolve().parents[1]
SCHEMA_VERSION: Final = 1
SPLITS: Final = ("train", "calib", "eval")
CODE: Final = (
    "tagger/model.py",
    "tagger/normalise.py",
    "tagger/lexicon.py",
    "tagger/split.py",
    "tagger/served.py",
    "tagger/train.py",
    "core/lang.py",
    "core/config.py",
    "core/taxonomy.py",
)
LIBRARIES: Final = (
    "numpy",
    "scipy",
    "scikit-learn",
    "torch",
    "transformers",
    "sentence-transformers",
    "joblib",
)


def sidecar(head: Path) -> Path:
    return head.with_suffix(".provenance.json")


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _text_sha(path: Path) -> str:
    return _sha(path.read_bytes().replace(b"\r\n", b"\n"))  # same hash on any checkout


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def record(head: Path, data: Path, seed: int, args: dict[str, object]) -> dict[str, object]:
    """The provenance of `head`, just trained from `data`."""
    from tagger.train import _files, load_split  # here: train.py imports this module

    resolved = data.resolve()
    files = [p for split in SPLITS for p in _files(data, split)]
    if (data / "meta.json").is_file():
        files.append(data / "meta.json")
    rows = {split: load_split(data, split) for split in SPLITS}
    return {
        "schema_version": SCHEMA_VERSION,
        "head_sha256": _sha(head.read_bytes()),
        "seed": seed,
        "args": args,
        # Inside the repo: relative, so no home folder is written.
        "data": (
            resolved.relative_to(_REPO) if resolved.is_relative_to(_REPO) else resolved
        ).as_posix(),
        "data_sha256": {p.relative_to(data).as_posix(): _sha(p.read_bytes()) for p in files},
        "rows": {split: len(r) for split, r in rows.items()},
        # What the encoder is given: moves if the data or the normaliser does.
        "inputs_sha256": {
            split: _sha(
                json.dumps([[model.normalise(text), sorted(moves)] for text, moves in r]).encode()
            )
            for split, r in rows.items()
        },
        "labels": list(MOVES),
        "encoder": [model.ENCODER_NAME, model.ENCODER_REVISION],
        "python": platform.python_version(),
        "libraries": {name: _version(name) for name in LIBRARIES},
        "code_sha256": {name: _text_sha(_REPO / name) for name in CODE},
    }


def write(head: Path, data: Path, seed: int, args: dict[str, object]) -> None:
    content = json.dumps(record(head, data, seed, args), indent=1)
    sidecar(head).write_text(content + "\n", encoding="utf-8")


def read(head: Path) -> dict:
    path = sidecar(head)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: this head has no provenance record")
    return json.loads(path.read_text(encoding="utf-8"))


def changed(before: dict, after: dict) -> list[str]:
    """The names of the recorded values that differ, one level into dicts."""
    out = []
    for key in sorted(before.keys() | after.keys()):
        a, b = before.get(key), after.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out += [f"{key}.{k}" for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
        elif a != b:
            out.append(key)
    return out


def _curve(calibrator: object) -> list[np.ndarray]:
    if hasattr(calibrator, "X_thresholds_"):  # isotonic
        return [calibrator.X_thresholds_, calibrator.y_thresholds_]
    return [calibrator.curve.coef_, calibrator.curve.intercept_]  # Platt


def differences(a: model.MoveTagger, b: model.MoveTagger) -> list[str]:
    """Moves whose unit or calibrator is not exactly equal."""
    out = []
    for move in MOVES:
        u, v = a.units[move], b.units[move]
        if isinstance(u, float) or isinstance(v, float):
            same = type(u) is type(v) and u == v
        else:
            same = np.array_equal(u.coef_, v.coef_) and np.array_equal(u.intercept_, v.intercept_)
        c, d = a.calibrators.get(move), b.calibrators.get(move)
        if c is None or d is None:
            same = same and c is d
        else:
            same = same and all(map(np.array_equal, _curve(c), _curve(d)))
        if not same:
            out.append(move)
    return out
