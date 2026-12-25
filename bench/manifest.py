"""What produced a run (evaluation.md 12 and 13): commit, seeds, settings, split hashes.

Written into the output folder, which is a temporary one on a dry run, so a dry run keeps
nothing. Only hashes of the gold files are recorded, never their text.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents import decoy
from bench.baselines import RAW_PROMPT_ID
from bench.metrics import TOKENISER
from core import config
from sim import scammer
from tagger.model import ENCODER_NAME, ENCODER_REVISION

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "calib", "test")


def _git(*args: str) -> str:
    try:
        done = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10,
            encoding="utf-8", errors="replace",
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def git_commit() -> str:
    return _git("rev-parse", "HEAD")


def split_hashes(gold_dir: str | Path) -> dict[str, str]:
    """sha256 over the files of each split that exists."""
    out = {}
    for split in (*SPLITS, "negatives"):  # hard negatives sit beside the gold folder
        root = Path(gold_dir).parent if split == "negatives" else Path(gold_dir)
        single, folder = root / f"{split}.jsonl", root / split
        files = [single] if single.is_file() else sorted(p for p in folder.glob("*") if p.is_file())
        if files:
            digest = hashlib.sha256()
            for path in files:
                digest.update(path.read_bytes())
            out[split] = digest.hexdigest()
    return out


def prompt_versions() -> list[str]:
    """The ids the code defines (docs/prompts.md 9.2)."""
    return sorted(
        [decoy.PROMPT_ID, scammer.MESSAGE_PROMPT_ID, scammer.BRANCH_PROMPT_ID, RAW_PROMPT_ID]
    )


def write_manifest(out_dir: Path, run_id: str, gold_dir: str | Path, **run: Any) -> Path:
    """`run` holds what the caller knows: seed, conditions, decoys, rounds, model."""
    data = {
        "run_id": run_id,
        "written": datetime.now(UTC).isoformat(),
        "commit": git_commit(),
        "machine": f"{platform.system()} {platform.machine()} python {platform.python_version()}",
        "config": {k: v for k, v in vars(config).items() if k.isupper()},
        "encoder": f"{ENCODER_NAME}@{ENCODER_REVISION}",
        "tokeniser": TOKENISER,
        "prompts": prompt_versions(),
        "split_sha256": split_hashes(gold_dir),
        **run,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"manifest_{run_id}.json"
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path


def _state(gold_dir: str | Path, tagger_meta: Any, model: str | None) -> dict[str, str]:
    """What can differ between two test runs, one short string per item."""
    state = {f"config.{k}": repr(v) for k, v in vars(config).items() if k.isupper()}
    state |= {f"split.{k}": v for k, v in split_hashes(gold_dir).items()}
    return state | {
        "commit": git_commit(),
        "uncommitted code": hashlib.sha256(_git("diff", "HEAD").encode()).hexdigest(),
        "encoder": f"{ENCODER_NAME}@{ENCODER_REVISION}",
        "tagger head": repr(tagger_meta),
        "prompts": repr(prompt_versions()),
        "model": repr(model),
    }


def log_test_run(
    out_dir: Path, run_id: str, gold_dir: str | Path, why: str, *, tables: Sequence[str] = (),
    tagger_meta: Any = None, model: str | None = None,
) -> int:  # fmt: skip
    """Append one entry (section 12 layout) per run that reads the test split.

    Returns how many there are. What changed is found by comparing with the last run.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path, last = out_dir / "test_runs.log", out_dir / "test_runs_last.json"
    state = _state(gold_dir, tagger_meta, model)
    if last.is_file():
        before = json.loads(last.read_text(encoding="utf-8"))
        names = sorted(k for k in set(before) | set(state) if before.get(k) != state.get(k))
        changed = ", ".join(names) or "nothing"
    else:
        changed = "first logged test run"
    with path.open("a", encoding="utf-8") as log:
        log.write(
            f"Date: {datetime.now(UTC):%Y-%m-%d}   Commit: {state['commit']}   "
            f"Split hash: {state.get('split.test', 'none')}\n"
            f"Why this run: {why}\n"
            f"Tables filled: {' '.join(tables) or 'none'}   "
            f"Changed since last test run: {changed}   Run: {run_id}\n\n"
        )
    last.write_text(json.dumps(state), encoding="utf-8")
    return path.read_text(encoding="utf-8").count("Why this run:")
