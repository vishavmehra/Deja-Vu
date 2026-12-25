"""What produced a run (evaluation.md 12 and 13): commit, seeds, settings, split hashes.

Written into the output folder, which is a temporary one on a dry run, so a dry run keeps
nothing. Only hashes of the gold files are recorded, never their text.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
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


def git_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def split_hashes(gold_dir: str | Path) -> dict[str, str]:
    """sha256 over the files of each split that exists."""
    out = {}
    for split in SPLITS:
        single, folder = Path(gold_dir) / f"{split}.jsonl", Path(gold_dir) / split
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


def log_test_run(out_dir: Path, run_id: str, gold_dir: str | Path, why: str) -> int:
    """Append one entry per run that reads the test split; returns how many there are."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "test_runs.log"
    split = split_hashes(gold_dir).get("test", "none")
    with path.open("a", encoding="utf-8") as log:
        log.write(
            f"Date: {datetime.now(UTC):%Y-%m-%d}  Commit: {git_commit()}  Split hash: {split}\n"
            f"Why this run: {why}\n"
            f"Tables filled: R1 R2 R3 S2  Run: {run_id}\n\n"
        )
    return path.read_text(encoding="utf-8").count("Why this run:")
