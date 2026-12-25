"""Copy the files git cannot recover to a dated folder (docs/git-recovery.md section 5).

Run: python -m tools.backup "D:\\Backups\\dejavu"
Copies docs/, CLAUDE.md, data/ and sim/scripts/ (copied, never opened or listed to the
screen). `.env` is not copied: keys belong in a password manager. Each run makes a new
folder and never overwrites one.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ("docs", "CLAUDE.md", "data", "sim/scripts")


def backup(dest_root: Path, stamp: str, root: Path = ROOT) -> tuple[Path, list[str]]:
    """Copy what exists of ITEMS into dest_root/stamp. Returns the folder and what was copied."""
    dest = dest_root.resolve() / stamp
    if dest.is_relative_to(root.resolve()):
        raise ValueError("the backup folder must be outside the repository")
    dest.mkdir(parents=True)  # raises rather than overwrite an earlier backup
    copied = []
    for item in ITEMS:
        source = root / item
        if source.is_dir():
            shutil.copytree(source, dest / item)
        elif source.is_file():
            shutil.copy2(source, dest / item)
        else:
            continue
        copied.append(item)
    return dest, copied


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Back up the gitignored project files.")
    parser.add_argument("dest_root", type=Path, help="folder outside the repository")
    dest_root = parser.parse_args(argv).dest_root
    dest, copied = backup(dest_root, datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    print(f"Backup at {dest}: {', '.join(copied) or 'nothing found'}")


if __name__ == "__main__":
    main()
