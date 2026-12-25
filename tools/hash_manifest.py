"""SHA-256 manifest of a folder, for the frozen split (docs/checklist.md F-2).

Make it:   python -m tools.hash_manifest <folder> > <file outside the repository>
Check it:  python -m tools.hash_manifest <folder> --compare <that file>
--compare also reads the manifest made by the PowerShell command of checklist F-2
(upper-case hashes, full Windows paths).
Only hashes and paths are printed, never file content.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def manifest(folder: Path) -> list[str]:
    """One `hash  relative/path` line per file, sorted by path."""
    if not folder.is_dir():
        raise NotADirectoryError(str(folder))
    files = sorted((p.relative_to(folder).as_posix(), p) for p in folder.rglob("*") if p.is_file())
    return [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}" for name, p in files]


def normalise(line: str, folder_name: str) -> str:
    """A manifest line in this tool's form: lower-case hash, path relative to the folder."""
    digest, _, name = line.strip().partition("  ")
    name = name.replace("\\", "/")
    if name[1:2] == ":" or name.startswith("/"):  # a full path, as Get-FileHash writes it
        name = name.rpartition(f"/{folder_name}/")[2]
    return f"{digest.lower()}  {name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hash every file in a folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare", type=Path, help="an earlier manifest")
    args = parser.parse_args(argv)
    now = manifest(args.folder)
    if args.compare is None:
        print("\n".join(now))
        return 0
    # utf-16 is what Windows PowerShell's `>` writes.
    raw = args.compare.read_bytes()
    then = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    folder_name = args.folder.resolve().name
    earlier = {normalise(line, folder_name) for line in then.splitlines() if line.strip()}
    changed = sorted(set(now) ^ earlier)
    print("\n".join(changed) if changed else "manifest matches")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
