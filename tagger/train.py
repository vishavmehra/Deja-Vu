"""Train the move head from <data>/train and calibrate it on <data>/calib.

Each split is either `<data>/<split>.jsonl` or a folder `<data>/<split>/` of .json and
.jsonl files. A record is a turn ({text, moves}) or a conversation ({turns: [...]}),
as in docs/evaluation.md. The frozen test split is refused.

Without --data: data/gold if it has a training split, else the synthetic seed set in
data/seed (write it with `python -m tools.make_seed_set`). An optional <data>/meta.json
names the set; it is stored in the head with the line counts.

    python -m tagger.train [--data DIR] [--seed 7] [--out models/tagger_head.joblib]
                           [--serve-aware [--calibration platt|isotonic]]
    python -m tagger.train --verify HEAD

Training is deterministic. Each head gets `<head>.provenance.json` (tagger/provenance.py);
--verify retrains from that record and fails unless the head comes out exactly the same.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from core import config
from core.taxonomy import MOVES
from tagger import provenance
from tagger.model import HEAD_PATH, Encoder, MoveTagger, SentenceEncoder
from tagger.served import train_served

_REPO = Path(__file__).resolve().parents[1]


def refuse_test_split(path: Path) -> None:
    """Raise if `path` is, or is inside, a data/gold/test folder (links resolved)."""
    parts = [p.lower() for p in Path(path).resolve().parts]
    if any(parts[i : i + 3] == ["data", "gold", "test"] for i in range(len(parts) - 2)):
        raise PermissionError(f"refusing to read the frozen test split: {path}")


def _files(data: Path, split: str) -> list[Path]:
    single = data / f"{split}.jsonl"
    if single.is_file():
        return [single]
    folder = data / split
    refuse_test_split(folder)
    return sorted(p for p in folder.glob("*") if p.suffix in (".json", ".jsonl"))


def _turns(data: Path, split: str) -> list[tuple[str, str, set[str]]]:
    """(group, text, moves) for every unquoted turn that is not the target's. The group is the
    brief the turn was written from, else the record it came in."""
    refuse_test_split(data)
    rows: list[tuple[str, str, set[str]]] = []
    for path in _files(data, split):
        refuse_test_split(path)
        content = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            loaded = json.loads(content)
            records = loaded if isinstance(loaded, list) else [loaded]
        for number, record in enumerate(records):
            group = str(record.get("brief_id") or f"{path.name}:{number}")
            for turn in record.get("turns", [record]):
                if turn.get("speaker") == "target" or turn.get("quoted"):
                    continue
                moves = set(turn["moves"])
                if unknown := moves - set(MOVES):
                    raise ValueError(f"{path}: unknown move(s) {sorted(unknown)}")
                rows.append((group, turn["text"], moves))
    return rows


def load_split(data: Path, split: str) -> list[tuple[str, set[str]]]:
    """(text, moves) for every unquoted turn that is not the target's."""
    return [(text, moves) for _, text, moves in _turns(data, split)]


def load_groups(data: Path, split: str) -> list[str]:
    """The group of each row of `load_split`, in the same order."""
    return [group for group, _, _ in _turns(data, split)]


def default_data(root: Path = _REPO / "data") -> Path:
    """The gold set when it has training files, otherwise the synthetic seed set."""
    gold = root / "gold"
    return gold if _files(gold, "train") else root / "seed"


def _meta(data: Path) -> dict[str, object]:
    path = data / "meta.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"seed_set": data.name, "provenance": "unrecorded", "generator_seed": None}


def train_from(data: Path, encoder: Encoder, seed: int) -> MoveTagger:
    train, calib = load_split(data, "train"), load_split(data, "calib")
    if not train:
        raise ValueError(f"no training turns under {data}")
    meta = _meta(data)
    if held_out := load_split(data, "eval"):
        meta["eval_lines"] = len(held_out)  # counted only; nothing is fitted on it
    tagger = MoveTagger.train(encoder, train, calib, seed, meta)
    raw = [m for m in MOVES if m not in tagger.calibrators]
    print(f"train turns: {len(train)}  calib turns: {len(calib)}")
    print(f"calibrated moves: {len(tagger.calibrators)}/{len(MOVES)}")
    if raw:
        print(f"UNCALIBRATED (too few calib positives): {', '.join(raw)}")
    return tagger


def train_served_from(data: Path, encoder: Encoder, seed: int, calibration: str) -> MoveTagger:
    """As `train_from`, serve-aware: train and calib lines fitted together (tagger/served.py)."""
    rows = load_split(data, "train") + load_split(data, "calib")
    if not rows:
        raise ValueError(f"no training turns under {data}")
    groups = load_groups(data, "train") + load_groups(data, "calib")
    tagger = train_served(encoder, rows, groups, seed, calibration, _meta(data))
    print(f"serve-aware, {calibration}: {len(rows)} train+calib turns")
    print(f"calibrated moves: {len(tagger.calibrators)}/{len(MOVES)}")
    return tagger


def verify(head: Path, encoder: Encoder) -> bool:
    """Retrain from the head's provenance record; True when the result is exactly the head."""
    recorded = provenance.read(head)
    data = _REPO / recorded["data"]  # an absolute recorded path stays absolute
    refuse_test_split(data)
    args, seed = recorded["args"], recorded["seed"]
    if args["serve_aware"]:
        again = train_served_from(data, encoder, seed, args["calibration"])
    else:
        again = train_from(data, encoder, seed)
    # Informative only: an unrelated edit to a recorded file need not change the head.
    for name in provenance.changed(recorded, provenance.record(head, data, seed, args)):
        print(f"changed since training: {name}")
    saved = MoveTagger.load(head, encoder)
    wrong = provenance.differences(saved, again)
    texts = [t for split in provenance.SPLITS for t, _ in load_split(data, split)]
    pairs = zip(saved.tag_many(texts), again.tag_many(texts), strict=True)
    decisions = sum(
        (a[m] > config.TAG_MIN) != (b[m] > config.TAG_MIN) for a, b in pairs for m in MOVES
    )
    print(f"decisions that differ: {decisions} of {len(texts) * len(MOVES)}")
    ok = not wrong and decisions == 0
    print(f"{head}: " + ("reproduced exactly" if ok else f"NOT reproduced: {', '.join(wrong)}"))
    return ok


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the move tagger head.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=HEAD_PATH)
    parser.add_argument("--serve-aware", action="store_true", help="trial; see tagger/served.py")
    parser.add_argument("--calibration", choices=("platt", "isotonic"), default=None)
    parser.add_argument("--verify", type=Path, metavar="HEAD", help="retrain and compare")
    args = parser.parse_args(argv)
    if args.verify:
        if not verify(args.verify, SentenceEncoder()):
            raise SystemExit(1)
        return
    if args.calibration and not args.serve_aware:
        parser.error("--calibration needs --serve-aware")
    if args.serve_aware and args.out.resolve() == HEAD_PATH.resolve():
        parser.error("--serve-aware is a trial: give --out a file other than the shipped head")
    data = args.data or default_data()
    refuse_test_split(data)
    print(f"training data: {data}")
    calibration = (args.calibration or "platt") if args.serve_aware else "isotonic"
    if args.serve_aware:
        tagger = train_served_from(data, SentenceEncoder(), args.seed, calibration)
    else:
        tagger = train_from(data, SentenceEncoder(), args.seed)
    tagger.save(args.out)
    options = {"serve_aware": args.serve_aware, "calibration": calibration}
    provenance.write(args.out, data, args.seed, options)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
