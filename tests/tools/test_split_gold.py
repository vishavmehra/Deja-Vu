"""docs/evaluation.md section 5, on synthetic items in a temporary folder only."""

import json
from pathlib import Path

import pytest

from tools import hash_manifest, split_gold

MARK = "synthetic words"


def _item(n: int, family: str = "fam_digital_arrest", **changes) -> dict:
    item = {
        "item_id": f"gold-{n:04d}",
        "origin_id": f"org-{n:03d}",
        "family": family,
        "fidelity": "reconstruction",
        "lang": "en",
        "source": "real",
        "turns": [{"speaker": "scammer", "text": f"{MARK} {n}", "moves": ["mv_authority"]}],
        "redacted_by": "A",
        "date_collected": "2026-12-01",
    }
    return {**item, **changes}


def _items() -> list[dict]:
    return [_item(n, split_gold.P0_FAMILIES[n % 2]) for n in range(20)]


def _write(folder: Path, items: list[dict]) -> Path:
    path = folder / "labelled.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return path


def _run(tmp: Path, items: list[dict], name: str = "data", seed: int = 7) -> dict[str, str]:
    return split_gold.split(_write(tmp, items), seed, tmp / f"{name}.json", tmp / name)


def test_split_sizes_strata_and_seed(tmp_path: Path) -> None:
    sides = _run(tmp_path, _items())
    for family in split_gold.P0_FAMILIES:
        parity = split_gold.P0_FAMILIES.index(family)
        mine = [side for origin, side in sides.items() if int(origin[4:]) % 2 == parity]
        assert [mine.count(s) for s in split_gold.SIDES] == [6, 2, 2]
    assert _run(tmp_path, _items()[::-1], "again") == sides  # input order does not matter
    assert _run(tmp_path, _items(), "other", seed=8) != sides


def test_one_origin_stays_on_one_side(tmp_path: Path) -> None:
    items = _items() + [_item(100, origin_id="org-000")]
    sides = _run(tmp_path, items)
    lines = (tmp_path / "data" / sides["org-000"] / "org-000.jsonl").read_text("utf-8")
    assert len(lines.splitlines()) == 2


def test_never_overwrites(tmp_path: Path) -> None:
    _run(tmp_path, _items())
    with pytest.raises(FileExistsError):
        split_gold.split(_write(tmp_path, _items()), 7, tmp_path / "new.json", tmp_path / "data")
    frozen = tmp_path / "half"
    (frozen / "test").mkdir(parents=True)
    (frozen / "test" / "x.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _run(tmp_path, _items(), "half")


@pytest.mark.parametrize(
    "bad",
    [
        {"family": "genuine"},
        {"source": "simulated"},
        {"date_collected": "soon"},
        {"origin_id": "../x"},
        {"turns": []},
        {"turns": [{"speaker": "scammer", "text": MARK, "moves": ["mv_nope"]}]},
        {"turns": [{"speaker": "target", "text": f"{MARK} call 90000 01234", "moves": []}]},
        {"turns": [{"speaker": "scammer", "text": f"{MARK} pay abc@dvtest", "moves": []}]},
        {"turns": [{"speaker": "scammer", "text": f"{MARK} account no 123456789012", "moves": []}]},
    ],
)
def test_bad_item_is_rejected_without_printing_text(
    tmp_path: Path, capsys: pytest.CaptureFixture, bad: dict
) -> None:
    source = _write(tmp_path, [*_items(), _item(99, **bad)])
    args = ["split", str(source), "--seed", "7", "--manifest", str(tmp_path / "m.json")]
    with pytest.raises(SystemExit):
        split_gold.main([*args, "--data", str(tmp_path / "data")])
    out = capsys.readouterr()
    assert "rejected" in out.err
    assert not any(value in out.err + out.out for value in (MARK, "90000", "abc@", "12345678"))
    assert not (tmp_path / "data").exists()


def test_refused_when_a_side_would_lack_a_family(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both P0 families"):
        _run(tmp_path, [_item(n) for n in range(10)])
    assert not (tmp_path / "data").exists()


def test_freeze_follows_hand_moves_and_happens_once(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    sides = _run(tmp_path, _items())
    data, manifest = tmp_path / "data", tmp_path / "data.json"
    origin = next(o for o, s in sides.items() if s == "train")
    (data / "train" / f"{origin}.jsonl").rename(data / "test" / f"{origin}.jsonl")
    split_gold.main(["freeze", "--manifest", str(manifest), "--data", str(data)])
    assert MARK not in capsys.readouterr().out

    saved = json.loads(manifest.read_text("utf-8"))
    assert saved["seed"] == 7 and saved["frozen"] and saved["frozen_date"]
    assert {"item_id": f"gold-{int(origin[4:]):04d}", "side": "test"} in saved["items"]
    for line in hash_manifest.manifest(data / "test"):
        digest, name = line.split("  ")
        assert saved["files"][f"test/{name}"] == digest
    with pytest.raises(FileExistsError):
        split_gold.freeze(manifest, data)


def test_freeze_refuses_a_missing_file(tmp_path: Path) -> None:
    sides = _run(tmp_path, _items())
    origin, side = next(iter(sides.items()))
    (tmp_path / "data" / side / f"{origin}.jsonl").unlink()
    with pytest.raises(ValueError, match="do not match"):
        split_gold.freeze(tmp_path / "data.json", tmp_path / "data")
