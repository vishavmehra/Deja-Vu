"""train.py refuses the frozen test split (docs/testing.md section 2.2)."""

from pathlib import Path

import pytest

from tagger.train import load_split, main


@pytest.mark.parametrize("sub", ["test", "test/nested", "TEST", "train/../test"])
def test_train_refuses_test_split(tmp_path: Path, sub: str) -> None:
    path = tmp_path / "data" / "gold" / sub
    with pytest.raises(PermissionError):
        load_split(path, "train")
    with pytest.raises(PermissionError):
        main(["--data", str(path)])


def test_train_refuses_test_split_as_split_name(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        load_split(tmp_path / "data" / "gold", "test")
