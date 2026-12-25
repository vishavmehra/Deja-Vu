from pathlib import Path

import pytest

from tools import backup, hash_manifest, review_checks


def test_every_check_runs_in_git() -> None:
    """A wrong pattern or pathspec would report "git failed"."""
    for name, git_args in review_checks.checks("HEAD"):
        assert not review_checks.run(git_args).startswith("git failed"), name


def test_self_matching_searches_are_avoided() -> None:
    args = dict(review_checks.checks("main"))["F-1 frozen split outside bench/"]
    found = review_checks.run(args)
    assert "review_checks.py" not in found


def test_secret_search_prints_no_content() -> None:
    args = dict(review_checks.checks("main"))["D-9 possible key (file names only)"]
    assert "-lE" in args


def test_backup_copies_and_never_overwrites(tmp_path: Path) -> None:
    repo, dest = tmp_path / "repo", tmp_path / "backups"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "a.md").write_text("a", encoding="utf-8")
    (repo / "CLAUDE.md").write_text("c", encoding="utf-8")
    (repo / ".env").write_text("K=v", encoding="utf-8")
    folder, copied = backup.backup(dest, "s1", root=repo)
    assert copied == ["docs", "CLAUDE.md"]
    assert (folder / "docs" / "a.md").read_text(encoding="utf-8") == "a"
    assert not (folder / ".env").exists()
    with pytest.raises(FileExistsError):
        backup.backup(dest, "s1", root=repo)
    with pytest.raises(ValueError, match="outside"):
        backup.backup(repo / "tmp", "s2", root=repo)


def test_manifest_detects_a_change(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    folder, saved = tmp_path / "split", tmp_path / "manifest.txt"
    folder.mkdir()
    (folder / "a.json").write_text("secret words", encoding="utf-8")
    hash_manifest.main([str(folder)])
    saved.write_text(capsys.readouterr().out, encoding="utf-16")
    assert hash_manifest.main([str(folder), "--compare", str(saved)]) == 0
    (folder / "a.json").write_text("changed", encoding="utf-8")
    assert hash_manifest.main([str(folder), "--compare", str(saved)]) == 1
    assert "words" not in capsys.readouterr().out
