import re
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


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ('Path("sim/scripts")', True),
        (r"sim\scripts\a.json", True),
        ("from sim.scripts import x", True),
        ('ROOT / "sim" / "scripts"', True),
        ("os.path.join('sim', 'scripts')", True),
        ("scripts run from an opening move to payment", False),
        ("for script in scripts:", False),
    ],
)
def test_d13_matches_the_path_and_not_the_word(tmp_path: Path, line: str, found: bool) -> None:
    (tmp_path / "a.py").write_text(line + "\n", encoding="utf-8")
    args = ["grep", "--no-index", "-nE", review_checks.SCRIPTS_PATH, "--", "a.py"]
    assert bool(review_checks.run(args, root=tmp_path)) is found


def test_a6_reports_removed_asserts_and_new_skips_only() -> None:
    diff = (
        "diff --git a/tests/t.py b/tests/t.py\n--- a/tests/t.py\n+++ b/tests/t.py\n"
        "-    assert x\n+    assert y\n+@pytest.mark.skip\n-    pass\n+x = 1  # fmt: skip\n"
    )
    assert review_checks.weakened(diff).splitlines() == [
        "tests/t.py: -    assert x",
        "tests/t.py: +@pytest.mark.skip",
    ]


def test_long_output_says_what_it_left_out() -> None:
    lines = review_checks.shown("\n".join(str(n) for n in range(50)))
    assert lines[-1] == "... 10 more lines not shown"


def test_manifest_reads_the_powershell_form(tmp_path: Path) -> None:
    folder, saved = tmp_path / "split", tmp_path / "manifest.txt"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "a.json").write_text("x", encoding="utf-8")
    digest, _ = hash_manifest.manifest(folder)[0].split("  ")
    line = f"{digest.upper()}  D:\\old\\split\\sub\\a.json\r\n"
    saved.write_text(line, encoding="utf-16")
    assert hash_manifest.main([str(folder), "--compare", str(saved)]) == 0


def test_both_key_guards_flag_an_anthropic_key() -> None:
    # Built at run time, so this tracked file does not trip the guard itself.
    fake = "sk-ant-" + "api03-" + "x_-" * 20
    hook = (review_checks.ROOT / "tools/hooks/pre-commit").read_text(encoding="utf-8")
    hook_pattern = re.search(r"grep -E '\^\\\+\.\*\((.*)\)' >", hook).group(1)
    for pattern in (review_checks.KEY_PATTERN, hook_pattern):
        assert re.search(pattern, f"KEY = {fake}")
        assert not re.search(pattern, "a task-risk-assessment-for-the-sk-ant-prefix line")
