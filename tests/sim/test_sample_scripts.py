"""The committed quickstart samples (docs/submission.md 1.5). sim/scripts/ is never used."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from pathlib import Path

from adapters.meko.fake import FakeStore
from core.taxonomy import FAM_DIGITAL_ARREST, FAM_INVESTMENT
from orchestrate import runner
from sim.scammer import Scammer, load_scripts

SAMPLES = Path(__file__).resolve().parents[2] / "sim" / "sample_scripts"


class _Tagger:
    def tag_many(self, texts: Sequence[str]) -> list[dict[str, float]]:
        return [{"mv_authority": 0.9} for _ in texts]


def test_folder_holds_only_marked_samples() -> None:
    files = sorted(SAMPLES.iterdir())
    assert len(files) == 4
    for path in files:
        assert re.fullmatch(r"sample_\w+\.json", path.name)
        text = path.read_text(encoding="utf-8")
        assert json.loads(text)["sample"] is True
        assert "@" not in text
        assert not re.search(r"\d(?:[ \-]?\d){8,}", text)


def test_two_per_family_with_distinct_branches() -> None:
    scripts = load_scripts(SAMPLES)
    assert sorted(s.family_hint for s in scripts) == sorted(
        [FAM_DIGITAL_ARREST, FAM_INVESTMENT] * 2
    )
    assert not any(s.family_conflict for s in scripts)
    shapes = {tuple(tuple(b.go_to for b in stage.branches) for stage in s.stages) for s in scripts}
    assert len(shapes) == 4


def test_each_sample_plays_offline_and_can_reach_payment() -> None:
    for script in load_scripts(SAMPLES):
        endings = set()
        for seed in range(30):
            scammer = Scammer(script, None, random.Random(seed), "s1")
            message: str | None = scammer.open()
            while message is not None:
                assert not re.search(r"\[[A-Z]", message)
                message = scammer.reply("ok")
            endings.add(scammer.ended)
        assert "payment_reached" in endings, script.script_id


def test_one_learning_round_runs_on_the_samples() -> None:
    """Fake store and stub tagger: proves the loop runs, measures nothing."""
    store = FakeStore()
    (summary,) = runner.run_rounds(
        store,
        rounds=1,
        seed=7,
        scripts_dir=SAMPLES,
        clock=lambda: "2026-12-25T10:00:00+00:00",
        salt="test-salt",
        tagger=_Tagger(),
    )
    assert summary["skipped"] == []
    assert summary["assigned"] == summary["full_chats"] + summary["timeouts"] > 0
