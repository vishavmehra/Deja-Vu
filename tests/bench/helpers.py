"""The invented scripts, stand-in tagger and model that the harness tests share."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from adapters.llm.base import FakeLLM
from adapters.meko.fake import FakeStore
from bench import dryrun, run

NOW = "2026-12-24T10:00:00+00:00"


class _Encoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([list(hashlib.sha256(t.encode()).digest()[:8]) for t in texts], float)


class _Tagger:
    encoder = _Encoder()

    def tag_many(
        self, texts: Sequence[str], max_sentences: int | None = None
    ) -> list[dict[str, float]]:
        def move(text: str) -> str:
            if "case" in text:
                return "mv_threat"
            return "mv_payment" if "send" in text.lower() else "mv_authority"

        return [{move(t): 0.9} for t in texts]


def _scripts(tmp_path: Path) -> Path:
    def stage(line: str, *targets: object) -> dict:
        branches = [{"if_the_person": "anything", "go_to": t} for t in targets]
        return {"intent": "poses as police", "sample_lines": [line], "branches": branches}

    lines = (
        "I am calling from the department.",
        "A case will be filed today.",
        "Send the fee now.",
    )
    # Two scripts, since one script is one scammer identity and cannot corroborate itself.
    # The second may also give up early; both have the same moves in the same order.
    scripts = {
        "police_a": [stage(lines[0], 2), stage(lines[1], 3), stage(lines[2], "end")],
        "police_b": [stage(lines[0], 2, "end"), stage(lines[1], 3, "end"), stage(lines[2], "end")],
    }
    folder = tmp_path / "scripts"
    folder.mkdir()
    for name, stages in scripts.items():
        (folder / f"{name}.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
    return folder


def _model(provider: str = "stub") -> FakeLLM:
    def reply(prompt: str, schema: dict) -> dict:
        wanted = schema["properties"]
        if "choice" in wanted:
            return {"choice": 1}  # take the script's first branch
        if "message" in wanted:
            return {"message": ""}  # the scammer then uses its sample line
        if "next_moves" in wanted:
            return {"next_moves": ["mv_threat", "mv_payment", "x"]}
        return json.loads(FakeLLM()._generate(prompt, schema))

    llm = FakeLLM(reply)
    llm.provider = provider
    return llm


def _bench(tmp_path: Path, **kwargs: object) -> list:
    stores: dict[str, FakeStore] = {}
    options: dict = {
        "seed": 7,
        "quick": True,
        "conditions": ["shared_on", "shared_off"],
        "tagger": _Tagger(),
        "scripts_dir": tmp_path / "scripts",
        "gold_dir": tmp_path / "gold",
        "out_dir": tmp_path / "out",
        "run_id": "t",
        "negatives_path": tmp_path / "neg.jsonl",
        "clock": lambda: NOW,
        "salt": "test-salt",
        "llm": _model(),
    }
    rows = run.run_benchmark(lambda c: stores.setdefault(c, FakeStore()), **options | kwargs)
    stored = [r for s in stores.values() for r in s.list_benchmark_rows()]
    assert len(stored) == (0 if dryrun.is_dry_run((options | kwargs)["llm"]) else len(rows))
    return rows


def _conversation(item_id: str, source: str, family: str = "fam_digital_arrest") -> str:
    turns = [
        {"speaker": "scammer", "text": "Department here.", "moves": ["mv_authority"]},
        {"speaker": "scammer", "text": "A case exists.", "moves": ["mv_threat"]},
    ]
    item = {"item_id": item_id, "family": family, "lang": "en", "source": source, "turns": turns}
    return json.dumps(item)
