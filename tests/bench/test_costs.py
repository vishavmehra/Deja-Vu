"""Raw-LLM calls, token savings and Meko call counts."""

import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from adapters.llm.base import FakeLLM, LLMError
from adapters.meko.fake import FakeStore
from adapters.meko.records import SearchMeta
from bench import run
from bench.counting import CountingStore, round_of
from tests.bench.helpers import NOW, _bench, _model, _scripts, _Tagger


def test_raw_llm_calls_are_logged_and_failures_are_counted(tmp_path: Path) -> None:
    _scripts(tmp_path)
    inner, calls = _model().responder, []

    def flaky(prompt: str, schema: dict) -> dict:
        if "next_moves" in schema["properties"]:
            calls.append(1)
            if len(calls) % 2:
                raise LLMError("reply does not match the schema")
        return inner(prompt, schema)

    llm = FakeLLM(flaky)
    llm.provider = "stub"
    rows = _bench(tmp_path, llm=llm, conditions=["shared_on"])
    named = {(r.condition, r.metric): r for r in rows}
    failed = named["baseline_raw_llm", "failed_lookups"]
    assert 0 < failed.value < failed.n == len(calls)
    assert ("baseline_raw_llm", "next_top1") in named
    out = tmp_path / "out"
    log = (out / "model_calls_simulated.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == len(calls)
    assert all(json.loads(line)["prompt_id"] == "PR-baseline-raw v1" for line in log)
    assert "count as misses" in (out / "tables_simulated.md").read_text(encoding="utf-8")


def test_raw_llm_with_no_successful_call_is_not_scored(tmp_path: Path) -> None:
    _scripts(tmp_path)
    inner = _model().responder

    def down(prompt: str, schema: dict) -> dict:
        if "next_moves" in schema["properties"]:
            raise LLMError("down")
        return inner(prompt, schema)

    llm = FakeLLM(down)
    llm.provider = "stub"
    rows = _bench(tmp_path, llm=llm, conditions=["shared_on"])
    named = {(r.condition, r.metric): r for r in rows}
    assert named["baseline_raw_llm", "failed_lookups"].value > 0
    assert ("baseline_raw_llm", "next_top1") not in named


class _Measured(FakeStore):
    """A store that reports purposes and, like live Meko, its own token savings."""

    def __init__(self, savings: dict | None) -> None:
        super().__init__()
        self.savings, self.used, self.searched_under = savings, [], []

    @contextmanager
    def purpose(self, name: str) -> Iterator[None]:
        self.used.append(name)
        yield

    def search(self, *args: object, **kwargs: object) -> list:
        self.searched_under.append(self.used[-1])
        hits = super().search(*args, **kwargs)
        self.last_search = (SearchMeta("dv-test", "high", None, self.savings),)
        return hits


@pytest.mark.parametrize("savings", [{"tokens_saved": 48, "memory": {"tokens_sent": 6}}, None])
def test_token_savings_are_copied_or_said_to_be_absent(
    tmp_path: Path, savings: dict | None
) -> None:
    _scripts(tmp_path)
    store = _Measured(savings)
    rows = run.run_benchmark(
        lambda c: store, seed=7, quick=True, tagger=_Tagger(), llm=_model(), clock=lambda: NOW,
        salt="test-salt", scripts_dir=tmp_path / "scripts", out_dir=tmp_path / "out",
        negatives_path=tmp_path / "none.jsonl", run_id="t",
    )  # fmt: skip
    named = {r.metric: r for r in rows}
    assert store.used[0] == "learn" and "check" not in store.searched_under
    table = (tmp_path / "out" / "readme_tables_simulated.md").read_text(encoding="utf-8")
    if savings:
        assert named["meko_token_savings.tokens_saved"].value == 48
        assert named["meko_token_savings.memory.tokens_sent"].value == 6
        assert "searches_without_token_savings" not in named
    else:
        assert not any(m.startswith("meko_token_savings") for m in named)
        assert named["searches_without_token_savings"].value == 1
        assert "not returned by the store" in table


class _Metered(FakeStore):
    """Counts "remote calls" as the live adapter does: `refresh` lists, `purpose` is free."""

    def __init__(self) -> None:
        super().__init__()
        self.remote: Counter[str] = Counter()

    def refresh(self) -> None:
        self.remote["memory_search"] += 2

    def call_counts(self) -> dict[str, int]:
        return dict(self.remote)


def test_only_remote_calls_are_counted_and_refresh_opens_the_round() -> None:
    inner = _Metered()
    inner.remote["earlier"] = 5  # made before this condition: not its cost
    store = CountingStore(inner)
    for index in range(2):
        store.refresh()
        with store.purpose("learn"):
            store.purpose_counts()
        assignment = SimpleNamespace(assign_id=f"as:s7-r{index}:decoy_01")
        store._assigned, store.round = True, round_of(assignment.assign_id)
    store.close_round()
    assert store.calls_by_round == {0: 2, 1: 4}
    assert not {"refresh", "purpose", "purpose_counts", "call_counts"} & set(store.calls)
    assert "meko_calls=4" in store.summary()
    assert "meko_calls=not counted" in CountingStore(FakeStore()).summary()


def test_meko_calls_rows_follow_the_adapter_counter(tmp_path: Path) -> None:
    _scripts(tmp_path)

    class Metered(_Metered):
        def save_conversation(self, *args: object) -> None:
            self.remote["conversation_create"] += 1
            super().save_conversation(*args)

    rows = run.run_benchmark(
        lambda c: Metered(), seed=7, quick=True, tagger=_Tagger(), llm=_model(),
        clock=lambda: NOW, salt="test-salt", scripts_dir=tmp_path / "scripts",
        out_dir=tmp_path / "out", negatives_path=tmp_path / "none.jsonl", run_id="t",
    )  # fmt: skip
    calls = [r.value for r in sorted(rows, key=lambda r: r.metric)
             if r.condition == "shared_on" and r.metric.startswith("meko_calls@")]  # fmt: skip
    assert len(calls) == 4 and calls == sorted(calls) and 0 < calls[0] < calls[-1]
