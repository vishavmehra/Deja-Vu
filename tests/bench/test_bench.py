"""Harness tests on the fake store, offline, with a tiny invented script in tmp."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adapters.llm.base import FakeLLM, LLMError
from adapters.meko.fake import FakeStore
from adapters.meko.records import SearchMeta
from agents import decoy
from bench import baselines, dryrun, goldcheck, report, run, seeds, tagger_eval, transcripts
from bench.counting import CountingStore, round_of
from bench.experiments import make_row
from sim import scammer
from tools import seed_gold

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


def test_quick_rows_are_complete_and_reproducible(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path)
    assert rows and all(r.source == "simulated" and r.n > 0 for r in rows)
    assert all(r.ci_low <= r.value + 1e-9 and r.value <= r.ci_high + 1e-9 for r in rows)
    named = {(r.condition, r.metric): r for r in rows}
    assert named["shared_on", "sessions@r04"].value == 20
    assert named["shared_on", "next_top1@r04"].n > 0
    assert ("shared_on-minus-shared_off", "next_top3") in named
    assert ("baseline_pooled", "next_top1") in named
    assert named["shared_on", "true_unseen_share@r04"].value == 0
    out = capsys.readouterr().out
    assert "store calls: total=" in out and "real:" not in out
    table = (tmp_path / "out" / "tables_simulated.md").read_text(encoding="utf-8")
    assert report.SIMULATED_LABEL in table and report.TRUTH_NOTE in table
    svg = (tmp_path / "out" / "missing_mass_simulated.svg").read_text(encoding="utf-8")
    assert report.TRUTH_NOTE in svg
    assert _bench(tmp_path) == rows


def test_cap_llm_baseline_and_empty_gold(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path, conditions=["shared_on", "real"], max_sessions=10)
    named = {(r.condition, r.metric): r.value for r in rows}
    assert named["shared_on", "sessions@r02"] == 10
    assert ("baseline_raw_llm", "next_top3") in named
    assert "real: n=0, not measured" in capsys.readouterr().out
    assert all(r.source == "simulated" for r in rows)


def test_real_rows_are_separate_and_say_what_trained_them(tmp_path: Path) -> None:
    _scripts(tmp_path)
    gold = tmp_path / "gold"
    gold.mkdir()
    turns = [
        {"speaker": "scammer", "text": "Department here.", "moves": ["mv_authority"]},
        {"speaker": "scammer", "text": "A case exists.", "moves": ["mv_threat"]},
    ]
    item = {"item_id": "g1", "family": "fam_digital_arrest", "source": "real", "turns": turns}
    (gold / "test.jsonl").write_text(json.dumps(item), encoding="utf-8")
    rows = _bench(tmp_path, conditions=["shared_on", "real"])
    real = [r for r in rows if r.source == "real"]
    model = [r for r in real if not r.condition.startswith(("tagger", "gold"))]
    assert model and all("train=simulated" in r.condition and r.n == 1 for r in model)
    assert (tmp_path / "out" / "tables_real.md").is_file()
    assert (
        "simulated"
        not in (tmp_path / "out" / "tables_real.md")
        .read_text(encoding="utf-8")
        .replace("train=simulated", "")
        .split("| --- |")[0]
    )


def test_mixed_sources_are_refused() -> None:
    row = make_row("t", 7, "c", "m", 0.5, 2)
    mixed = [row, replace(row, source="real")]
    for function in (report.table, report.one_source, lambda r: report.curve_svg(r, "m")):
        with pytest.raises(ValueError):
            function(mixed)


def test_seed_gold_refuses_the_test_split_outside_bench(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        seed_gold.load_split("test", tmp_path)
    with pytest.raises(PermissionError):
        seed_gold.load_split(".", tmp_path / "data" / "gold" / "test")
    assert seed_gold.load_split("train", tmp_path) == []


def _conversation(item_id: str, source: str, family: str = "fam_digital_arrest") -> str:
    turns = [
        {"speaker": "scammer", "text": "Department here.", "moves": ["mv_authority"]},
        {"speaker": "scammer", "text": "A case exists.", "moves": ["mv_threat"]},
    ]
    item = {"item_id": item_id, "family": family, "lang": "en", "source": source, "turns": turns}
    return json.dumps(item)


def test_tagger_latency_outsider_and_false_alarm(tmp_path: Path) -> None:
    _scripts(tmp_path)
    (tmp_path / "gold").mkdir()
    lines = [_conversation("g1", "real"), _conversation("n1", "real", "genuine")]
    (tmp_path / "gold" / "test.jsonl").write_text("\n".join(lines), encoding="utf-8")
    (tmp_path / "outsider.jsonl").write_text(_conversation("o1", "simulated"), encoding="utf-8")
    negative = {
        "negative_id": "neg_bank",
        "label": "bank",
        "conversation_id": "neg_bank_1",
        "lang": "en",
        "turns": [
            {"speaker": "sender", "text": "Parcel today.", "moves": ["mv_authority"]},
            {"speaker": "sender", "text": "A case note.", "moves": ["mv_threat"]},
        ],
    }
    (tmp_path / "neg.jsonl").write_text(json.dumps(negative), encoding="utf-8")
    rows = _bench(
        tmp_path,
        conditions=["shared_on", "real", "outsider", "latency"],
        outsider_root=tmp_path,
    )
    named = {(r.condition.split(";")[0], r.metric): r for r in rows}
    assert named["tagger", "tagger_macro_f1.en"].source == "real"
    assert named["tagger", "ece.mv_threat"].n == 4
    assert named["move_model", "false_alarm_upper95"].source == "real"
    assert named["outsider_style(self-authored)", "detection_rate"].source == "simulated"
    assert named["latency", "check_p95_ms"].n == 20
    assert named["latency", "tag_turn_p95_ms"].source == "simulated"


def test_seeds_give_per_seed_rows_and_a_mean(tmp_path: Path) -> None:
    _scripts(tmp_path)
    stores: dict = {}
    rows = run.run_seeds(
        lambda c, s: stores.setdefault((c, s), FakeStore()),
        seed_list=[7, 8],
        quick=True,
        conditions=["shared_on", "shared_off"],
        tagger=_Tagger(),
        scripts_dir=tmp_path / "scripts",
        negatives_path=tmp_path / "none.jsonl",
        out_dir=tmp_path / "out",
        run_id="t",
        clock=lambda: NOW,
        salt="test-salt",
        llm=_model(),
    )
    assert {r.seed for r in rows} == {7, 8, -1}
    named = {(r.condition.split(";")[0], r.metric, r.seed): r for r in rows}
    assert named["shared_on", "sessions@r02", 7].value == 10  # budget split over seeds
    mean, one = named["shared_on", "next_top1@r02", -1], named["shared_on", "next_top1@r02", 7]
    assert mean.n > one.n
    assert ("shared_on-minus-shared_off", "next_top1", -1) in named
    assert (tmp_path / "out" / "next_top1_mean_simulated.svg").is_file()
    assert "<polygon" in (tmp_path / "out" / "next_top1_mean_simulated.svg").read_text("utf-8")


@pytest.mark.parametrize("llm", [None, _model("fake")], ids=["offline", "fake"])
def test_no_real_model_is_a_dry_run_that_keeps_nothing(
    tmp_path: Path, capsys, llm: FakeLLM | None
) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path, llm=llm)  # _bench checks that no row was stored
    out = capsys.readouterr().out
    printed = [line for line in out.splitlines() if "metric=" in line]
    assert rows and len(printed) == len(rows)
    assert all(line.startswith(f"[{dryrun.LABEL}]") for line in printed)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("llm", [None, FakeLLM()], ids=["offline", "fake"])
def test_no_real_model_refuses_any_other_store_before_a_call(
    tmp_path: Path, llm: FakeLLM | None
) -> None:
    _scripts(tmp_path)

    class Live:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"store call before the refusal: {name}")

    with pytest.raises(RuntimeError, match="refused"):
        run.run_benchmark(
            lambda c: Live(), seed=7, quick=True, llm=llm, tagger=_Tagger(),
            scripts_dir=tmp_path / "scripts", out_dir=tmp_path / "out",
        )  # fmt: skip


@pytest.mark.parametrize(
    ("flags", "what"),
    [(["--quick"], "offline mode"), (["--offline"], "offline mode"), (["--llm"], "fake")],
)
def test_cli_refuses_a_live_store_without_a_real_model(
    monkeypatch: pytest.MonkeyPatch, flags: list[str], what: str
) -> None:
    monkeypatch.delenv("DV_ENV", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "fake")  # what --llm would pick up
    monkeypatch.setattr(run, "get_store", lambda: pytest.fail("store opened"))
    with pytest.raises(SystemExit) as stopped:
        run.main(["--seed", "7", "--conditions", "shared_on", *flags])
    line = str(stopped.value.code)  # a message: exit status 1
    assert line.startswith("refused: ") and what in line and "\n" not in line


def test_averaging_never_takes_real_rows(tmp_path: Path) -> None:
    real = make_row("t", 7, "shared_on", "next_top1@r01", 0.5, 2, source="real")
    with pytest.raises(ValueError):
        seeds.save(tmp_path, "shared_on", 7, 10, [real], {})
    for seed in (7, 8):
        row = make_row("t", seed, "shared_on", "sessions@r01", 10, 10)
        seeds.save(tmp_path, "shared_on", seed, 10, [row], {"r01": {}})
    assert [r.source for r in seeds.aggregate(tmp_path, ["shared_on"], [7, 8], "t")] == [
        "simulated"
    ]
    path = next(tmp_path.glob("seed_shared_on_s8_*.json"))
    text = path.read_text(encoding="utf-8").replace('"simulated"', '"real"')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        seeds.aggregate(tmp_path, ["shared_on"], [7, 8], "t")


def test_tagger_training_source_is_reported_when_exposed() -> None:
    assert tagger_eval.training_source(_Tagger()) == "unrecorded"
    tagger = _Tagger()
    tagger.meta = {"name": "seed", "train_lines": 3}
    assert tagger_eval.training_source(tagger) == "name=seed,train_lines=3"


def test_run_is_recorded_and_recomputes_from_saved_transcripts(tmp_path: Path) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path, conditions=["shared_on", "shared_off", "uniform"])
    out = tmp_path / "out"
    manifest = json.loads((out / "manifest_t.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 7 and manifest["config"]["GATE_MATCH"] and manifest["commit"]
    named = {(r.condition, r.metric): r for r in rows}
    for metric in ("next_top1", "missing_mass"):
        assert ("shared_on-minus-uniform", metric) in named
    assert ("shared_on-minus-baseline_ngram", "next_top1") in named
    assert not any(r.metric.startswith("meko_calls") for r in rows)  # the fake counts none
    assert ("shared_on", "context_tokens_per_lookup_p95") in named
    assert ("baseline_raw_llm", "prompt_tokens_per_lookup_p50") in named
    again = transcripts.recompute(next(out.glob("transcripts_shared_on_s7_*.json")))
    scores = [r for r in again if r.metric.startswith(("next_", "missing_mass"))]
    assert scores and all(named["shared_on", r.metric].value == r.value for r in scores)
    text = (out / "readme_tables_simulated.md").read_text(encoding="utf-8")
    assert "Table S1" in text and "Table R1" not in text
    assert "One seed" in (out / "tables_simulated.md").read_text(encoding="utf-8")
    saved = json.loads(next(out.glob("seed_uniform_s7_*.json")).read_text("utf-8"))
    with pytest.raises(RuntimeError, match="another condition"):
        seeds.check_isolation(out, "shared_on", 7, set(saved["session_ids"][:1]))


def test_gold_checks_count_only_and_log_each_test_run(tmp_path: Path, capsys) -> None:
    _scripts(tmp_path)
    gold = tmp_path / "gold"
    gold.mkdir()
    turns = [
        {"speaker": "scammer", "text": "Pay abc@okaxis now.", "moves": ["mv_payment"],
         "moves_a": ["mv_payment"], "moves_b": ["mv_payment"]},
        {"speaker": "scammer", "text": "A case exists.", "moves": ["mv_threat"],
         "moves_a": ["mv_threat"], "moves_b": []},
    ]  # fmt: skip
    items = [
        {"item_id": "g1", "family": "fam_digital_arrest", "source": "real",
         "fidelity": "verbatim", "turns": turns},
        {"item_id": "g2", "family": "other", "source": "real", "fidelity": "reconstruction",
         "turns": turns},
    ]  # fmt: skip
    (gold / "test.jsonl").write_text("\n".join(map(json.dumps, items)), encoding="utf-8")
    genuine = [
        {"speaker": "sender", "text": t, "moves": [m]}
        for t, m in (("Parcel.", "mv_authority"), ("A case note.", "mv_threat"))
    ]
    negative = {"negative_id": "neg_bank", "label": "bank", "conversation_id": "neg_bank_1",
                "lang": "en", "turns": genuine}  # fmt: skip
    (tmp_path / "neg.jsonl").write_text(json.dumps(negative), encoding="utf-8")
    rows = _bench(tmp_path, conditions=["shared_on", "real"])
    named = {(r.condition.split(";")[0], r.metric): r for r in rows if r.source == "real"}
    misses = named["gold", "redaction_misses"]
    assert misses.value == 2 and misses.n == 4
    assert named["annotation", "krippendorff_alpha.mv_payment"].value == 1
    assert named["move_model", "detection_rate"].n == 2  # "other" is a scam too
    assert named["gold", "test_split_runs"].value == 1
    assert ("verbatim_only", "next_top1") in named
    written = (tmp_path / "out" / "test_runs.log").read_text(encoding="utf-8")
    assert "Split hash" in written
    written += (tmp_path / "out" / "readme_tables_real.md").read_text(encoding="utf-8")
    assert "Table R3" in written and "abc@okaxis" not in written + capsys.readouterr().out


def test_alpha_and_small_shares() -> None:
    assert goldcheck.krippendorff_alpha([(True, True), (False, False)]) == 1
    assert goldcheck.krippendorff_alpha([(False, False)]) is None
    # one disagreement in two units: D_o = 1/2, D_e = 2*1*3/(4*3) = 1/2
    assert goldcheck.krippendorff_alpha([(True, False), (False, False)]) == 0
    row = make_row("t", 7, "move_model", "next_top1", 7 / 12, 12, source="real")
    assert "7 of 12" in report.table([row])


def test_missing_mass_is_also_stored_per_family(tmp_path: Path) -> None:
    _scripts(tmp_path)
    rows = _bench(tmp_path)
    named = {(r.condition, r.metric): r for r in rows}
    for condition in ("shared_on", "shared_off"):
        own = named[f"{condition};family=fam_digital_arrest", "missing_mass@r04"]
        assert own.source == "simulated" and own.schema_version == 1
        # one family only, so the two figures cover the same sessions
        assert own.value == named[condition, "missing_mass@r04"].value
    out = tmp_path / "out"
    assert ";family=" not in (out / "missing_mass_simulated.svg").read_text(encoding="utf-8")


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


def test_a_skipped_step_stops_the_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scripts(tmp_path)
    monkeypatch.setattr(run, "run_rounds", lambda *a, **k: [{"skipped": ["verifier"]}])
    with pytest.raises(RuntimeError, match="round 0: verifier"):
        _bench(tmp_path)
    assert not list((tmp_path / "out").glob("seed_*.json"))


def test_the_run_records_the_prompt_ids_the_code_defines(tmp_path: Path) -> None:
    _scripts(tmp_path)
    _bench(tmp_path)
    manifest = json.loads((tmp_path / "out" / "manifest_t.json").read_text(encoding="utf-8"))
    expected = {decoy.PROMPT_ID, scammer.MESSAGE_PROMPT_ID, scammer.BRANCH_PROMPT_ID}
    assert expected | {baselines.RAW_PROMPT_ID} == set(manifest["prompts"])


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


def test_bench_never_names_the_hidden_script_folder() -> None:
    root = Path(run.__file__).parent
    named = [
        p.name
        for p in root.glob("*.py")
        if any(x in p.read_text(encoding="utf-8") for x in ("sim/scripts", "sim.scripts"))
    ]
    assert named == []


def test_sample_scripts_never_produce_a_number(tmp_path: Path) -> None:
    folder = _scripts(tmp_path)
    (folder / "police_b.json").rename(folder / "sample_police_b.json")  # one is enough
    with pytest.raises(SystemExit, match="sample scripts"):
        _bench(tmp_path)
    assert not list((tmp_path / "out").glob("seed_*.json"))
    assert not list((tmp_path / "out").glob("tables_*"))
