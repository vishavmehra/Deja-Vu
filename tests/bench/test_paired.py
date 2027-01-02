"""bench/paired.py on hand-made transcript files in the format bench.transcripts saves."""

from pathlib import Path

import pytest

from bench import transcripts
from bench.metrics import EvalTurn, Item
from bench.paired import ISOLATED, _sign_p, compare_seeds, main, paired_rows
from bench.readme_tables import paired_tables
from core.types import SCHEMA_VERSION, Observation, Session, Turn

ARREST, OTHER = "fam_digital_arrest", "fam_other"
A, B, C, D, E = "mv_authority", "mv_threat", "mv_isolate", "mv_handoff", "mv_payment"


def _chat(n: int, decoy: str, family: str, *moves: str) -> Session:
    turns = [Turn("scammer", "x", "en", {m: 0.9}) for m in moves]
    return Session(
        SCHEMA_VERSION, f"s{n}", family, decoy, "rc_refuse", 0.5, turns,
        "timeout", "simulated", f"sc{n}", f"as:s7-r0:{decoy}",
    )  # fmt: skip


def _obs(n: int, family: str, a: str, b: str) -> Observation:
    payload = {"from": a, "to": b, "given": "rc_refuse"}
    return Observation(
        SCHEMA_VERSION, f"o{n}", family, "transition", payload, "decoy_01", f"s{n}", "shared"
    )


class _Store:
    def __init__(self, chats: list, shared: list) -> None:
        self.chats, self.shared = chats, shared
        self.promoted_round = {o.obs_id: 0 for o in shared}

    def list_conversations(self) -> list:
        return self.chats

    def list_observations(self, status: str) -> list:
        return self.shared


def _item(family: str, n: int, moves: tuple = (A, B, C)) -> Item:
    return Item(f"e{family}{n}", family, tuple(EvalTurn("x", m, frozenset({m})) for m in moves))


def _save(
    tmp_path: Path, chats: list, shared: list, truth: set, families: tuple, **chains: tuple
) -> Path:
    items = [_item(f, n, chains.get(f, (A, B, C))) for f in families for n in range(2)]
    return transcripts.save(tmp_path, "shared_on", 7, 1, _Store(chats, shared), items, truth)


def _values(rows: list, metric: str) -> dict:
    out = {}
    for r in rows:
        if r.metric.partition("@")[0] == metric:
            key, *parts = r.condition.split(";")
            family = next((p[7:] for p in parts if p.startswith("family=")), "")
            out[key, family] = r.value
    return out


def test_one_decoy_half_shared_three_quarters(tmp_path: Path) -> None:
    truth = {(ARREST, A, B), (ARREST, B, C), (ARREST, C, D), (ARREST, D, E)}
    chats = [_chat(1, "decoy_01", ARREST, A, B, C), _chat(2, "decoy_02", ARREST, B, C, D)]
    shared = [_obs(1, ARREST, A, B), _obs(1, ARREST, B, C), _obs(2, ARREST, C, D)]
    rows = paired_rows(_save(tmp_path, chats, shared, truth, (ARREST,)))
    got = _values(rows, "coverage")
    assert got["cov_decoy_best", ARREST] == 0.5
    assert got["cov_decoy_mean", ARREST] == got["cov_decoy_min", ARREST] == 0.5
    assert got["cov_shared", ARREST] == got["cov_pooled", ARREST] == 0.75
    counts = _values(rows, "transitions")
    assert counts["cov_shared_not_best", ARREST] == 1
    assert counts["cov_best_uncorroborated", ARREST] == 0
    assert _values(rows, "p1_pass")["cov_p1_seed", ""] == 1


def test_labels_on_every_row(tmp_path: Path) -> None:
    truth = {(ARREST, A, B)}
    chats = [_chat(1, "decoy_01", ARREST, A, B)]
    path = _save(tmp_path, chats, [_obs(1, ARREST, A, B)], truth, (ARREST,))
    rows = paired_rows(path)
    assert rows and all("simulated, self-authored" in r.condition for r in rows)
    for r in rows:
        assert "OFF" not in r.condition and "ablation" not in r.condition
        if r.condition.startswith(("cov_decoy", "paired_isolated", "paired_difference")):
            assert ISOLATED in r.condition
        if r.metric.startswith("coverage"):
            assert "automatically labelled truth graph" in r.condition
        if r.metric.startswith("next_"):
            assert "memory held fixed" in r.condition
    text = paired_tables(rows)
    assert "not a separate run" in text and "Demonstration on one seed" in text
    assert "not measured" not in text


def test_family_rule_fails_where_the_whole_graph_passes(tmp_path: Path) -> None:
    truth = {(ARREST, A, B), (ARREST, B, C), (OTHER, A, B), (OTHER, B, C)}
    chats = [
        _chat(1, "decoy_01", ARREST, A, B, C),
        _chat(2, "decoy_02", OTHER, A, B, C),
        _chat(3, "decoy_03", ARREST, A, B),
    ]
    # Shared: 3 of 4 over the whole graph, above any one decoy (2 of 4). In fam_digital_arrest
    # it holds 1 of 2, below the best decoy's 2 of 2.
    shared = [_obs(1, ARREST, A, B), _obs(2, OTHER, A, B), _obs(2, OTHER, B, C)]
    rows = paired_rows(_save(tmp_path, chats, shared, truth, (ARREST, OTHER)))
    p1 = _values(rows, "p1_pass")
    assert p1["cov_p1", ARREST] == 0 and p1["cov_p1", OTHER] == 0  # OTHER only ties: 2 and 2
    assert p1["cov_p1_seed", ""] == 0
    assert "FAIL" in paired_tables(rows)


def test_isolated_decoy_scored_on_its_own_families(tmp_path: Path, capsys) -> None:
    truth = {(ARREST, A, B), (OTHER, A, B)}
    chats = [_chat(1, "decoy_01", ARREST, A, B, C), _chat(2, "decoy_02", OTHER, A, D, E)]
    path = _save(tmp_path, chats, [], truth, (ARREST, OTHER), **{OTHER: (A, D, E)})
    rows = paired_rows(path)
    top1 = {r.condition.split(";")[0]: r.value for r in rows if r.metric == "next_top1"}
    # Each decoy's chat follows its own family's script, so on its own items it is always right;
    # over all items the decoy that never met the family is averaged in.
    assert top1["paired_isolated"] == 1
    assert top1["paired_isolated"] > top1["paired_isolated_all"]
    left = _values(rows, "decoys_left_family")
    assert left["cov_left_family", ""] == 0
    main([str(path)])
    assert "Next move" in capsys.readouterr().out


def test_missing_promotion_round_is_refused(tmp_path: Path) -> None:
    store = _Store([_chat(1, "decoy_01", ARREST, A, B)], [_obs(1, ARREST, A, B)])
    store.promoted_round = {}
    path = transcripts.save(tmp_path, "shared_on", 7, 1, store, [], {(ARREST, A, B)})
    with pytest.raises(ValueError, match="promotion round"):
        paired_rows(path)


def _seed_file(tmp_path: Path, seed: int, corroborated: bool) -> Path:
    # Each decoy knows half of C -> D -> E; only the shared memory holds both steps.
    chats = [_chat(1, "decoy_01", ARREST, C, D), _chat(2, "decoy_02", ARREST, D, E)]
    shared = [_obs(1, ARREST, C, D), _obs(2, ARREST, D, E)] if corroborated else []
    items = [_item(ARREST, n, (C, D, E)) for n in range(3)]
    truth = {(ARREST, C, D), (ARREST, D, E)}
    return transcripts.save(tmp_path, "shared_on", seed, 1, _Store(chats, shared), items, truth)


def test_p2_passes_when_every_seed_is_positive(tmp_path: Path) -> None:
    rows = compare_seeds([_seed_file(tmp_path, s, True) for s in (7, 11, 23)])
    got = {r.condition.split(";")[0]: r for r in rows if r.seed == -1}
    assert got["p2_pooled"].value > 0 and got["p2_pooled"].ci_low > 0
    assert "does not cover run-to-run variation" in got["p2_pooled"].condition
    assert got["p2_positive"].value == got["p2_positive"].n == 3
    assert got["p2_sign_p"].value == 0.25
    assert got["p2_pass"].value == 1
    assert "includes families the decoy never met" in got["p2b_pooled"].condition
    text = paired_tables(rows)
    assert "Positive in 3 of 3 seeds" in text and "P2: PASS" in text
    assert "no pass bar" in text
    # The one use of the word is the review's own sentence that no such run was made.
    assert text.count("ablation") == 1 and "ablation in which" in text and "OFF" not in text
    assert not any("ablation" in r.condition for r in rows)


def test_p2_one_negative_seed_fails_with_the_fixed_wording(tmp_path: Path) -> None:
    rows = compare_seeds([_seed_file(tmp_path, s, s != 23) for s in (7, 11, 23)])
    text = paired_tables(rows)
    assert "Positive in 2 of 3 seeds" in text
    assert "P2: No measurable difference at this size" in text and "PASS" not in text
    assert "5 of 6" not in text


def test_five_of_six_supports_no_claim(tmp_path: Path) -> None:
    seeds = (7, 11, 23, 31, 47, 59)
    text = paired_tables(compare_seeds([_seed_file(tmp_path, s, s != 59) for s in seeds]))
    assert "5 of 6 supports no claim" in text and "p = 0.219" in text
    assert _sign_p(6, 6) == 0.03125
