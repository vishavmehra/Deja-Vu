"""bench/paired.py on hand-made transcript files in the format bench.transcripts saves."""

from dataclasses import replace
from pathlib import Path

import pytest

from bench import transcripts
from bench.metrics import EvalTurn, Item
from bench.paired import compare_seeds, main, paired_rows
from bench.paired_rows import H1_CAVEAT, ISOLATED, M_CAVEAT
from bench.readme_tables import paired_tables
from core.types import SCHEMA_VERSION, Observation, Session, Turn

ARREST, OTHER = "fam_digital_arrest", "fam_other"
A, B, C, D, E = "mv_authority", "mv_threat", "mv_isolate", "mv_handoff", "mv_payment"


def _chat(n: int, decoy: str, family: str, *moves: str, at: int = 0) -> Session:
    turns = [Turn("scammer", "x", "en", {m: 0.9}) for m in moves]
    return Session(
        SCHEMA_VERSION, f"s{n}", family, decoy, "rc_refuse", 0.5, turns,
        "timeout", "simulated", f"sc{n}", f"as:s7-r{at}:{decoy}",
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
    ratio = _values(rows, "ratio")["m_ratio", ARREST]
    assert ratio == 1.5  # 3 pooled over 2 held by the best decoy
    assert all(M_CAVEAT in r.condition for r in rows if r.condition.startswith("m_"))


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


def test_isolated_decoy_scored_on_its_own_families(tmp_path: Path, capsys) -> None:
    truth = {(ARREST, A, B), (OTHER, A, B)}
    chats = [_chat(1, "decoy_01", ARREST, A, B, C), _chat(2, "decoy_02", OTHER, A, D, E)]
    path = _save(tmp_path, chats, [], truth, (ARREST, OTHER), **{OTHER: (A, D, E)})
    rows = paired_rows(path)
    top1 = {r.condition.split(";")[0]: r.value for r in rows if r.metric == "next_top1@r01"}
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


MOVES = ("mv_authority", "mv_accusation", "mv_threat", "mv_isolate", "mv_urgency",
         "mv_proof_prop", "mv_handoff", "mv_payment")  # fmt: skip


def _h1_file(tmp_path: Path, agreed_in_truth: bool) -> Path:
    # Five steps both decoys see (corroborated) and one step each that only one decoy sees.
    both, one, other = MOVES[:6], MOVES[5:7], MOVES[6:8]
    chats = [
        _chat(1, "decoy_01", ARREST, *both),
        _chat(2, "decoy_02", ARREST, *both),
        _chat(3, "decoy_01", ARREST, *one),
        _chat(4, "decoy_02", ARREST, *other),
        # Seen by both decoys, under different response classes, and never promoted.
        _chat(5, "decoy_01", ARREST, MOVES[7], MOVES[0]),
        replace(_chat(6, "decoy_02", ARREST, MOVES[7], MOVES[0]), response_class="rc_stall"),
    ]
    steps = list(zip(both, both[1:], strict=False))
    shared = [_obs(1, ARREST, a, b) for a, b in steps]
    shared = [replace(o, obs_id=f"o{i}") for i, o in enumerate(shared)]
    alone = {(ARREST, *one), (ARREST, *other)}
    agreed = {(ARREST, a, b) for a, b in steps}
    truth = agreed if agreed_in_truth else alone
    return _save(tmp_path, chats, shared, truth, (ARREST,))


def test_h1_passes_and_fails(tmp_path: Path) -> None:
    for agreed_in_truth, held in ((True, 1), (False, 0)):
        rows = compare_seeds([_h1_file(tmp_path / str(held), agreed_in_truth)])
        got = {r.condition.split(";")[0]: r for r in rows if ";family=" not in r.condition}
        groups = ("h1_corroborated", "h1_held_back", "h1_one_decoy", "h1_several_decoys")
        assert [got[g].n for g in groups] == [5, 3, 2, 1]
        assert got["h1_held"].value == held
        assert H1_CAVEAT in got["h1_held"].condition
        # Seed 7 is shown and not counted.
        assert "h1_cells" not in got
        assert "demonstration on one seed, not evidence" in got["h1_held"].condition
        text = paired_tables(rows)
        assert ("| held |" in text) == bool(held) and H1_CAVEAT in text and M_CAVEAT in text


def test_h1_too_few(tmp_path: Path) -> None:
    chats = [_chat(1, "decoy_01", ARREST, A, B), _chat(2, "decoy_02", ARREST, A, B)]
    path = _save(tmp_path, chats, [_obs(1, ARREST, A, B)], {(ARREST, A, B)}, (ARREST,))
    assert "too few corroborated transitions to compare" in paired_tables(paired_rows(path))


def _seed_file(
    tmp_path: Path, seed: int, pooling_helps: bool, rounds: int = 1, late: int = 0
) -> Path:
    # Each decoy knows half of C -> D -> E, or both know only the first half.
    second = (D, E) if pooling_helps else (C, D)
    chats = [_chat(1, "decoy_01", ARREST, C, D), _chat(2, "decoy_02", ARREST, *second, at=late)]
    items = [_item(ARREST, n, (C, D, E)) for n in range(3)]
    truth = {(ARREST, C, D), (ARREST, D, E)}
    store = _Store(chats, [])
    return transcripts.save(tmp_path, "shared_on", seed, rounds, store, items, truth)


def test_h2_counts_cells_without_significance(tmp_path: Path) -> None:
    rows = compare_seeds([_seed_file(tmp_path, s, s != 23) for s in (7, 11, 23)])
    got = {r.seed: r.value for r in rows if r.condition.startswith("h2_held;")}
    assert got == {7: 1, 11: 1, 23: 0}
    text = paired_tables(rows)
    assert "H2: Held in 1 of 2 cells" in text  # seed 7 is not counted
    assert "No measurable difference at this size" in text
    assert "Forecast recorded now: negative." in text
    assert "Forecast recorded now: below the best decoy in every cell." in text
    assert "sign test" not in text and "PASS" not in text
    assert "ablation" not in text and "OFF" not in text
    assert "A separate run in which decoys are assigned without seeing" in text
    assert not any("ablation" in r.condition for r in rows)


def test_a_long_cell_is_also_read_at_round_6(tmp_path: Path) -> None:
    rows = paired_rows(_seed_file(tmp_path, 11, True, rounds=16, late=10))
    got = {r.metric: r.value for r in rows if r.condition.startswith("h2_held;")}
    assert got == {"held@r06": 0, "held@r16": 1}  # the second half arrives in round 11


def test_cells_of_different_sizes_are_refused(tmp_path: Path) -> None:
    paths = [_seed_file(tmp_path, 11, True), _seed_file(tmp_path, 23, True, rounds=16)]
    with pytest.raises(ValueError, match="different sizes"):
        compare_seeds(paths)
