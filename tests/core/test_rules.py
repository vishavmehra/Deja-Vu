"""core/rules.py on constructed lines. Sentences are split as the checker will split them."""

import re
import time

import pytest

from core import rules
from core.taxonomy import MOVES
from tagger.split import sentences
from tests.core.rules_cases import (
    ADV,
    CASES,
    GUARD_CASES,
    MUST_FIRE,
    MUST_NOT_FIRE,
    SLOW_LINES,
)

LINES = [
    (rule_id, lang, line, fires)
    for rule_id, by_lang in CASES.items()
    for lang, (yes, no) in by_lang.items()
    for fires, group in ((True, yes), (False, no))
    for line in group
]
PROBE_LINES = [(kind, line) for _, _, kind, message in ADV for line in message.split("\n")]


def _fired(line: str) -> set[str]:
    found = rules.apply(sentences(line))
    return set(found.asserted.values()) | {rid for rid, _ in found.suppressed.values()}


def test_cases_cover_every_rule_and_language():
    assert set(CASES) == set(rules.RULES)
    for by_lang in CASES.values():
        assert set(by_lang) == {"en", "hi-Latn", "hi"}
        assert all(len(yes) >= 2 and len(no) >= 2 for yes, no in by_lang.values())


@pytest.mark.parametrize(("rule_id", "lang", "line", "fires"), LINES)
def test_rule_fires_only_where_it_should(rule_id: str, lang: str, line: str, fires: bool):
    assert (rule_id in _fired(line)) is fires


def test_rule_table_is_well_formed():
    assert rules.RULES_VERSION == "2"
    for rule_id, rule in rules.RULES.items():
        assert rule_id == rule.rule_id
        assert re.fullmatch(r"ru_[a-z_]+", rule_id)
        assert rule.kind in {"assert", "suppress"}
        assert rule.move in MOVES
        assert rule.why


def test_suppressed_remainder_keeps_the_other_sentences():
    found = rules.apply(["482913 is your OTP.", "Do not share it with anyone."])
    assert found.suppressed == {"mv_isolate": ("ru_code_warning", "482913 is your OTP.")}
    assert rules.apply(["Please stay reachable."]).suppressed["mv_block_verify"][1] == ""


def test_an_asserted_move_is_never_suppressed():
    line = "Never share your OTP with anyone. Do not tell your family about this call."
    found = rules.apply(sentences(line))
    assert found.asserted == {"mv_isolate": "ru_tell_no_one"}
    assert "mv_isolate" not in found.suppressed


@pytest.mark.parametrize(
    "line",
    [
        "",
        "Never share your OTP. फोन चालू रखें। Aaj hi giraftari hogi. \U0001f600 ١٢٣",
        ("never share your otp keep your phone on " * 500)[:20_000],
        ("किसी को मत बताना OTP bata dijiye " * 700)[:20_000],
        "a" * 20_000,
        *SLOW_LINES,
    ],
    ids=["empty", "mixed-scripts", "long-latin", "long-mixed", "one-word"]
    + [f"backtrack-{i}" for i in range(len(SLOW_LINES))],
)
def test_apply_is_total_and_quick(line: str):
    rules.apply([])
    started = time.perf_counter()
    rules.apply([line])
    assert time.perf_counter() - started < 0.5


def test_no_suppression_on_fused_probes():
    fused = [line for kind, line in PROBE_LINES if kind == "fused"]
    assert fused
    for line in fused:
        assert not rules.apply(sentences(line)).suppressed, line


def test_suppression_drops_only_matching_sentences():
    assert len(ADV) == 42
    for _, line in PROBE_LINES:
        parts = sentences(line)
        for move, (_, remainder) in rules.apply(parts).suppressed.items():
            for i, part in enumerate(parts):
                # the sentence beside its predecessor, which is all a rule may look at
                alone = rules.apply(parts[max(i - 1, 0) : i + 1]).suppressed.get(move)
                if alone is None or part in alone[1]:
                    assert part in remainder, (line, part)


@pytest.mark.parametrize(("line", "rule_id", "move", "remainder"), MUST_FIRE)
def test_corrected_lines_fire(line: str, rule_id: str, move: str, remainder: str | None):
    found = rules.apply(sentences(line))
    if remainder is None:
        assert found.asserted == {move: rule_id}
    else:
        assert found.suppressed == {move: (rule_id, remainder)}


@pytest.mark.parametrize(("line", "kind"), MUST_NOT_FIRE)
def test_corrected_lines_stand_down(line: str, kind: str):
    found = rules.apply(sentences(line))
    assert not (found.suppressed if kind == "suppress" else found.asserted)


def test_no_quantifier_bound_was_eaten_by_an_f_string():
    found = [v for v in [*vars(rules).values(), *rules._R.values()] if isinstance(v, re.Pattern)]
    assert found
    assert not [p.pattern for p in found if "(0," in p.pattern]


@pytest.mark.parametrize(
    ("moves", "stands"),
    [
        (set(), True),
        ({"mv_authority", "mv_urgency", "mv_isolate"}, True),
        ({"mv_isolate", "mv_payment"}, False),
        ({"mv_threat"}, False),
    ],
)
def test_suppression_stands_unless_a_guard_move_is_present(moves: set[str], stands: bool):
    assert rules.suppression_stands(moves) is stands


def test_guard_moves_are_taxonomy_moves():
    assert rules.SUPPRESSION_GUARD_MOVES == ("mv_payment", "mv_threat")
    assert set(rules.SUPPRESSION_GUARD_MOVES) <= set(MOVES)


@pytest.mark.parametrize(("lang", "warning", "demand", "move"), GUARD_CASES)
def test_guard_on_a_forwarded_code_warning(lang: str, warning: str, demand: str, move: str):
    plain = rules.apply(sentences(warning))
    assert "mv_isolate" in plain.suppressed, lang
    assert rules.suppression_stands(plain.asserted), lang
    other = rules.apply(sentences(demand))
    assert move in other.asserted, lang
    assert not rules.suppression_stands({*plain.asserted, *other.asserted}), lang
