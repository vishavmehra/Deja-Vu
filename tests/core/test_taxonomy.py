from typing import get_args

from core import config, taxonomy
from core.types import Move, ResponseClass


def test_moves_and_response_classes():
    assert len(set(taxonomy.MOVES)) == 12
    assert len(set(taxonomy.RESPONSE_CLASSES)) == 6
    for name in dir(taxonomy):
        if name.startswith("MV_"):
            assert getattr(taxonomy, name) in taxonomy.MOVES
    assert sorted(taxonomy.RC_PRECEDENCE) == sorted(taxonomy.RESPONSE_CLASSES)
    assert taxonomy.RC_PRECEDENCE[0] == "rc_family"


def test_families_have_a_class():
    assert set(taxonomy.FAMILY_CLASS) == set(taxonomy.FAMILIES)


def test_gates_are_ordered():
    assert config.GATE_NEAR < config.GATE_MATCH


def test_ids_carry_prefixes_and_match_the_literal_types():
    assert taxonomy.MOVES == get_args(Move)
    assert taxonomy.RESPONSE_CLASSES == get_args(ResponseClass)
    assert all(m.startswith("mv_") for m in taxonomy.MOVES)
    assert all(r.startswith("rc_") for r in taxonomy.RESPONSE_CLASSES)
