from core import config, taxonomy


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
