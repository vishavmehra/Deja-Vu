"""core/config.py mirrors docs/balance.md sections 2 to 6."""

from core import config

# Copied by hand from docs/balance.md: a changed value must be changed in both places.
BALANCE = {
    "TAG_MIN": 0.50,
    "GATE_MATCH": 1.20,
    "GATE_NEAR": 0.80,
    "PREDICT_MIN": 0.10,
    "ECE_MAX": 0.10,
    "TAG_BILINGUAL_TOL": 0.10,
    "BACKOFF_K1": 5,
    "BACKOFF_K2": 10,
    "BACKOFF_K3": 20,
    "GLOBAL_ALPHA": 1.0,
    "CANDIDATE_TOP_N": 20,
    "PREDICT_TOP_K": 3,
    "CORROBORATION_MIN": 2,
    "MAX_INFLUENCE": 10,
    "PROV_MIN_DECOYS": 2,
    "PROV_MIN_NUMBERS": 2,
    "PROV_WINDOW_HOURS": 6,
    "CONFIRM_MIN": 3,
    "THOMPSON_ALPHA0": 1.0,
    "THOMPSON_BETA0": 1.0,
    "PROPENSITY_SAMPLES": 200,
    "PROPENSITY_FLOOR": 0.01,
    "DECOYS_PER_ROUND": 6,
    "SESSIONS_TARGET": 300,
    "BOOTSTRAP_SAMPLES": 1000,
    "CI_LEVEL": 0.95,
    "ACK_BUDGET_S": 2,
    "CHECK_BUDGET_S": 5,
    "TAG_BUDGET_MS": 50,
    "ALIGN_BUDGET_MS": 100,
    "RAW_RETENTION_HOURS": 24,
    "CHECK_MAX_LINES": 20,
    "CHECK_MAX_SENTENCES": 32,
    "DV_CHECK_PER_MINUTE": 10,
    "DV_CHECK_PER_DAY": 40,
}

# Not in balance.md: learning-plane limits, moved from agents/, sim/ and orchestrate/.
LIMITS = {
    "DECOY_MAX_TURNS": 30,
    "MAX_QUOTED_CHARS": 2000,
    "HISTORY_TURNS": 8,
    "DECOY_REPLY_ATTEMPTS": 2,
    "MAX_REPLY_CHARS": 300,
    "MAX_REPLY_SENTENCES": 2,
    "SIM_MAX_TURNS": 20,
    "MAX_STORE_CALLS": 5000,
}


def test_values_match_balance_doc():
    assert {name: getattr(config, name) for name in BALANCE} == BALANCE


def test_gates_are_ordered():
    assert config.GATE_NEAR < config.GATE_MATCH


def test_probability_constants_are_probabilities():
    for name in ("TAG_MIN", "PREDICT_MIN", "ECE_MAX", "PROPENSITY_FLOOR", "CI_LEVEL"):
        assert 0 <= getattr(config, name) <= 1, name


def test_backoff_strengths_are_positive():
    assert min(config.BACKOFF_K1, config.BACKOFF_K2, config.BACKOFF_K3) > 0


def test_learning_plane_limits():
    assert {name: getattr(config, name) for name in LIMITS} == LIMITS
