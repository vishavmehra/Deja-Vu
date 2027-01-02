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
    "DV_CHECK_PER_CLIENT_MINUTE": 5,
    "DV_CHECK_PER_CLIENT_DAY": 10,
    "MIN_CONSOLE_KEY_CHARS": 16,
    "CONSOLE_KEY_FAILS_PER_MINUTE": 10,
    "CHECK_STORE_BUDGET_S": 4,
}

# Not in balance.md: learning-plane, tagger and benchmark values moved into core/config.py.
LIMITS = {
    "DECOY_MAX_TURNS": 30,
    "RULE_ASSERTED_P": 0.99,
    "MAX_QUOTED_CHARS": 2000,
    "HISTORY_TURNS": 8,
    "DECOY_REPLY_ATTEMPTS": 2,
    "MAX_REPLY_CHARS": 300,
    "MAX_REPLY_SENTENCES": 2,
    "SIM_MAX_TURNS": 20,
    "MAX_STORE_CALLS": 5000,
    "TAGGER_HEAD_ALPHA": 0.1,
    "TAGGER_MIN_CALIB_POSITIVES": 5,
    "TAGGER_LONG_TURN_CHARS": 80,
    "TAGGER_MAX_EXTRA_SENTENCES": 64,
    "TAGGER_MIN_CLAUSE_WORDS": 3,
    "TAGGER_MIN_MARKERS": 2,
    "TAGGER_MIN_SHARE": 0.5,
    "BENCH_ALPHA_MIN_POSITIVES": 10,
    "RUNNER_ATTEMPTS": 3,
    "API_PAGE_SIZE": 25,
    "SIM_MAX_SENTENCES": 3,
    "MEKO_ATTEMPTS": 3,
    "MEKO_MEMORY_PAGE": 100,
    "MEKO_CONVERSATION_PAGE": 200,
    "MEKO_SEARCH_LIMIT": 20,
    "MEKO_MAX_ENVELOPE_CHARS": 16_000,
    "LLM_MAX_RETRIES": 4,
    "LLM_BACKOFF_SECONDS": 2.0,
    "LLM_MAX_WAIT_SECONDS": 60.0,
    "LLM_TIMEOUT_SECONDS": 60.0,
    "TAGGER_ENCODE_BATCH": 128,
    "RUNNER_BACKOFF_SECONDS": 30.0,
    "BENCH_STRESS_TURNS": 30,
    "BENCH_STRESS_DEVANAGARI_TURNS": 15,
    "BENCH_STRESS_HINGLISH_TURNS": 8,
    "BENCH_STRESS_MODELS": 10,
    "BENCH_STRESS_CONCURRENT_CHECKS": 3,
    "BENCH_STRESS_RUNS": 20,
    "BENCH_STRESS_BACKGROUND_DECOYS": 6,
    "BENCH_STRESS_INJECTED_TIMEOUT_S": 4,
    "BENCH_STRESS_MEMORY_BUDGET_MB": 1536,
    "BENCH_STRESS_MAX_EDGE_ROWS": 864,
    "API_RATE_WINDOW_S": 60.0,
    "API_MAX_CLIENTS": 10_000,
    "API_MAX_TEXT_CHARS": 10_000,
    "API_MAX_BODY_BYTES": 64 * 1024,
    "MEKO_HTTP_TIMEOUT_S": 60.0,
    "MEKO_CONNECT_TIMEOUT_S": 10.0,
    "MEKO_RETRY_BACKOFF_S": 0.5,
    "MEKO_MIN_CALL_INTERVAL_S": 1.1,
    "MEKO_RATE_LIMIT_WAITS_S": (20.0, 40.0, 60.0),
    "MEKO_MAX_FILE_BYTES": 5 * 1024 * 1024,
    "MEKO_MAX_RESPONSE_BYTES": 32 * 1024 * 1024,
    "BENCH_QUICK_SESSIONS": 20,
    "BENCH_QUICK_DECOYS": 5,
    "BENCH_EVAL_PER_FAMILY": 40,
    "BENCH_QUICK_EVAL_PER_FAMILY": 10,
    "BENCH_POOLED_NEIGHBOURS": 10,
    "BENCH_RAW_TRANSCRIPTS": 3,
    "BENCH_TAG_RUNS": 200,
    "BENCH_CHECK_RUNS": 20,
    "BENCH_ECE_BINS": 10,
    "BENCH_SMALL_N": 100,
    "BENCH_H1_MIN_CORROBORATED": 5,
    "BENCH_EARLY_ROUND": 6,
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
