"""Every tunable number (mirrors docs/balance.md). All values initial, to be tuned."""

# --- Tagging and gating (balance.md section 2) ---
# >>> PROTECTED: owner-only. See docs/constraints.md §1
TAG_MIN = 0.50  # a turn counts only if its top move probability exceeds this
GATE_MATCH = 1.20  # minimum per-turn log-likelihood margin for match
GATE_NEAR = 0.80  # lower edge of near_match (logged; replies as match)
PREDICT_MIN = 0.10  # smallest probability for a next move to be named
# <<< PROTECTED
ECE_MAX = 0.10  # largest calibration error per move on the calibration split
TAG_BILINGUAL_TOL = 0.10  # allowed gap between Devanagari and Roman forms

# --- Script model and prediction (section 3) ---
BACKOFF_K1 = 5  # response-class estimate leans on family
BACKOFF_K2 = 10  # family leans on scam class
BACKOFF_K3 = 20  # scam class leans on global
GLOBAL_ALPHA = 1.0  # add-alpha smoothing of the global distribution
CANDIDATE_TOP_N = 20  # search results used to pick candidate families
PREDICT_TOP_K = 3  # number of next moves returned
# Most lines the checker tags per forward; overflow lines are joined into the last kept line.
# Measured idle, real encoder, one CPU thread: 20 short lines 0.7 s, 60 short 1.3 s, 200 short
# 3.95 s; 1 long line (3 sentences) 0.23 s, 20 long 3.94 s, 60 long 5.84 s, 200 long 13.49 s.
# The whole check has CHECK_BUDGET_S, and the store search on the same path has its own deadline.
CHECK_MAX_LINES = 20
# Most sentences the checker tags on top of the whole lines (tagger/split.py); later sentences
# are seen only inside their whole line. The learning plane keeps the larger default.
CHECK_MAX_SENTENCES = 32
# Probability recorded for a move a text rule asserts (core/rules.py). Anything above TAG_MIN
# counts as present; this is not a gate.
RULE_ASSERTED_P = 0.99
DV_CHECK_PER_MINUTE = 10  # global cap on checks per minute, per process (env override in api/)
DV_CHECK_PER_DAY = 40  # global cap on checks per day; resets on restart (env override in api/)
DV_CHECK_PER_CLIENT_MINUTE = 5  # cap per client per minute, below the global cap (env override)
DV_CHECK_PER_CLIENT_DAY = 10  # cap per client per day (env override in api/)
MIN_CONSOLE_KEY_CHARS = 16  # a shorter console key leaves the console routes off
CONSOLE_KEY_FAILS_PER_MINUTE = 10  # wrong console keys per client before lockout

# --- Corroboration, influence and entities (section 4) ---
CORROBORATION_MIN = 2  # independent decoys needed to promote
MAX_INFLUENCE = 10  # sessions per scammer identity per day
PROV_MIN_DECOYS = 2  # provisional tier: decoys that saw the entity
PROV_MIN_NUMBERS = 2  # provisional tier: distinct scammer numbers
PROV_WINDOW_HOURS = 6  # provisional tier: time window
CONFIRM_MIN = 3  # confirmed tier: independent sightings (or a collect request to a decoy)
ENTITY_WINDOW_CHARS = 40  # characters each side of a number that count as near account words

# --- Exploration and experiments (section 5) ---
THOMPSON_ALPHA0 = 1.0  # Beta prior "successes" per arm
THOMPSON_BETA0 = 1.0  # Beta prior "failures" per arm
PROPENSITY_SAMPLES = 200  # draws used to estimate the chance an arm is picked
# Counts use self-normalised inverse-propensity weights (sum to the true number of
# observations), with propensities floored here before dividing (section 7.4).
PROPENSITY_FLOOR = 0.01
DECOYS_PER_ROUND = 6  # parallel reactions per round
SESSIONS_TARGET = 300  # demo and benchmark volume, in total
BOOTSTRAP_SAMPLES = 1000  # resamples for confidence intervals
CI_LEVEL = 0.95  # width of confidence intervals

# --- Latency and retention (section 6) ---
ACK_BUDGET_S = 2  # time to "Received. Checking."
CHECK_BUDGET_S = 5  # end-to-end check, p95, text
TAG_BUDGET_MS = 50  # tagger, per turn, CPU
ALIGN_BUDGET_MS = 100  # alignment of 30 turns against 10 models
CHECK_STORE_BUDGET_S = CHECK_BUDGET_S - 1  # store deadline on the check path, leaves 1 s to tag
RAW_RETENTION_HOURS = 24  # how long raw forwards are kept (P1)
API_PAGE_SIZE = 25  # items per page on the console list routes, to keep responses small
API_RATE_WINDOW_S = 60.0  # sliding window of the per-minute rate limits
API_MAX_CLIENTS = 10_000  # clients tracked; past this the least recently seen is forgotten
# A check on a snapshot (the API's read cache of Meko) older than this starts one background
# refresh and is still answered from it. On demand only: an idle API makes no Meko calls.
STORE_REFRESH_S = 30.0
# A check never judges on a snapshot older than this: it waits for a refresh (the running one,
# if any) inside CHECK_STORE_BUDGET_S, and degrades to the fixed no-match reply only if the
# refresh fails or does not finish in time. A late refresh is kept for the next check.
STORE_MAX_AGE_S = 120.0
# Time limit of one refresh thread. Longer than CHECK_STORE_BUDGET_S, so that a refresh too
# late for the waiting check still serves the next one.
STORE_REFRESH_DEADLINE_S = 30.0
API_MAX_TEXT_CHARS = 10_000  # longest forwarded text, a long pasted chat (web form mirrors it)
# The longest accepted text is under this even when every character is JSON \u-escaped.
API_MAX_BODY_BYTES = 64 * 1024

# --- Learning plane limits (decoy, simulator, runner) ---
# "no number in docs": the value was chosen in code; docs name the limit or nothing at all.
DECOY_MAX_TURNS = 30  # decoy turns when the caller gives no limit (no number in docs)
MAX_QUOTED_CHARS = 2000  # per counterpart message in the prompt (prompts.md INJ-10; no number)
HISTORY_TURNS = 8  # earlier turns per side put in the decoy prompt (no number in docs)
DECOY_REPLY_ATTEMPTS = 2  # draft and one retry, then a canned line (prompts.md rule 2)
MAX_REPLY_CHARS = 300  # decoy reply length (prompts.md decoy validator "length limit"; no number)
MAX_REPLY_SENTENCES = 2  # decoy reply (prompts.md decoy prompt: at most 2 sentences)
SIM_MAX_TURNS = 20  # simulator: scammer messages per conversation (no number in docs)
MAX_STORE_CALLS = 5000  # runner stops and asks after this many Meko calls (performance.md 4.6)
SIM_MAX_SENTENCES = 3  # per model-written scammer message; the code enforces it, not the model
SIM_REPUSH_LIMIT = 2  # simulator: re-pushes of one stage after an off-script reply, then it leaves
SIM_BRANCH_VOTES = 3  # simulator: model calls per branch decision; strict majority wins

# --- Adapters (Meko client and store, language-model transport) ---
MEKO_ATTEMPTS = 3  # tries per Meko request when no deadline is set; under one there is one try
MEKO_MEMORY_PAGE = 100  # memories per listing page; the real maximum is unverified (U-05)
MEKO_CONVERSATION_PAGE = 200  # conversations per listing page; maximum unverified (U-05)
MEKO_SEARCH_LIMIT = 20  # results per search; above 10, as table records crowd the bucket
MEKO_HTTP_TIMEOUT_S = 60.0  # one Meko request when no deadline is set
MEKO_CONNECT_TIMEOUT_S = 10.0  # opening the connection to Meko
MEKO_RETRY_BACKOFF_S = 0.5  # first wait before a retry; doubles each time
# Least time between two Meko requests made without a deadline: under the REST per-key limit of
# 60 a minute (scratch/meko-reference.md; the MCP limit is not documented).
MEKO_MIN_CALL_INTERVAL_S = 1.1
# Waits before a read refused with PAT_RATE_LIMITED is asked again, one retry per entry.
MEKO_RATE_LIMIT_WAITS_S = (20.0, 40.0, 60.0)
# Waits between tries of a turn added to a conversation Meko does not know yet (not_found).
MEKO_NEW_CONVERSATION_WAITS_S = (1.0, 2.0, 4.0, 8.0)
MEKO_MAX_FILE_BYTES = 5 * 1024 * 1024  # documented per-file limit; the fake enforces it too
# A 5 MB artifact is about 7 MB of base64, and the MCP envelope may carry it twice.
MEKO_MAX_RESPONSE_BYTES = 32 * 1024 * 1024
MEKO_MAX_ENVELOPE_CHARS = 16_000  # our cap on one table record, so it never grows unbounded
LLM_MAX_RETRIES = 4  # retries after a rate limit or transient server error
LLM_BACKOFF_SECONDS = 2.0  # first retry wait; doubles each time
LLM_MAX_WAIT_SECONDS = 60.0  # longest retry wait, also applied to a server's Retry-After
LLM_TIMEOUT_SECONDS = 60.0  # HTTP timeout of one provider request
LLM_MAX_TOKENS = 2048  # output cap where the provider requires one; covers thinking and the reply
LLM_EFFORT = "low"  # thinking depth on Claude: every reply here is a short JSON object

# --- Tagger (training, sentence splitting, language detection) ---
TAGGER_HEAD_ALPHA = 0.1  # regularisation strength of each logistic unit; initial, untuned
TAGGER_MIN_CALIB_POSITIVES = 5  # below this an isotonic fit is noise; leave raw
TAGGER_LONG_TURN_CHARS = 80  # turns longer than this are also tagged sentence by sentence
TAGGER_MAX_EXTRA_SENTENCES = 64  # cap on extra sentences tagged on the learning plane
TAGGER_MIN_CLAUSE_WORDS = 3  # shortest clause scored alone; shorter ("Sir,") carries no move
TAGGER_MIN_MARKERS = 2  # fewer than this many Hindi words reads as English ...
TAGGER_MIN_SHARE = 0.5  # ... unless they are at least this share of a short text
TAGGER_ENCODE_BATCH = 128  # encoder batch; about 40% faster than 32 on 200 short lines

# --- Benchmark and runner ---
BENCH_ALPHA_MIN_POSITIVES = 10  # fewer positives than this marks a move's agreement as thin
RUNNER_ATTEMPTS = 3  # tries per session before the runner gives up on it
RUNNER_BACKOFF_SECONDS = 30.0  # first wait before retrying a session; doubles each time

# --- Benchmark harness (bench/) ---
BENCH_QUICK_SESSIONS = 20  # sessions of a --quick run, in place of SESSIONS_TARGET
BENCH_QUICK_DECOYS = 5  # most parallel decoys in a --quick run
BENCH_EVAL_PER_FAMILY = 40  # evaluation conversations per scam family
BENCH_QUICK_EVAL_PER_FAMILY = 10  # the same in a --quick run
BENCH_POOLED_NEIGHBOURS = 10  # pooled baseline: turns whose successors vote
# Quota ledger of live benchmark cells (scratch/plan_reduced_bench.md 2 and 4). A "turn" is one
# conversation_add_message call (one saved chat), not one chat message.
BENCH_LEDGER_TURN_CAP = 600  # metered turns the benchmark may spend, all cells together
BENCH_LEDGER_MEMORY_ADD_CAP = 6300  # memory adds, likewise
BENCH_CELL_TURNS = 50  # planned turns of one cell of 36 chats
BENCH_CELL_MEMORY_ADDS = 650  # planned memory adds of one cell
BENCH_LEDGER_HEADROOM = 1.3  # cells of room needed under both caps before a cell starts
BENCH_CELL_CHATS = 36  # chats of a full-size cell; a smaller run (a pilot) is not measured
BENCH_MEASURED_TURN_FACTOR = 1.15  # margin on the turns of the first complete cell
BENCH_MEASURED_MEMORY_ADD_FACTOR = 1.25  # margin on its memory adds
BENCH_RAW_TRANSCRIPTS = 3  # raw-transcript baseline: transcripts put in front of the model
BENCH_TAG_RUNS = 200  # tagger latency samples (performance.md 6)
BENCH_CHECK_RUNS = 20  # timed checks; performance.md 6.2 asks for at least 20
BENCH_ECE_BINS = 10  # probability bins of the expected calibration error
BENCH_SMALL_N = 100  # below this a share is written as a count (evaluation.md 7.4)
# H1 of the reduced benchmark (Addendum 2, kept by Addendum 3): with fewer corroborated
# transitions than this there is nothing to compare, and the cell counts as not held.
BENCH_H1_MIN_CORROBORATED = 5
BENCH_EARLY_ROUND = 6  # a cell is also read at this round (Addendum 2, kept by Addendum 3)

# --- Stress scenario (bench/stress.py) ---
BENCH_STRESS_TURNS = 30  # turns per fragment, one per line
BENCH_STRESS_DEVANAGARI_TURNS = BENCH_STRESS_TURNS // 2  # of those, Hindi in Devanagari
BENCH_STRESS_HINGLISH_TURNS = 8  # of those, Roman Hindi; the rest are English
BENCH_STRESS_MODELS = 10  # scam families plus hard negatives
BENCH_STRESS_CONCURRENT_CHECKS = 3  # checks submitted together in one run
BENCH_STRESS_RUNS = 20  # runs of the scenario; performance.md 6.2 asks for at least 20
BENCH_STRESS_BACKGROUND_DECOYS = 6  # decoys of the learning round running beside the checks
# The injected timeout uses up the whole store deadline.
BENCH_STRESS_INJECTED_TIMEOUT_S = CHECK_STORE_BUDGET_S
BENCH_STRESS_MEMORY_BUDGET_MB = 1536  # tagger process memory budget (performance.md 2.3)
BENCH_STRESS_MAX_EDGE_ROWS = 864  # edge rows per family (performance.md 2.3)

# --- Collector (tools/collect.py, gold-set and hard-negative candidates) ---
COLLECT_MAX_ITEMS = 2000  # most records one run may write
COLLECT_MIN_INTERVAL_S = 2.0  # least time between two requests to one host
COLLECT_TIMEOUT_S = 60.0  # one HTTP request
COLLECT_MAX_BYTES = 50 * 1024 * 1024  # largest response read into memory
COLLECT_REDDIT_PAGE = 100  # posts per listing request (the API's documented maximum)
COLLECT_MIN_DIGITS = 7  # a digit run this long is redacted (phone, account, card)
COLLECT_MAX_STEP_CHARS = 300  # longest paraphrased step: a summary, never a copied article
COLLECT_MAX_QUOTE_WORDS = 25  # longest direct quote kept from a news page
COLLECT_MAX_PAGE_CHARS = 4200  # most page text shown to the reader; never saved

# --- Offline evaluation on reconstructed real cases (bench/cases.py) ---
BENCH_CASES_SEED = 7  # bootstrap seed; resamples and level are BOOTSTRAP_SAMPLES and CI_LEVEL
# Probability a suggested label is given to the script model: all count as present (> TAG_MIN);
# a step's chain move is the most confident one, ties in taxonomy order.
BENCH_CASES_CONFIDENCE_PROB = {"high": 0.9, "medium": 0.7, "low": 0.6}
# Near-duplicate rule for the grouped hold-out: same family and city, incident dates this
# close, and this share of the smaller case's move set found in the other.
BENCH_CASES_NEAR_DAYS = 14
BENCH_CASES_NEAR_OVERLAP = 0.6
BENCH_CASES_OPENING_STEPS = 2  # first steps of a case scored as its opening
BENCH_CASES_ENDING_STEPS = 2  # last steps of a case scored as its ending
BENCH_CASES_MAX_PREFIX = 8  # longest prefix in the family-by-prefix table
BENCH_CASES_MIN_CALLS = 10  # fewer calls than this: "descriptive only", no interval
BENCH_CASES_WITHOUT_CALL = "col-46d9ce0ad64f"  # the long call; verbatim figure also without it

# --- Synthetic turn generator (tools/gen_turns.py, tagger training data) ---
GEN_PER_CELL = 120  # accepted lines per move per language (dataset judge, round 2)
GEN_NONE_PER_LANG = 150  # accepted lines with no move, per language
GEN_GENUINE_PER_LANG = 150  # accepted genuine look-alike messages, per language
GEN_HELDOUT_PER_CELL = 12  # cell size for the held-out writer (extra synthetic test only)
GEN_LINES_PER_CALL = 3  # varied lines asked for per brief, language and writer
GEN_WORKERS = 8  # parallel model calls
GEN_MAX_COST_USD = 6.0  # default cap per provider for the whole task
GEN_OVERLAP_WORDS = 8  # a shared run this long with any real text rejects a line
GEN_NEAR_DUP_JACCARD = 0.8  # word-set overlap at which two lines count as the same
GEN_LENGTH_PERCENTILES = (5, 95)  # of real sender-turn length, per channel
GEN_LENGTH_FALLBACK = (10, 300)  # characters, when no real turns of a channel exist
GEN_DEVANAGARI_SHARE = 0.6  # least Devanagari share of the letters in a Hindi line
GEN_CALIB_SHARE = 0.1  # of briefs, for tagger calibration
GEN_EVAL_SHARE = 0.1  # of briefs, generated dev part (never reported as accuracy)
# Version 2 (tools/gen_v2.py, scratch/judge_setb/verdict.md).
GEN_TODAY_SHARE = 0.3  # of non-urgency writer calls asked to use a time word with no deadline
GEN_V2_KEEP = 2  # accepted lines kept per new brief, language and writer (3 for genuine)
GEN_V2_ROUNDS = 3  # writer rounds for a new brief that has no accepted line yet
GEN_V2_PATTERN_LINES = 60  # accepted lines per language for each false-alarm pattern
GEN_V2_PATTERN_ROUNDS = 3  # writer rounds spent at most to reach that
GEN_V2_HELDOUT_BRIEFS = 4  # least distinct unseen briefs in a refilled held-out cell
GEN_V2_PERSONAL_SHARE = 0.15  # most of the genuine lines that may be personal chatter
GEN_V2_LENGTH_RATIO = 0.93  # no-move median length is brought to this share of the move median
# Version 2.1 (tools/gen_filter.py, scratch/judge_setb/verdict_v2.md).
GEN_V21_HAIKU_V2_WEIGHT = 0.5  # `weight` written on haiku writer-v2 lines; the trainer ignores it
GEN_MIN_TRAIN_CELL = 100  # train-split lines per move and language under which a cell is named
# US dollars per million tokens (input, output). Claude: claude-api skill, cached 2026-12-10.
# Nebius: scratch/model_compare.py, 2026-12-26.
GEN_PRICES_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "zai-org/GLM-5.4": (1.40, 4.40),
}

# --- Response-dependence pilot (tools/pilot_response.py, evaluation only) ---
PILOT_SEED = 7
PILOT_CHATS = 5
PILOT_MIN_SCAMMER_TURNS = 60  # a chat needs this many to be sampled
PILOT_COMMON_CHATS = 5  # a word lower-case in this many chats is not treated as a name
PILOT_SAMPLE_TURNS = 40  # turns per chat checked for capitalised words after redaction
PILOT_CONTEXT_TURNS = 2  # turns before the labelled one shown to the labeller
PILOT_BATCH = 10  # turns per model call
PILOT_MIN_STRIDE = 4  # least distance between two turns of one call, so blindness holds
PILOT_MAX_CHARS = 600  # of one turn in a prompt
PILOT_ROUNDS = 2  # a second round asks again for turns with no label
PILOT_WORKERS = 6  # parallel model calls
PILOT_MAX_USD_NEBIUS = 3.0
PILOT_MAX_USD_ANTHROPIC = 3.0
PILOT_STOP_SHARE = 0.6  # judge: stop if rapport is over this share of turns with a move
PILOT_CLAUDE_MODEL_FOR_BLANK = "claude-haiku-5-5"  # ANTHROPIC_MODEL is blank
# US dollars per million tokens (input, output): as GEN_PRICES_PER_MTOK, plus the Qwen
# price from scratch/model_compare.py, 2026-12-26.
PILOT_PRICES_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10, 0.30),
}
