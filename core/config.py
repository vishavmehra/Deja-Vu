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
DV_CHECK_PER_MINUTE = 10  # global cap on checks per minute, per process (env override in api/)
DV_CHECK_PER_DAY = 40  # global cap on checks per day; resets on restart (env override in api/)

# --- Corroboration, influence and entities (section 4) ---
CORROBORATION_MIN = 2  # independent decoys needed to promote
MAX_INFLUENCE = 10  # promotions per scammer identity per day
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
RAW_RETENTION_HOURS = 24  # how long raw forwards are kept (P1)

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
