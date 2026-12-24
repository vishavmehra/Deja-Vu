# Déjà Vu: shared memory against scams

Scammers repeat one script. Each victim hears it for the first time. Déjà Vu is built so that decoy agents hear the script first, store it in shared [Meko](https://docs.mekodata.ai) memory as persuasion moves, and give that memory to the next person who forwards a suspicious chat.

**One decoy learns one branch. Only the shared memory knows the whole script.**

Built for ContextCon: Remember Everything (HackerEarth, sponsor Yugabyte). Primary track: Challenge 3, "Remember the Attacker". Demo video: not yet recorded.

## Contents

[Status](#status) · [What is simulated](#what-is-simulated) · [What it does](#what-it-does) · [Architecture](#architecture) · [How Meko is used](#how-meko-is-used) · [Safety design](#safety-design) · [Setup](#setup) · [Results](#results) · [Tests](#tests-and-guardrails) · [Prior work](#what-exists-elsewhere) · [Limits](#limits-and-known-issues) · [Next](#what-is-next)

## Status

As of 2026-12-25. Please read this before anything else.

| Area | State |
| --- | --- |
| Core logic: move taxonomy, script model, alignment, coverage, entity patterns, fixed replies | Implemented, unit-tested |
| Agents, Meko adapter, LLM adapters, simulator, benchmark, API | Implemented, tested offline against stand-ins |
| Web console and check form | Implemented, with a sample-data mode |
| Anything against live Meko | **Not yet run** |
| Benchmark numbers | **None exist** |
| Move tagger | Trained only on a small synthetic seed set. Not calibrated on real data |
| Detection | The checker abstains with a normal no-match when it has no genuine-contact model with data to compare against. With the current seed-set tagger this is the common outcome. **No detection number has been measured** |
| Real gold set | **Empty** |

"Implemented" means the code and its tests exist. It does not mean it has worked end to end.

## What is simulated

> - **The scammers are simulated.** They are software agents that play hidden scripts.
> - **The scripts are self-authored.** An isolated model session wrote them, without the move list or project files. The builders never read them. Results on them are labelled "simulated, self-authored".
> - **The system is told the scam type; it does not discover it.** The family label on each simulated session comes from the hidden script's type.
> - **Coverage ground truth is tagger-labelled.** The "true" script graph used to score coverage is labelled by our own tagger, not by people.
> - **No real person, phone number or account is ever contacted.** Decoys never follow a link, call a number or pay.
> - The hidden scripts, the seed data and the trained tagger are **not in this repository**. See [what you need to bring](#what-you-need-to-bring).

## What it does

A scam call centre trains its staff from a manual. Phone numbers and bank accounts change often. The script changes slowly. Déjà Vu remembers the script.

<!-- figures to be added after source check -->

1. **Decoys engage.** Each decoy reacts differently on purpose: comply, question, refuse, stall, ask to verify, or mention family.
2. **Turns become moves.** A local tagger labels each scammer turn with 12 persuasion moves such as "claims authority", "isolates" or "demands payment". The system reasons about moves, not words.
3. **A second witness is required.** A private observation becomes shared only when a different decoy, talking to a different scammer identity, saw the same thing. One scammer identity can get at most 10 conversations promoted per day.
4. **The next reaction is aimed.** A strategist picks the reactions most likely to reveal unmapped branches.
5. **A person checks a chat.** The pasted text is tagged, compared with scam families and with models of genuine contacts, and answered with a fixed sentence.

A matched reply in English starts like this:

```text
Stop replying. Do not pay.
This matches a known scam pattern. Tell a family member now.
```

It may add what came next in other chats like it. When nothing matches, it says it cannot confirm, and still says not to pay or share codes.

## Architecture

There are two planes. The **learning plane** may use a language model. The **checking plane** never does. Agents do not call each other: they read and write shared state in Meko, and nothing else passes between them.

```mermaid
flowchart TB
    subgraph LEARN["Learning plane (may use a language model)"]
        SIM["Simulated scammer"] <--> DECOY["Decoy"]
        CART["Cartographer"]
        VERI["Verifier"]
        STRAT["Strategist"]
        TRACE["Tracer"]
        LIB["Librarian"]
        AUD["Auditor"]
    end
    MEKO[("Meko shared memory")]
    subgraph CHECK["Checking plane (no language model)"]
        FORM["Check form"] --> API["API"] --> CHK["Checker"]
    end
    DECOY <--> MEKO
    CART <--> MEKO
    VERI <--> MEKO
    STRAT <--> MEKO
    TRACE <--> MEKO
    LIB <--> MEKO
    AUD <--> MEKO
    CHK <--> MEKO
    CONSOLE["Read-only console"] --> API
    API -. "reads" .-> MEKO
```

A small runner (`orchestrate/runner.py`) starts the agents in a fixed order and hands each decoy its simulated counterpart. It passes no data from one agent to another.

| Layer | Owns | Rule |
| --- | --- | --- |
| `core/` | Taxonomy, script model, alignment, coverage, entity patterns, replies, thresholds | Pure: no network, clock, environment or disk |
| `tagger/` | Text turn to move probabilities | Local multilingual encoder plus a scikit-learn head |
| `adapters/meko/` | Every Meko call | The only place that names Meko tools |
| `adapters/llm/` | Every language model call (Meta, Nebius, Google) | Never imported by `core/` or the checker |
| `agents/` | One job each | No agent imports another |
| `orchestrate/` | Starting agents | No logic, no data passing |
| `sim/` | Simulated scammers | Agents never import it |
| `bench/` | Experiments and numbers | Real and simulated rows stay apart |
| `api/` | Thin HTTP layer | No business logic |
| `web/` | Console and check form | Read-only views |

**Stack:** Python 3.11+, numpy, scikit-learn, sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`, Apache-2.0), PyTorch (CPU), FastAPI, httpx, Vite, React, TypeScript.

## How Meko is used

**Everything in this table is implemented from the public docs. Live verification is pending.**

| Meko part | Agent | What happens | Module |
| --- | --- | --- | --- |
| Conversations | Decoy | Each decoy session is saved as one conversation. The whole transcript is one turn, to save quota | `agents/decoy.py`, `adapters/meko/live.py` |
| Private memory | Cartographer | One memory per unverified observation | `agents/cartographer.py`, `adapters/meko/_live_memory.py` |
| Shared memory (promote) | Verifier | `memory_promote` after corroboration. If Meko does not promote an id, a new shared memory is written instead | `agents/verifier.py` |
| Search | Checker, benchmark | `context_search`, queried with move names, never with the person's words, to pick candidate families | `agents/checker.py` |
| Artifacts | Librarian, Tracer | Versioned playbooks and evidence packets | `agents/librarian.py`, `agents/tracer.py` |
| Decision traces | Decoy, verifier, strategist, tracer, librarian, checker; auditor reads | Structured records, plus one conversation turn per batch carrying `reasoning` and `plan` | `adapters/meko/_live_tables.py`, `agents/auditor.py` |
| Learning signals | Strategist | **Computed by us** from stored edge counts. Meko's self-learning tools are not used | `agents/strategist.py`, `core/coverage.py` |
| Knowledge base | None yet | The adapter can upload a document, but no agent uses it | `adapters/meko/live.py` |

Where Meko's documented surface differs from what we first assumed, we fall back openly:

- **No SQL tool.** Tables (families, edges, assignments, entities, benchmark rows) are stored as batched structured records in Meko memory and aggregated on the client.
- **Private memory is per account, not per agent.** All our agents share one key, so Meko does not hide one decoy's notes from another. Our search applies a status filter to private observations. That is the only separation: it is not access control, and other reads are not restricted.
- **Traces are read from our own records**, not from a Meko trace API.

### "Why was this flagged?"

1. Each check returns a `check_id`.
2. The checker stores the verdict, the tagged moves, the gate values and the ids of the supporting shared observations. It does not store the forwarded text.
3. `python -m agents.auditor <check_id>` prints the explanation, and the console's Trace view shows it. Both need live Meko.

## Safety design

These are properties of the code, several of them enforced by contract tests.

- **The checking path has no language model.** Prompt injection has nothing to inject into.
- **Only fixed, reviewed sentences reach a person.** They live in `core/replies.py`. Nothing is generated.
- **It never says a message is safe or genuine.** A check that fails inside the service returns the fixed "cannot confirm, do not pay" reply. So do requests the API refuses as too large (413), invalid (422) or rate limited (429). If the check form gets no answer within 20 seconds, it shows the same fixed reply itself.
- **The forwarded text is not stored, searched or logged.** It is tagged and then dropped.
- **Entities carry no score.** A payout detail is recorded as "seen in a scam script", with evidence. It is not an accusation and triggers nothing by itself.

## Setup

### What you need to bring

| To do this | Meko key | LLM key | Trained tagger | Simulator scripts |
| --- | --- | --- | --- | --- |
| Run the tests | No | No | No | No |
| Console and check form with sample data | No | No | No | No |
| Seed the genuine-contact models | Yes | No | Yes | No |
| Run a learning round | Yes | Yes (or `--offline`) | Yes | Yes |
| Run the benchmark | Yes | Yes | Yes | Yes |
| API with real matching | Yes | No | Yes | No |

A public clone does not include the trained tagger, its seed data or the simulator scripts. You must supply your own to run the lower rows.

### 1. Install

You need Python 3.11 or newer, and Node.js 20.19+ or 22.12+ for the console. Development has been on Windows. macOS and Linux steps are not yet tested.

```bash
git clone https://github.com/vishavmehra/Deja-Vu.git
cd Deja-Vu
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Install torch first, from the CPU index. The project pins a `+cpu` build. PyTorch does not publish that build tag for macOS, so expect to change the pin in `pyproject.toml` there.

### 2. Test (no keys needed)

```bash
pytest -q
ruff check .
```

Tests that need a trained tagger or gold data are skipped. Live Meko tests are excluded by default.

### 3. See the interface with sample data (no keys needed)

```bash
cd web
npm install
VITE_USE_MOCK=1 npm run dev      # PowerShell: $env:VITE_USE_MOCK="1"; npm run dev
```

Open `http://localhost:5173/` for the console and `http://localhost:5173/check.html` for the check form. Every screen is marked as sample data. The rows are invented for layout and are not results.

### 4. Configure

```bash
cp .env.example .env
```

The code reads environment variables and does **not** load `.env` by itself. Load it in each new shell:

```bash
set -a; . ./.env; set +a
```

```powershell
Get-Content .env | Where-Object { $_ -match '^\w+=.+' } | ForEach-Object { $k, $v = $_ -split '=', 2; Set-Item "env:$k" $v }
```

| Variable | Purpose |
| --- | --- |
| `MEKO_API_KEY` | Your key from Meko |
| `MEKO_DATAPACK_OPS`, `MEKO_DATAPACK_INTEL` | Ids of datapacks you create in Meko |
| `MEKO_DATAPACK_FAM_DIGITAL_ARREST`, `MEKO_DATAPACK_FAM_INVESTMENT` | One per scam family; fall back to the ops datapack |
| `MEKO_DATAPACK_NEGATIVES` | Datapack for the genuine-contact models |
| `LLM_PROVIDER` and `<PROVIDER>_API_KEY` | `meta`, `nebius` or `google` |
| `META_MODEL`, `NEBIUS_MODEL` or `GOOGLE_MODEL` | Model name for your provider |
| `DV_ENTITY_SALT` | Any long random string, used to hash entity values |
| `DV_CONSOLE_KEY` | A secret you choose. Without it every read route of the API is closed |
| `DV_ALLOWED_ORIGINS` | `http://localhost:5173` for the local console |

Leave `DV_ENV` unset or `dev`. The in-memory Meko stand-in refuses to run outside tests, so nothing can pass it off as live.

### 5. Train the tagger

Put your own labelled turns in `data/mine/train.jsonl` and `data/mine/calib.jsonl`, one JSON object per line:

```json
{"text": "Do not tell anyone about this call.", "moves": ["mv_isolate"]}
```

Move names are listed in `core/taxonomy.py`. Then:

```bash
python -m tagger.train --data data/mine
```

The first run downloads the encoder from Hugging Face. Moves with too few calibration examples are printed as uncalibrated.

### 6. Seed the genuine-contact models (Meko key)

The checker compares a chat against genuine contacts too (bank fraud desk, courier, KYC reminder). Without them it always answers "cannot confirm".

Set `MEKO_DATAPACK_NEGATIVES`, then:

```bash
python -m tools.make_negative_set
python -m tools.seed_negatives
```

This seed set is synthetic. It is never counted in a false-alarm figure.

### 7. One learning round (Meko key, LLM key, your scripts)

Put scripts in `sim/scripts/*.json`. Each is a list of stages with `sample_lines` and optional `branches` (`if_the_person`, `go_to`); see `sim/scammer.py`. A file name starting `type_a` (digital arrest) or `type_b` (investment) sets the scam family; otherwise it is guessed from keywords.

```bash
python -m orchestrate.runner --rounds 1 --seed 7
```

A chat cut off by a model failure is saved with the ending `timeout`, and no more chats start in that round. A quota or access refusal from Meko stops the run cleanly.

Add `--offline` to run without a language model (decoys then use canned lines). Other options: `--no-sharing`, `--strategy uniform`, `--run-tag`. Meko's free tier has lifetime quotas, so start with one round.

### 8. Quick benchmark (Meko key, your scripts)

Use an empty datapack. The benchmark refuses a store that already has sessions.

```bash
python -m bench.run --quick --llm --seed 7
```

On live Meko the benchmark needs a real language model and refuses `--offline`: output made without a model is never a result. Each simulated condition and seed is a separate run on its own empty datapack. `python -m bench.run --help` lists the conditions and `--aggregate`.

### 9. API and console against live data

```bash
uvicorn api.main:app --reload
```

At startup the API loads the store and the tagger. Startup takes about 30 s on the development machine and the first check about 0.6 s. Both were measured with the real tagger and an in-memory test store, so no Meko time is included.

In a second shell:

```bash
cd web
npm run dev
```

Type your `DV_CONSOLE_KEY` into the console. The API listens on `http://127.0.0.1:8000`; set `VITE_API_BASE` if yours differs. Check a chat from the form, or:

```bash
curl -X POST http://127.0.0.1:8000/check -H "Content-Type: application/json" -d '{"text":"<pasted chat>","lang":"en"}'
```

`POST /check` is public and rate limited. A successful call returns only `reply` and `check_id`; a refused one returns the fixed `reply` and a `code`. The read routes (`/check/{check_id}/trace`, `/families`, `/families/{id}/graph`, `/memory`, `/bench/latest`) need the `X-Console-Key` header.

## Results

Real and simulated results are reported in separate tables and are never merged.

**Real data (held-out test split)**

| Metric | Move model | Baselines | Sample size |
| --- | --- | --- | --- |
| Next move, top-1 and top-3 | not yet measured | not yet measured | not yet measured |
| False alarms on genuine messages | not yet measured | not yet measured | not yet measured |

**Simulated, self-authored scripts**

| Metric | Guided, shared on | Random, shared on | Shared off |
| --- | --- | --- | --- |
| Unseen share of the script after the last round | not yet measured | not yet measured | not yet measured |
| Next move, top-1 | not yet measured | not yet measured | not yet measured |

**Cost:** context tokens per lookup against a raw-transcript baseline: not yet measured.

## Tests and guardrails

`tests/` holds unit tests for the core, agents, adapters, API and benchmark. `tests/contracts/` turns the project's claims into checks. They fail if:

- one agent imports another, or a model becomes reachable from the check path;
- a reply is built outside `core/replies.py`, or says something reassuring;
- `core/` does I/O, a layer imports across its boundary, or the `POST /check` response model grows beyond `reply` and `check_id`;
- a benchmark row has no `source`, randomness is unseeded, a record has no `schema_version`, or the in-memory store is built outside tests.

A pre-commit hook blocks internal files, data, `.env` and strings that look like secrets:

```bash
cp tools/hooks/pre-commit .git/hooks/pre-commit
```

## Repository layout

```text
core/  tagger/  agents/  adapters/{meko,llm}/   the system (see the layer table)
agents_support/  checks on what a decoy may say
orchestrate/   runner for learning rounds      sim/    simulated scammer (scripts not published)
bench/         experiments and report          api/    FastAPI app
web/           console and check form          tools/  seed scripts, pre-commit hook
tests/         unit, contract and integration tests
```

## What exists elsewhere

Decoy bots that collect scam intelligence already exist commercially, for example Apate.ai and CYBERA. We did not invent decoys.

What this project does differently:

1. The map is given to the person under attack, not only to institutions.
2. Scripts are stored as language-independent sequences of persuasion moves, so a new story is meant to be recognised by its shape.
3. Decoy reactions are chosen to reveal unmapped branches, and coverage is estimated.
4. It targets Indian rails: UPI IDs, collect requests, Indian languages and code-mixing.
5. One shared, auditable memory, where a verdict traces back to evidence.

These are design choices. Their effect has not been measured yet.

## Limits and known issues

- **Nothing has run against live Meko.** Tool behaviour, quotas and limits may differ from the public docs.
- **False alarms are possible.** The alignment statistic can false-alarm on moves a family has never seen.
- **The tagger is uncalibrated** until real gold data exists.
- **A no-match reply is not a clearance.**
- The API loads memory once. Restart it after a learning round to see new data.
- The checker often abstains with the current tagger (see [Status](#status)).
- Scammers are simulated and more consistent than people. Coverage results on them will be optimistic.
- Hindi (including romanised) and English only. Text only, no calls or screenshots.
- Official-advisory replies from the knowledge base are not built.
- Meko's free tier expires artifacts 30 days after last access, and its quotas do not reset.
- The check reads Meko live. A production version would use a signed snapshot.
- Not legally reviewed. **Do not point decoys at real people.**

## What is next

1. Verify every Meko call against a live account.
2. Collect and label a real gold set, then calibrate the tagger.
3. Run the benchmark: shared memory on and off, guided and random.
4. Record the demo.

After the hackathon: legal review before any contact with real scammers, and a pilot with a bank or cyber cell. None of this exists today.

## Licence

MIT. See [LICENSE](LICENSE). The encoder model is downloaded separately under its own Apache-2.0 licence.
