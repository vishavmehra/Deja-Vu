# Déjà Vu: shared memory against scams

**Decoy agents learn the scam script; shared memory warns the next person.**

ContextCon: Remember Everything (HackerEarth, sponsor Yugabyte). Primary track: Challenge 3, "Remember the Attacker". Also relevant: Challenge 7 (show your work) and Challenge 8 (fewer tokens). Demo video: not yet recorded.

## What it is

Scammers repeat one script. Each victim hears it for the first time. Phone numbers and bank accounts change often, but the script changes slowly. Déjà Vu remembers the script.

Decoy agents talk to scammers, and each reacts differently on purpose. What they learn goes into shared [Meko](https://docs.mekodata.ai) memory as sequences of persuasion moves, not words. A person forwards a suspicious chat and gets one instruction, plus what came next in other chats like it.

**One decoy learns one branch. Only the shared memory knows the whole script.**

> **What is simulated**
>
> - **The scammers are simulated.** They are software agents that play hidden scripts.
> - **The scripts are self-authored.** Claude wrote them in an isolated subagent that was not given the move list or any project file. Its brief held public descriptions of scam types and a note on the purpose. No build session has read them. Every result on them is labelled "simulated, self-authored".
> - **The system is told the scam type; it does not discover it.**
> - **Coverage ground truth is tagger-labelled.** The "true" script graph used to score coverage is labelled by our own tagger, not by people.
> - **No real person, phone number or account is ever contacted.** Decoys never follow a link, call a number or pay.

## Contents

[Status](#status) · [Quickstart](#quickstart) · [Architecture](#architecture) · [How Meko is used](#how-meko-is-used) · [Why was this flagged?](#why-was-this-flagged) · [Safety](#safety-design) · [Results](#results) · [Prior work](#what-exists-elsewhere) · [Limits](#limits-and-known-issues) · [Tests](#tests-and-guardrails) · [Full setup](#full-setup) · [How we built it](#how-we-built-it) · [Licence](#licence-and-sources)

## Status

As of 2026-12-26.

| Area | State |
| --- | --- |
| Core logic: move taxonomy, script model, alignment, coverage, entity patterns, fixed replies | Implemented, unit-tested |
| Agents, Meko adapter, language model adapters, simulator, benchmark, API | Implemented, tested offline against stand-ins |
| Web console and check form | Implemented, with a sample-data mode |
| Anything against live Meko or a live language model | Live Meko tests passed 7 of 7 on test datapacks and a real language model has run (2026-12-26) |
| Benchmark numbers | **None exist** |
| Move tagger | Trained only on a synthetic, self-authored seed set. Not calibrated on real data |
| Real gold set | **Empty** |
| Detection | **Not measured** on real data. Known open problems on synthetic data are listed under [Limits](#limits-and-known-issues) |

"Implemented" means the code and its tests exist. It does not mean it has worked end to end.

## Quickstart

**You need a Meko key to check a real chat.** Without any key you can run the tests and browse the interface with invented sample data.

You need Python 3.11 or newer, and Node.js 20.19+ or 22.12+ for the console. Development has been on Windows. macOS and Linux steps are not yet tested. Time on a clean machine has not been measured.

```bash
git clone https://github.com/vishavmehra/Deja-Vu.git
cd Deja-Vu
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q                        # no keys needed
```

Install torch first, from the CPU index, because the project pins a `+cpu` build. PyTorch does not publish that build tag for macOS, so expect to change the pin in `pyproject.toml` there.

Then the interface with sample data:

```bash
cd web
npm install
VITE_USE_MOCK=1 npm run dev      # PowerShell: $env:VITE_USE_MOCK="1"; npm run dev
```

Open `http://localhost:5173/` for the console and `http://localhost:5173/check.html` for the check form. Every screen is marked as sample data. The rows are invented for layout and are not results. For live data see [Full setup](#full-setup).

## Architecture

There are two planes. The **learning plane** may use a language model. The **checking plane** never does. Agents do not call each other: they read and write shared state in Meko, and nothing else passes between them.

```mermaid
flowchart TB
    subgraph LEARN["Learning plane (may use a language model)"]
        SIM["Simulated scammers"] <-->|chat| DECOY["Decoys"]
        CART["Cartographer"]
        VERI["Verifier"]
        STRAT["Strategist"]
        TRACE["Tracer"]
        LIB["Librarian"]
        AUD["Auditor"]
    end
    DECOY <--> MEKO
    CART <--> MEKO
    VERI <--> MEKO
    STRAT <--> MEKO
    TRACE <--> MEKO
    LIB <--> MEKO
    AUD <--> MEKO
    MEKO[("Meko shared memory")]
    MEKO <--> CHK
    subgraph CHECK["Checking plane (no language model)"]
        FORM["Check form"] --> API["API"] --> CHK["Checker"]
        CONSOLE["Read-only console"] --> API
    end
    API -. "console reads" .-> MEKO
```

A small runner (`orchestrate/runner.py`) starts the agents in a fixed order and hands each decoy its simulated counterpart. It passes no data from one agent to another.

| Layer | Owns | Rule |
| --- | --- | --- |
| `core/` | Taxonomy, script model, alignment, coverage, entity patterns, replies, thresholds | Pure: no network, clock, environment or disk |
| `tagger/` | Text turn to move probabilities | Local multilingual encoder plus a scikit-learn head |
| `adapters/meko/` | Every Meko call | The only place that names Meko tools |
| `adapters/llm/` | Every language model call (Google, Meta, Nebius, Anthropic Claude) | Never used by `core/` or the checker |
| `agents/`, `agents_support/` | One job per agent; checks on what a decoy may say | No agent imports another |
| `orchestrate/` | Starting agents | No data passing |
| `sim/` | Simulated scammers and four fake sample scripts | Agents never import it |
| `bench/` | Experiments and numbers | Real and simulated rows stay apart |
| `api/` | Thin HTTP layer | No business logic |
| `web/` | Console and check form | Read-only views |

`tools/` holds the seed-data and check scripts and the pre-commit hook. `tests/` holds unit, contract and integration tests.

**Stack:** Python 3.11+, numpy, scikit-learn, sentence-transformers, PyTorch (CPU), FastAPI, httpx, Vite, React, TypeScript.

### The loop

1. **Decoys engage.** Each follows an assigned reaction: comply, question, refuse, stall, ask to verify, or mention family.
2. **Turns become moves.** A local tagger labels each scammer turn with 12 persuasion moves such as "claims authority", "isolates" or "demands payment".
3. **A second witness is required.** A private observation becomes shared only when a different decoy, talking to a different scammer identity, saw the same thing. Corroboration counts distinct chats. One scammer identity can get at most 10 conversations promoted per day; the rest are quarantined, and a quarantined observation's count is taken back at the next verifier run.
4. **The next reaction is aimed.** A strategist picks the reactions most likely to reveal unmapped branches.
5. **A person checks a chat.** The pasted text is tagged, compared with scam families and with models of genuine contacts, and answered with a fixed sentence. If the person picks no language, the reply language follows the forward: Hindi for Devanagari or romanised Hindi, otherwise English.

A matched reply in English starts like this:

```text
Stop replying. Do not pay.
This matches a known scam pattern. Tell a family member now.
```

It may add what came next in other chats like it. When nothing matches, it says it cannot confirm, and still says not to pay or share codes.

## How Meko is used

**This table describes code first written from Meko's public docs. Live tests on test datapacks passed on 2026-12-26; not every behaviour described here has been checked.**

| Meko part | What we do with it | File |
| --- | --- | --- |
| Conversations | Each decoy session is saved as one conversation. The whole transcript is one turn, to save quota | `agents/decoy.py`, `adapters/meko/live.py` |
| Private memory | One memory per unverified observation | `agents/cartographer.py`, `adapters/meko/_live_memory.py` |
| Shared memory (promote) | `memory_promote` after corroboration. If an id is not promoted, a new shared memory is written instead | `agents/verifier.py` |
| Learning (what is still missing) | A gap becomes a decoy assignment. The strategist asks Meko's self-learning status report for gaps and gives the moves it names a fresh start. Without a report it uses only gaps computed from our stored edge counts | `agents/strategist.py`, `core/coverage.py` |
| Shared memory off (ablation) | Same decoys, no sharing | `bench/experiments.py` |
| Search | A check answers from a warm snapshot of the shared memory held in Meko, refreshed on demand when older than `STORE_REFRESH_S` (30 s). Only when there are more than `CANDIDATE_TOP_N` (20) scam families does it search Meko for candidates (`context_search`, one per family datapack), with move names and never the person's words. Its trace is written to Meko after the reply | `agents/checker.py` |
| Artifacts | Versioned playbooks and evidence packets | `agents/librarian.py`, `agents/tracer.py` |
| Decision traces | Structured records of why. Learning records also get one conversation turn per batch with `reasoning` and `plan`. A public check saves one memory and no turn | `agents/auditor.py`, `adapters/meko/_live_tables.py` |
| Tables (families, edges, observations, entities, benchmark runs) | No SQL tool is documented, so rows are stored as batched tagged memories and aggregated on the client | `adapters/meko/store.py`, `adapters/meko/_live_tables.py` |
| All tool calls | One adapter | `adapters/meko/client.py` |

No official advisories are loaded into Meko's knowledge base yet.

**What the public docs told us, and what we do about it**

- **Private memory is per account, not per agent.** All our agents share one key, so Meko does not hide one decoy's notes from another. Our search applies a status filter to private observations. That is the only separation. It is not access control.
- **Saved conversations are visible to other members of a datapack** through search. Do not share a datapack that holds anything sensitive.
- **Free-tier limits are lifetime, not monthly,** and two official pages give different numbers.

**Still unverified on a live account:** whether stored text comes back byte for byte; how soon a promoted memory becomes searchable; which extra memories Meko extracts on its own from saved turns; which quota figures apply; rate limits for tool calls; and the reply shapes of calls the live tests did not exercise.

## Why was this flagged?

Steps 1 to 4 need live Meko. To see the view without a key, run the console with sample data and select "Open the sample trace".

1. Start the API with a `DV_CONSOLE_KEY` of at least 16 characters (see [Full setup](#full-setup)).
2. Check a chat from the check form or with `POST /check`. Note the `check_id`.
3. Open the console, enter the console key, and open the Trace view (`http://localhost:5173/#/trace/<check_id>`).
4. Read the state, the moves found, the model scores, the rule applied and the supporting memories with the decoys that learned them.

The same record is available from `GET /check/<check_id>/trace` with the `X-Console-Key` header. Each learning round ends with the auditor writing explanations for checks made since the previous round. `python -m agents.auditor <check_id>` also prints one in the terminal.

The checker stores the verdict, the tagged moves, the gate values and the ids of the supporting shared observations. It does not store the forwarded text.

## Safety design

- **The checking path has no language model.** A forwarded message has no model to inject instructions into.
- **Only fixed sentences reach a person.** They live in `core/replies.py`. Nothing is generated.
- **It never says a message is safe or genuine, and it cannot confirm that any message is.** A check that fails inside the service returns the fixed "cannot confirm, do not pay" reply. So do requests the API refuses as too large, invalid or rate limited. If the check form gets no answer within 20 seconds, it shows the same fixed reply itself.
- **A match is a pattern match.** It is not proof that a sender is a criminal.
- **The forwarded text is not stored, searched or logged.** It is tagged and then dropped. Do not paste real personal details into this build.
- **Entities carry no score.** A payout detail is recorded as "seen in a scam script", with evidence. It is not an accusation and triggers nothing by itself.
- **Déjà Vu never contacts anyone first.** A message claiming that Déjà Vu has verified someone is not from this project.
- **The second-witness rule is weaker than it looks in our runs.** Each simulated chat gets a fresh scammer identity, so the "different scammer identity" condition is not exercised by the simulation. With real scammers, identity would be much harder to establish.

## Results

No benchmark has been run. Real and simulated results are reported in separate tables and are never merged.

**Method.** Real data is split by source before training, and the test part is frozen. Intervals are 95% bootstrap intervals over sessions. Zero false alarms in n genuine messages will be reported as an upper bound of about 3/n, never as zero. No labelling has happened yet; this section will state who labelled the gold set. A benchmark run records its commit, seeds, settings and split hashes (`bench/manifest.py`).

**A. Real data (frozen test split)**

| Metric | Move model | Move n-gram | Pooled transcripts | Raw-transcript LLM | n | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| Next move, top-1 | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| Next move, top-3 | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| False alarms on genuine messages, with upper bound | not yet measured | — | — | — | not yet measured | not yet measured |
| Scam fragments detected | not yet measured | — | — | — | not yet measured | not yet measured |
| Tagger macro-F1, English | not yet measured | — | — | — | not yet measured | not yet measured |
| Tagger macro-F1, Hindi | not yet measured | — | — | — | not yet measured | not yet measured |
| Tagger macro-F1, romanised Hindi | not yet measured | — | — | — | not yet measured | not yet measured |

**B. Simulated, self-authored scripts**

| Metric | Guided, shared on | Random, shared on | Isolated decoys (shared off) | n sessions | Seed |
| --- | --- | --- | --- | --- | --- |
| Missing mass after the final round | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| Coverage estimate error against the true script | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| Next move, top-1 | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |

A third set, full conversations from another isolated author (also simulated, self-authored), has not been collected.

### Tokens per lookup

Retrieved text is counted with one tokeniser (`regex-word-punct`, in `bench/metrics.py`) for both systems. The checker calls no language model, so its model tokens are zero by design. That alone would mislead, so context loaded from memory is reported too.

| Per lookup | Déjà Vu | Raw-transcript LLM baseline |
| --- | --- | --- |
| Context tokens retrieved from memory | not yet measured | not yet measured |
| Model tokens | 0 by design | not yet measured |

## What exists elsewhere

Decoy bots that collect scam intelligence already exist commercially, for example Apate.ai and CYBERA. We did not invent decoys.

| What this project does differently | How to check it |
| --- | --- |
| The map is given to the person under attack, not only to institutions | The check form |
| Scripts are stored as language-independent sequences of persuasion moves | `core/taxonomy.py`, `core/align.py` |
| Decoy reactions are chosen to reveal unmapped branches, and coverage is estimated | `agents/strategist.py`, `core/coverage.py` |
| It targets Indian rails: UPI IDs, collect requests, Hindi and code-mixing | `core/entities.py`, `tests/core/test_entities.py` |
| One shared memory where a verdict traces back to evidence | The trace view |

These are design choices. Their effect has not been measured yet.

## Limits and known issues

- **Live running has been tried only on test datapacks.** Behaviour, quotas and limits may differ from the public docs.
- **Scammers are simulated and their scripts are self-authored.** Simulators are more consistent than people, so coverage results on them are an upper bound.
- **The real gold set is empty.** When it exists it will be small, and claims will be limited to what its size supports.
- **The tagger is uncalibrated** until real gold data exists.
- **It raises false alarms on genuine messages and misses scam lines.** Both are known, open problems on synthetic data. Neither has been measured on real data.
- **A no-match reply is not a clearance.**
- **The alignment statistic can also false-alarm** on moves a family has never seen.
- **A patient sender can tune a script** by watching for match against no-match. `match` and `near_match` reply identically and no score is returned, but this does not stop a determined adversary.
- **Decoys can be fed false details.** Requiring a second witness reduces this but does not remove it. No human review tool or bank feed is built.
- Hindi (including romanised) and English only. Text only, no live calls or screenshots.
- A check accepts at most 10,000 characters. By default one client gets 5 checks a minute and 10 a day, inside a total of 10 a minute and 40 a day for everyone. A demo may need these raised.
- The limits are held in memory, per process. A restart resets them. Behind a proxy, start uvicorn with `--forwarded-allow-ips` set to the proxy's address, or everyone shares one allowance.
- **Meko's free quota is small and lifetime.** Public checks add no metered conversation turns. Each saved check trace still costs one memory write, and a check runs a metered context search only when there are more than 20 scam families. On 2026-12-26, on live Meko with small test datapacks, six checks replied in 135 to 276 ms (median 141 ms).
- A check reads a warm snapshot of Meko, refreshed on demand, not Meko itself each time. The snapshot is not signed.
- Official-advisory replies from a knowledge base are not built.
- Meko's free tier expires artifacts 30 days after last access. `python -m tools.touch_artifacts` (Meko key) reads every stored playbook and evidence packet so they stay.
- Not legally reviewed. **Do not point decoys at real people.**

### What is next

1. Verify every Meko call against a live account.
2. Collect and label a real gold set, then calibrate the tagger.
3. Run the benchmark: shared memory on and off, guided and random.
4. Record the demo.

After the hackathon: legal review before any contact with real scammers, and a pilot with a bank or cyber cell. None of this exists today.

## Tests and guardrails

```bash
pytest -q
ruff check .
```

Tests that need a trained tagger or gold data are skipped without them.

`tests/acceptance/` covers acceptance tests AT-01 to AT-12. Passing them offline uses stand-ins and is not a result. Tests that call live Meko are marked `integration` and are left out unless you ask for them. `python -m tools.check_boundaries` checks the layer walls in one command.

`tests/contracts/` turns the project's claims into checks. They fail if:

- one agent imports another, or a language model becomes reachable from the check path;
- a reply is built outside `core/replies.py`, or says something reassuring;
- `core/` does I/O, a layer imports across its boundary, or the `POST /check` response grows beyond `reply` and `check_id`;
- a benchmark row has no `source`, randomness is unseeded, a record has no `schema_version`, or the in-memory store is built outside tests.

A pre-commit hook blocks internal files, data, `.env` and strings that look like secrets:

```bash
cp tools/hooks/pre-commit .git/hooks/pre-commit
```

## Full setup

Do the [Quickstart](#quickstart) first.

### What you need to bring

| To do this | Meko key | Language model key | Trained tagger | Simulator scripts |
| --- | --- | --- | --- | --- |
| Tests (including the sample scripts), and the interface with sample data | No | No | No | No |
| Seed the genuine-contact models | Yes | No | No | No |
| Run a learning round | Yes | Yes | Yes | Sample scripts are included |
| Run the benchmark | Yes | Yes | Yes | Your own |
| API with real matching | Yes | No | Yes | No |

A clone does not include a trained tagger; build one from the synthetic seed set below. It includes four clearly fake sample scripts in `sim/sample_scripts/`, enough to try a learning round. Our hidden scripts are scam text written to sound real, so they are not published. A benchmark needs scripts you write yourself, and you cannot rerun our simulated benchmark exactly.

### 1. Configure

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
| `MEKO_DATAPACK_OPS`, `MEKO_DATAPACK_INTEL` | Ids of datapacks you create in Meko. Both are needed |
| `MEKO_DATAPACK_FAM_DIGITAL_ARREST`, `MEKO_DATAPACK_FAM_INVESTMENT` | One per scam family; the ops datapack is used if unset |
| `MEKO_DATAPACK_NEGATIVES` | Datapack for the genuine-contact models |
| `LLM_PROVIDER` and `<PROVIDER>_API_KEY` | `meta`, `nebius`, `google` or `anthropic` |
| `META_MODEL`, `NEBIUS_MODEL`, `GOOGLE_MODEL` or `ANTHROPIC_MODEL` | Model name for your provider |
| `DV_ENTITY_SALT` | Any long random string, used to hash entity values |
| `DV_CONSOLE_KEY` | A secret you choose, at least 16 characters. If it is unset or shorter, every read route of the API is closed |
| `DV_ALLOWED_ORIGINS` | `http://localhost:5173` for the local console |
| `DV_CHECK_PER_CLIENT_MINUTE`, `DV_CHECK_PER_CLIENT_DAY` | Checks allowed for one client. Default 5 and 10 |
| `DV_CHECK_PER_MINUTE`, `DV_CHECK_PER_DAY` | Checks allowed for all clients together. Default 10 and 40 |

Leave `DV_ENV` unset or `dev`. The in-memory Meko stand-in refuses to run outside tests, so nothing can pass it off as live. `.env.example` lists the optional settings.

### 2. Train the tagger

To try the pipeline, build the synthetic seed set and train on it:

```bash
python -m tools.make_seed_set
python -m tagger.train
# optional (model key): python -m tools.prelabel batch.jsonl --out data/prelabel/batch.jsonl  (move suggestions to correct, not labels)
```

The seed set (`dv-seed-templates-v4`) is synthetic and self-authored: a model wrote the templates in `tools/`. No accuracy claim may rest on it. The first run downloads the encoder from Hugging Face (about 460 MB in our local cache). Moves with too few calibration examples are printed as uncalibrated.

To train on your own labelled turns instead, put them in `<dir>/train.jsonl` and `<dir>/calib.jsonl` and pass `--data <dir>`. One JSON object per line:

```json
{"text": "Do not tell anyone about this call.", "moves": ["mv_isolate"]}
```

Move names are listed in `core/taxonomy.py`.

### 3. Seed the genuine-contact models (Meko key)

The checker compares a chat against genuine contacts too, such as a bank fraud desk, a courier or a KYC reminder. Without them it always answers "cannot confirm".

```bash
python -m tools.make_negative_set
python -m tools.seed_negatives
```

These reference models are synthetic. They are written straight to shared memory from their labels, without the second-witness rule, and are never counted in a false-alarm figure.

### 4. One learning round on the sample scripts

First do steps 1 and 2. Set these in the shell, because `.env` is not loaded automatically: `MEKO_API_KEY`, `MEKO_DATAPACK_OPS`, `MEKO_DATAPACK_INTEL`, `LLM_PROVIDER`, that provider's key and model name, and `DV_ENTITY_SALT`. Use datapacks that hold no hidden-script sessions.

```bash
python -m orchestrate.runner --rounds 1 --scripts-dir sim/sample_scripts
```

**This command has not been run live.** Sample runs are tagged `sample`, are refused by the benchmark, and never produce a reported number. The runner will not put sample and hidden-script sessions in one datapack. To check the samples with no keys:

```bash
python -m pytest tests/sim/test_sample_scripts.py -q
```

For your own scripts, put them in `sim/scripts/*.json` and leave out `--scripts-dir`. Each is a list of stages with `intent`, `sample_lines` and optional `branches` (`if_the_person`, `go_to`); see `sim/scammer.py`. A file name starting `type_a` (digital arrest) or `type_b` (investment) sets the scam family.

Other options: `--seed`, `--no-sharing`, `--strategy uniform`, `--run-tag`, `--max-calls`. Start with one round, because Meko's free quotas do not reset. `--offline` is refused on live Meko. A chat cut off by a model failure is saved as `timeout`, and no more chats start in that round.

### 5. Benchmark (Meko key, language model key, your own scripts)

Use an empty datapack. The benchmark refuses a store that already has sessions, and refuses the sample scripts.

```bash
python -m bench.run --quick --llm --seed 7
python -m bench.stress --seed 7  # stress timings; live Meko only, --help for the background round
```

On live Meko, output made without a language model is never a result, so the benchmark refuses it. Each simulated condition and seed is a separate run on its own empty datapack. `python -m bench.run --help` lists the conditions. `--aggregate` averages the saved seeds and stores the mean rows in the datapack. The `calib` condition measures the calibration split for tuning only and writes `calib_split_real.md`, apart from the test tables.

`--quick` without `--llm` replays the saved transcripts of an earlier run and records nothing. `--recompute` rebuilds every row from the material saved in `scratch/bench_out/` (measurements such as times are copied, not remade) into `scratch/bench_out/replay/`. The benchmark also refuses any store that holds sample sessions.

For the false-alarm figure, put real genuine messages in `data/negatives/` with `"source": "real"`. Synthetic ones are never counted.

### 6. API and console against live data

```bash
uvicorn api.main:app --reload
```

In a second shell:

```bash
cd web
npm run dev
```

Type your `DV_CONSOLE_KEY` into the console. The API listens on `http://127.0.0.1:8000`; set `VITE_API_BASE` if yours differs. Check a chat from the form, or:

```bash
curl -X POST http://127.0.0.1:8000/check -H "Content-Type: application/json" -d '{"text":"<pasted chat>","lang":"en"}'
```

`lang` is optional: `en`, `hi` or `hi-Latn`. `POST /check` is public and rate limited. A successful call returns only `reply` and `check_id`; a refused one returns the fixed `reply` and a `code`. The read routes (`/check/{check_id}/trace`, `/families`, `/families/{family_id}/graph`, `/memory`, `/bench/latest`) need the `X-Console-Key` header. `/families` and `/memory` take `?page=` (from 1, 25 per page) and return `items`, `page` and `pages`.

## How we built it

- Built solo by Vishav Mehra during the hackathon period.
- Planning and design used Claude (Fable and Opus). Implementation used Claude Sonnet subagents, reviewed by the planning session.
- The learning agents can use models from Google, Meta, Nebius or Anthropic Claude. Paid use of Nebius and Claude is approved. A real model has run.
- The seed set, the genuine-contact examples and the sample scripts were written by a model. The hidden scripts were written as described under "What is simulated".
- The checking path uses no language model.

## Licence and sources

The code is MIT licensed. See [LICENSE](LICENSE).

The encoder is [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), pinned at revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, Apache-2.0 according to its model card. It is downloaded from its source and is not redistributed here.

No real transcripts are included or redistributed. When a gold set is collected, its sources will be cited here. This README quotes no external statistics.
