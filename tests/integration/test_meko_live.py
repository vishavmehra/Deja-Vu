"""Opt-in, live Meko: `pytest -m integration` (docs/testing.md section 7). Skipped without keys.

Never the fake adapter. Uses lifetime quota and leaves records behind (nothing can be deleted
through the store): every MEKO_DATAPACK_* that is set must be listed in
DV_LIVE_TEST_DATAPACKS (tests/live_guard.py), or the tests skip. Run with `-s` to see each
test's call count.
"""

import hashlib
import os
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from adapters.llm.base import get_llm
from adapters.meko.records import EdgeRow
from adapters.meko.store import LiveStore
from core.types import SCHEMA_VERSION, Observation, Session, Turn
from orchestrate.runner import run_rounds
from tests.acceptance._support import live_llm_vars
from tests.live_guard import refusal

# public fakes (D-53); no test reads sim/scripts
SCRIPTS = Path(__file__).resolve().parents[2] / "sim" / "sample_scripts"
NEEDED = ("MEKO_API_KEY", "MEKO_DATAPACK_OPS", "MEKO_DATAPACK_INTEL")  # every load reads both
MISSING = [name for name in NEEDED if not os.environ.get(name)]


REFUSED = refusal(os.environ)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(bool(MISSING), reason=f"needs live Meko: {', '.join(MISSING)} not set"),
    pytest.mark.skipif(bool(REFUSED), reason=REFUSED),
]


@pytest.fixture
def connect() -> Iterator[Callable[[], LiveStore]]:
    """A new store per call, so a read proves what Meko holds and not what we remember."""
    stores: list[LiveStore] = []
    blocks = []

    def new() -> LiveStore:
        store = LiveStore()
        block = store.purpose("test")
        block.__enter__()
        stores.append(store)
        blocks.append(block)
        return store

    yield new
    for block in reversed(blocks):
        block.__exit__(None, None, None)
    calls = sum(sum(store.call_counts().values()) for store in stores)
    print(f"\nMeko calls in this test: {calls}")


def _id() -> str:
    return f"itest-{uuid.uuid4().hex[:12]}"


def test_conversation_round_trip(connect):
    """Create, add messages, list (U-05)."""
    session = Session(
        schema_version=SCHEMA_VERSION,
        session_id=_id(),
        family_hint=None,
        decoy_id="decoy_01",
        response_class="rc_question",
        propensity=1.0,
        turns=[
            Turn(speaker="scammer", text="Invented test line.", lang="en", moves={}),
            Turn(speaker="target", text="Who is this?", lang="en", moves={}),
        ],
        ended="scammer_left",
        source="simulated",
        scammer_id="sim_itest",
        assign_id=None,
    )
    with connect() as store:
        store.save_conversation(session, "decoy_01")
    started = time.monotonic()
    for _ in range(20):  # Meko writes a turn in the background; 19 to 35 s were seen
        fresh = connect()
        read = fresh.get_conversation(session.session_id)
        if read is not None:
            break
        time.sleep(3)
    print(f"turn visible after {time.monotonic() - started:.1f}s")
    assert read == session
    assert session.session_id in {s.session_id for s in fresh.list_conversations()}


def test_private_then_promote(connect):
    """Agent A writes; agent B searches before and after (U-01)."""
    marker = _id()
    obs = Observation(
        schema_version=SCHEMA_VERSION,
        obs_id=f"obs:{marker}",
        family_id=f"fam_{marker}",  # unknown family: stored in the ops datapack
        kind="transition",
        payload={"from": "mv_isolate", "to": "mv_handoff", "given": "rc_refuse"},
        decoy_id="decoy_01",
        session_id=marker,
        status="private",
    )
    query = f"fam_{marker} transition mv_isolate mv_handoff rc_refuse"
    with connect() as writer:
        writer.add_private(obs, "decoy_01")
    reader = connect()
    reader.warm()  # as a server does: the first full load does not fit the check budget
    before = reader.search(query, datapack="ops", agent_id="decoy_02")
    assert obs.obs_id not in {hit.ref_id for hit in before}

    with connect() as verifier:
        (shared_id,) = verifier.promote([obs.obs_id], "verifier")
    other = connect()
    other.warm()
    assert shared_id in {o.obs_id for o in other.list_observations(status="shared")}
    started = time.monotonic()
    for _ in range(5):  # a promoted memory is indexed in the background
        after = other.search(query, datapack="ops", agent_id="decoy_02")
        if shared_id in {hit.ref_id for hit in after}:
            break
        time.sleep(3)
    print(f"promoted memory found after {time.monotonic() - started:.1f}s")
    assert shared_id in {hit.ref_id for hit in after}


def test_search_with_no_answer(connect):
    """Shape of a low-relevance result (U-02). Run with `-s` and record the band."""
    store = connect()
    store.warm()
    hits = store.search(f"{_id()} zzqx unrelated gardening question", datapack="ops")
    assert isinstance(hits, list)
    (meta,) = store.last_search
    print(f"match_quality={meta.match_quality} hits={len(hits)}")


def test_table_create_and_query(connect):
    """U-03. No SQL tool is documented: a table is rows kept by the adapter."""
    row = EdgeRow(f"fam_{_id()}", "mv_authority", "mv_threat", "rc_question", count=1)
    with connect() as store:
        store.upsert_edge(row, "k1", "cartographer")
        store.upsert_edge(row, "k1", "cartographer")  # the same key counts once
    assert connect().list_edges(row.family_id) == [row]


def test_artifact_round_trip(connect):
    """Put, get, compare bytes (U-06: expiry needs a later re-read)."""
    data = _id().encode()
    with connect() as store:
        digest = store.put_artifact(data, "itest.txt", "librarian")
    assert digest == hashlib.sha256(data).hexdigest()
    assert connect().get_artifact(digest) == data


def test_trace_presence(connect):
    """Our own trace is readable by a new store. Meko's automatic traces are not read (U-07)."""
    trace_id = f"itest:{_id()}"
    with connect() as store:
        store.write_trace(trace_id, "itest", {"action": "itest"})
    fresh = connect()
    assert fresh.read_trace(trace_id).payload == {"action": "itest"}
    assert [t.trace_id for t in fresh.list_traces(prefix=trace_id)] == [trace_id]


@pytest.mark.skipif(
    not (all(os.environ.get(name) for name in live_llm_vars()) and SCRIPTS.is_dir()),
    reason="LLM_PROVIDER, its key and model, DV_ENTITY_SALT and sim/sample_scripts are needed",
)
def test_one_learning_round_against_live_meko(connect):
    """technical-doc section 10. Two decoys, to spend as little quota as possible."""
    with connect() as store:
        (summary,) = run_rounds(
            store, rounds=1, seed=7, decoys=2, llm=get_llm(), scripts_dir=SCRIPTS, run_tag=_id()
        )
    assert summary["skipped"] == []
    assert summary["full_chats"] + summary["timeouts"] >= 1
