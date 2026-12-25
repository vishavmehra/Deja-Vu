"""Opt-in, live Meko: `pytest -m integration`. Skipped without a key.

Uses real quota and leaves records behind (nothing can be deleted through the store). Point
MEKO_DATAPACK_* at throwaway datapacks.
"""

import os
import uuid
from pathlib import Path

import pytest

from adapters.llm.base import get_llm
from adapters.meko.store import LiveStore
from orchestrate.runner import run_rounds

SCRIPTS = Path(__file__).resolve().parents[2] / "sim" / "scripts"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (os.environ.get("MEKO_API_KEY") and os.environ.get("MEKO_DATAPACK_OPS")),
        reason="MEKO_API_KEY and MEKO_DATAPACK_OPS are not set",
    ),
]


def test_trace_and_artifact_survive_a_new_store():
    trace_id = f"itest:{uuid.uuid4().hex}"
    store = LiveStore()
    with store:
        store.write_trace(trace_id, "itest", {"action": "itest"})
        digest = store.put_artifact(trace_id.encode(), "itest.txt", "itest")
    fresh = LiveStore()
    assert fresh.read_trace(trace_id).payload == {"action": "itest"}
    assert fresh.get_artifact(digest) == trace_id.encode()


@pytest.mark.skipif(
    not (os.environ.get("LLM_PROVIDER") and os.environ.get("DV_ENTITY_SALT") and SCRIPTS.is_dir()),
    reason="LLM_PROVIDER, DV_ENTITY_SALT and sim/scripts are needed",
)
def test_one_learning_round_against_live_meko():
    """technical-doc section 10. Two decoys, to spend as little quota as possible."""
    with LiveStore() as store:
        (summary,) = run_rounds(
            store,
            rounds=1,
            seed=7,
            decoys=2,
            llm=get_llm(),
            scripts_dir=SCRIPTS,
            run_tag=f"itest-{uuid.uuid4().hex[:8]}",
        )
    assert summary["skipped"] == []
    assert summary["full_chats"] + summary["timeouts"] >= 1
