"""Opt-in, live Meko: `pytest -m integration`. Skipped without a key.

Uses real quota and leaves records behind (nothing can be deleted through the store). Point
MEKO_DATAPACK_* at throwaway datapacks.
"""

import os
import uuid

import pytest

from adapters.meko.store import LiveStore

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
