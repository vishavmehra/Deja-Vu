"""docs/testing.md sections 1 and 7: one learning round against live Meko and a real model.

Writes invented toy chats: point MEKO_DATAPACK_* at packs in
DV_LIVE_TEST_DATAPACKS. The private then
promote, search, table, artifact and trace rows of section 7 are adapter tests and belong
in tests/integration/.
"""

import os
import random
from pathlib import Path

from adapters.llm.base import get_llm
from adapters.meko.store import LiveStore
from orchestrate.runner import run_rounds
from tests.acceptance._support import live, live_llm_vars, write_scripts

pytestmark = live(*live_llm_vars())


def test_one_live_learning_round(tmp_path: Path) -> None:
    """testing.md section 0.1: "Does it work against live Meko?"."""
    tag = f"accept{random.SystemRandom().randrange(10**9)}"
    with LiveStore() as store:
        (summary,) = run_rounds(
            store,
            rounds=1,
            seed=7,
            decoys=2,
            llm=get_llm(),
            scripts_dir=write_scripts(tmp_path),
            salt=os.environ["DV_ENTITY_SALT"],
            run_tag=tag,
        )
    assert summary["skipped"] == []
    ours = [a for a in LiveStore().list_assignments() if tag in a.assign_id]
    assert len(ours) == 2
