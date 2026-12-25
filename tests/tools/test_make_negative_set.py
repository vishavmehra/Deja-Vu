"""The look-alike rules of docs/content.md section 4.3."""

import random

from core import taxonomy
from tools.make_negative_set import SEED, records

LACKS = {
    "neg_bank_fraud_desk": {"mv_isolate", "mv_block_verify", "mv_payment"},
    "neg_courier_delivery": {"mv_accusation", "mv_threat", "mv_isolate"},
    "neg_kyc_reminder": {"mv_isolate", "mv_block_verify"},
}


def test_look_alikes_lack_what_separates_them() -> None:
    rows = records(random.Random(SEED))
    assert {r["negative_id"] for r in rows} == set(LACKS)
    for row in rows:
        moves = {m for t in row["turns"] for m in t["moves"]}
        assert moves <= set(taxonomy.MOVES), row["conversation_id"]
        assert not moves & LACKS[row["negative_id"]], row["conversation_id"]
        assert row["source"] == "synthetic_seed"
