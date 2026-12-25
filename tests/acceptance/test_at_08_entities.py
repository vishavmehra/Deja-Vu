"""AT-08 Entity extraction."""

from dataclasses import replace

from adapters.meko.fake import FakeStore
from agents import tracer
from core.entities import hash_value
from core.types import Turn
from tests.acceptance._support import NOW, SALT, script_session

UPI = "toy.holding@dvtest"  # test-only handle: cannot belong to a person
OWN_UPI = "my.own@dvtest"
ORDER = "402918837465"


def test_at_08_upi_from_a_scammer_turn_only(store: FakeStore) -> None:
    """AT-08: "Session with a UPI ID in a scammer turn and an order number -> UPI ID
    extracted and hashed; order number not; target-first values not"."""
    turns = [
        Turn("target", f"Is this about {OWN_UPI}?", "en", {}),
        Turn("scammer", f"Your order number {ORDER} is held. Pay to {UPI}.", "en", {}),
        Turn("scammer", f"Or confirm {OWN_UPI} to me.", "en", {}),
    ]
    session = replace(script_session(1, []), turns=turns)
    store.save_conversation(session, session.decoy_id)
    tracer.run(store, salt=SALT, now=NOW)

    (entity,) = store.list_entities(session.session_id)
    assert (entity.kind, entity.value_hash) == ("upi", hash_value(UPI, SALT))
    rows = str(store.list_entities())
    assert UPI not in rows and OWN_UPI not in rows and ORDER not in rows
