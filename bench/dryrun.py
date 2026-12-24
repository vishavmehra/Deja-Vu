"""Output made without a real language model is never a result.

With the fake model, or with none (offline: canned decoy turns), the harness runs only on the
test fake store, as a dry run: nothing is written and every printed line says so. On any other
store it refuses.
"""

from __future__ import annotations

from adapters.llm.base import LLM

LABEL = "dry run, fake model, not a result"


def is_dry_run(llm: LLM | None) -> bool:
    return llm is None or llm.provider == "fake"


def refusal(llm: LLM | None) -> str:
    """The one line printed on refusal, worded like the runner's."""
    what = "offline mode" if llm is None else "the fake language model"
    return f"refused: {what} may not be used with the live store (use --llm)"


def require_test_store(store: object, llm: LLM | None) -> None:
    """Fails closed: any store class other than the test fake counts as live.

    Checked by name because bench/ may not import the fake. Call before any store call.
    """
    if type(store).__name__ != "FakeStore":
        raise RuntimeError(refusal(llm))
