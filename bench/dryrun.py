"""Output made without a real language model is never a result.

With the fake model, or with none (offline: canned decoy turns), the harness runs only on the
test fake store, as a dry run: nothing is written and every printed line says so. On any other
store it refuses.
"""

from __future__ import annotations

from collections.abc import Sequence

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


SAMPLE_PREFIX = "sample_"  # the fake scripts shipped so that a clone can run a round


def refuse_sample_scripts(scripts: Sequence) -> None:
    """Sample scripts are stand-ins: a figure made with them would not be a result."""
    if any(s.script_id.startswith(SAMPLE_PREFIX) for s in scripts):
        raise SystemExit(
            "refused: sample scripts (ids starting 'sample_') are loaded; they are fake "
            "stand-ins and may never produce a benchmark number"
        )
