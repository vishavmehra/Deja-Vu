"""Run namespace: several isolated benchmark cells in one set of datapacks, nothing deleted.

`DV_RUN_NS` is read here, once, when the live store is built. The namespace is a field of OUR
stored rows, session records and session titles; Meko knows nothing about it. A store reads only
records of its own namespace: without one, only records that carry none (nothing extra is
written then).

Not covered: artifacts (content addressed), knowledge uploads and Meko's self-learning reports,
which are per datapack. Each observation's searchable memory is not stamped either: search shows
only observations found in our own (filtered) state.
"""

from __future__ import annotations

import os
import re
from typing import Any

# VERIFY IN MEKO: memory_add of identical text from two namespaces gives two separate memories
# VERIFY IN MEKO: conversation_list returns our title unchanged, `@<namespace>` included
RUN_NS_RULE = re.compile(r"[a-z0-9_-]{1,32}")


class Namespaced:
    def __init__(self, *args: Any) -> None:
        ns = os.environ.get("DV_RUN_NS") or None  # blank, as in .env.example: unset
        if ns is not None and not RUN_NS_RULE.fullmatch(ns):
            raise ValueError(f"DV_RUN_NS must be 1 to 32 of [a-z0-9_-], not {ns!r}")
        self._ns = ns
        super().__init__(*args)

    def _stamp(self, record: dict) -> dict:
        return record if self._ns is None else {**record, "ns": self._ns}

    def _visible(self, record: dict) -> bool:
        return record.get("ns") == self._ns

    def _title_prefix(self, base: str) -> str:
        """Other namespaces' conversations are told apart by title, so their turns are not read."""
        return base if self._ns is None else f"{base.rstrip()}@{self._ns} "

    def _session_key(self, session_id: str) -> str:
        """The key reconnects a conversation, so each namespace needs its own."""
        # VERIFY IN MEKO: conversation_create accepts `~` in session_id
        key = f"dv-sess-{session_id}"
        return key if self._ns is None else f"{key}~{self._ns}"
