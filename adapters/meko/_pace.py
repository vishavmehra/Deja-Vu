"""Spacing of requests under Meko's per-key rate limit. No tool names."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from core import config


class Pacer:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._free_at = float("-inf")  # when the next request may go

    def wait(self, hold: bool = True) -> None:
        """Take the next slot. `hold=False` goes at once but still uses up a slot."""
        with self._lock:
            now = self._clock()
            start = max(now, self._free_at) if hold else now
            self._free_at = max(self._free_at, start + config.MEKO_MIN_CALL_INTERVAL_S)
        if start > now:
            self._sleep(start - now)
