"""Request guards: the shared store, the console key and the check rate limit.

The live store loads its state once per process. A running API therefore does not see what
the learning runner writes afterwards until it is restarted. There is no reload, by choice.

All limits are in memory and per process: a restart resets them. The per-client limit keys on
the peer address, so behind a proxy uvicorn needs `--forwarded-allow-ips` set to the proxy's
address, or every person shares the proxy's one allowance.
"""

from __future__ import annotations

import os
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Header, HTTPException, Request, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from adapters.meko.store import Store

RATE_LIMIT = 10  # checks per client address
RATE_WINDOW_S = 60.0
MAX_CLIENTS = 10_000  # past this the least recently seen client is forgotten
# All clients together. A check costs about 2 searches of a free tier that allows roughly
# 500 to 1,000 for the lifetime of the account, so these are deliberately low.
GLOBAL_PER_MINUTE = 10  # override: DV_CHECK_PER_MINUTE
GLOBAL_PER_DAY = 40  # override: DV_CHECK_PER_DAY
DAY_S = 86_400.0
# The longest accepted text is under this even when every character is JSON \u-escaped.
MAX_BODY_BYTES = 64 * 1024


class RateLimited(Exception):
    """Carries the parsed body, so the refusal can be answered in the person's language."""

    def __init__(self, body: object) -> None:
        super().__init__()
        self.body = body


class GlobalCap:
    """Checks allowed across all clients. Taken only by requests that will reach the store."""

    def __init__(self) -> None:
        self.per_minute = int(os.environ.get("DV_CHECK_PER_MINUTE") or GLOBAL_PER_MINUTE)
        self.per_day = int(os.environ.get("DV_CHECK_PER_DAY") or GLOBAL_PER_DAY)
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            now = time.monotonic()
            while self._hits and now - self._hits[0] >= DAY_S:
                self._hits.popleft()
            last_minute = sum(now - t < RATE_WINDOW_S for t in self._hits)
            if len(self._hits) >= self.per_day or last_minute >= self.per_minute:
                return False
            self._hits.append(now)
            return True


class BodyLimit:
    """Refuse a large body before anything parses it, declared by length or streamed."""

    def __init__(self, app: ASGIApp, refuse: Callable[[str], Response]) -> None:
        self.app = app
        self.refuse = refuse  # given the request path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        too_big = declared.isdigit() and int(declared) > MAX_BODY_BYTES
        body = bytearray()
        more = True
        while more and not too_big:
            message = await receive()
            if message["type"] != "http.request":
                return  # the client went away
            body += message.get("body", b"")
            more = message.get("more_body", False)
            too_big = len(body) > MAX_BODY_BYTES
        if too_big:
            return await self.refuse(scope["path"])(scope, receive, send)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def store_of(request: Request) -> Store:
    return request.app.state.store


def require_console_key(x_console_key: str = Header(default="")) -> None:
    """Closed by default: with no key configured every console route is unavailable."""
    key = os.environ.get("DV_CONSOLE_KEY", "")
    if not key:
        raise HTTPException(503)
    if not secrets.compare_digest(x_console_key.encode(), key.encode()):
        raise HTTPException(401)


async def rate_limit(request: Request) -> None:
    """In memory and per process. Async, so it runs on the event loop and needs no lock."""
    hits: dict[str, deque[float]] = request.app.state.hits
    client = request.client.host if request.client else ""
    now = time.monotonic()
    seen = hits.pop(client, None)
    if seen is None:
        seen = deque()
        if len(hits) >= MAX_CLIENTS:
            del hits[next(iter(hits))]  # first in the dict is the least recently seen
    hits[client] = seen  # reinserted last
    while seen and now - seen[0] >= RATE_WINDOW_S:
        seen.popleft()
    if len(seen) >= RATE_LIMIT:
        try:
            body = await request.json()  # already read and cached by the framework
        except ValueError:
            body = None
        raise RateLimited(body)
    seen.append(now)
