"""Request guards: the shared store, the check caps, the console key and response headers.

All limits are in memory and per process: a restart resets them, and each worker process has
its own. A client is its peer address (IPv6: its /64), so behind a proxy uvicorn needs
`--forwarded-allow-ips` set to the proxy's address, or every person shares one allowance.
"""

from __future__ import annotations

import ipaddress
import os
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Header, HTTPException, Request, Response
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from adapters.meko.store import Store
from core import config

DAY_S = 86_400.0


class RateLimited(Exception):
    """Carries the parsed body, so the refusal can be answered in the person's language."""

    def __init__(self, body: object) -> None:
        super().__init__()
        self.body = body


def _setting(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


class Cap:
    """At most `per_minute` and `per_day` takes in the sliding windows."""

    def __init__(self, per_minute: int, per_day: int) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def full(self) -> bool:
        with self._lock:
            return self._full(time.monotonic())

    def take(self) -> bool:
        with self._lock:
            now = time.monotonic()
            if self._full(now):
                return False
            self._hits.append(now)
            return True

    def _full(self, now: float) -> bool:
        while self._hits and now - self._hits[0] >= DAY_S:
            self._hits.popleft()
        last_minute = sum(now - t < config.API_RATE_WINDOW_S for t in self._hits)
        return len(self._hits) >= self.per_day or last_minute >= self.per_minute


class GlobalCap(Cap):
    """Checks allowed across all clients. Taken only by requests that will reach the store.

    The defaults are in `core/config.py`; the environment variable of the same name wins.
    """

    def __init__(self) -> None:
        super().__init__(
            _setting("DV_CHECK_PER_MINUTE", config.DV_CHECK_PER_MINUTE),
            _setting("DV_CHECK_PER_DAY", config.DV_CHECK_PER_DAY),
        )


def client_key(request: Request) -> str:
    """One client: its address; for IPv6 the /64, which one subscriber usually holds whole."""
    host = request.client.host if request.client else ""
    try:
        address = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return host
    if address.version == 4:
        return str(address)
    if address.ipv4_mapped:  # one /64 would hold every IPv4 client
        return str(address.ipv4_mapped)
    return str(ipaddress.ip_network((address, 64), strict=False))


def _cap_of(caps: dict[str, Cap], client: str, make: Callable[[], Cap]) -> Cap:
    cap = caps.pop(client, None)
    if cap is None:
        cap = make()
        if len(caps) >= config.API_MAX_CLIENTS:
            del caps[next(iter(caps))]  # first in the dict is the least recently seen
    caps[client] = cap  # reinserted last
    return cap


_check_lock = threading.Lock()  # one decision over both caps


def take_check(request: Request) -> bool:
    """Count one check. A refusal by either cap uses up nothing of the other."""
    state = request.app.state
    with _check_lock:
        mine = _cap_of(
            state.clients,
            client_key(request),
            lambda: Cap(
                _setting("DV_CHECK_PER_CLIENT_MINUTE", config.DV_CHECK_PER_CLIENT_MINUTE),
                _setting("DV_CHECK_PER_CLIENT_DAY", config.DV_CHECK_PER_CLIENT_DAY),
            ),
        )
        return not mine.full() and state.cap.take() and mine.take()


class BodyLimit:
    """Refuse a large body before anything parses it, declared by length or streamed."""

    def __init__(self, app: ASGIApp, refuse: Callable[[str], Response]) -> None:
        self.app = app
        self.refuse = refuse  # given the request path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        too_big = declared.isdigit() and int(declared) > config.API_MAX_BODY_BYTES
        body = bytearray()
        more = True
        while more and not too_big:
            message = await receive()
            if message["type"] != "http.request":
                return  # the client went away
            body += message.get("body", b"")
            more = message.get("more_body", False)
            too_big = len(body) > config.API_MAX_BODY_BYTES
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


def console_key() -> str | None:
    """The configured key, or None when it is unset or too short to use."""
    key = os.environ.get("DV_CONSOLE_KEY", "")
    return key if len(key) >= config.MIN_CONSOLE_KEY_CHARS else None


async def require_console_key(request: Request, x_console_key: str = Header(default="")) -> None:
    """Closed by default: with no usable key every console route is unavailable.

    Async, so it runs on the event loop and the failure counts need no extra lock.
    """
    key = console_key()
    if key is None:
        raise HTTPException(503)
    fails = _cap_of(
        request.app.state.key_fails,
        client_key(request),
        lambda: Cap(config.CONSOLE_KEY_FAILS_PER_MINUTE, config.API_MAX_CLIENTS),
    )
    if fails.full():  # before comparing, so a locked-out client learns nothing
        raise HTTPException(429)
    if not secrets.compare_digest(x_console_key.encode(), key.encode()):
        fails.take()
        raise HTTPException(401)


class SecurityHeaders:
    """`nosniff` on every response; `no-store` on everything but the check route."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def add(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                if scope["path"] != "/check":
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, add)
