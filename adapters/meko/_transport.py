"""JSON-RPC (MCP streamable HTTP) over plain `httpx`: retries, handshake, SSE. No tool names.

`MekoClient` supplies the URL and the auth headers.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-06-18"
ATTEMPTS = 3
RETRY_STATUS = {429, 500, 502, 503, 504}
PURPOSES = ("learn", "check", "console", "test")


class MekoError(RuntimeError):
    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(message)
        self.code = code


class Transport:
    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = httpx.Client(transport=transport, timeout=httpx.Timeout(60.0, connect=10.0))
        self._sleep = sleep
        self._session_id: str | None = None
        self._ready = False
        self._next_id = 0
        self.calls: Counter[str] = Counter()  # by tool or REST route
        self.purpose_calls: Counter[tuple[str, str]] = Counter()  # (purpose, tool or route)
        # per thread: the deadline of `bounded`, the label of `purpose`
        self._local = threading.local()

    def close(self) -> None:
        self._http.close()

    @contextmanager
    def purpose(self, name: str) -> Iterator[None]:
        """Calls made by this thread inside the block are counted under `name`
        (docs/performance.md section 4.6)."""
        if name not in PURPOSES:
            raise ValueError(f"unknown purpose {name!r}")
        previous = self.current_purpose
        self._local.purpose = name
        try:
            yield
        finally:
            self._local.purpose = previous

    @property
    def current_purpose(self) -> str | None:
        return getattr(self._local, "purpose", None)

    def _count(self, name: str) -> None:
        default = "test" if "PYTEST_CURRENT_TEST" in os.environ else "learn"
        self.calls[name] += 1
        self.purpose_calls[self.current_purpose or default, name] += 1

    @contextmanager
    def bounded(self, seconds: float) -> Iterator[None]:
        """Calls made by this thread inside the block share one deadline and are never
        retried; running out raises `MekoError`. Outside it: 60 s per request, with retries.
        httpx applies the limit per network phase, so a trickling reply can run over."""
        previous = getattr(self._local, "deadline", None)
        deadline = time.monotonic() + seconds  # a nested block never extends the outer one
        self._local.deadline = deadline if previous is None else min(previous, deadline)
        try:
            yield
        finally:
            self._local.deadline = previous

    def _mcp_url(self) -> str:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def _send(self, method: str, url: str, *, auth: bool = True, **kwargs: Any) -> httpx.Response:
        """Bounded retries with backoff on 429, 5xx and network errors. 403 (quota) is final."""
        headers = {**(self._headers() if auth else {}), **kwargs.pop("headers", {})}
        deadline = getattr(self._local, "deadline", None)
        attempts = ATTEMPTS if deadline is None else 1
        for attempt in range(attempts):
            last = attempt == attempts - 1
            if deadline is not None:
                kwargs["timeout"] = deadline - time.monotonic()
                if kwargs["timeout"] <= 0:
                    raise MekoError("out of time", "timeout")
            try:
                response = self._http.request(method, url, headers=headers, **kwargs)
            except httpx.TransportError as error:
                if last:
                    code = "timeout" if isinstance(error, httpx.TimeoutException) else "network"
                    raise MekoError(f"network error: {type(error).__name__}", code) from None
            else:
                if response.status_code not in RETRY_STATUS or last:
                    return response
            self._sleep(0.5 * 2**attempt)
        raise AssertionError("unreachable")

    def _rpc(self, method: str, params: dict | None = None, notify: bool = False) -> Any:
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self._next_id += 1
            body["id"] = self._next_id
        headers = {"Accept": "application/json, text/event-stream"}
        # VERIFY IN MEKO: whether the server issues an MCP session id (standard MCP headers)
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        if method != "initialize":
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        response = self._send("POST", self._mcp_url(), json=body, headers=headers)
        if response.status_code >= 400:
            code = "session_expired" if response.status_code == 404 else str(response.status_code)
            if "free_tier_limit_reached" in response.text:
                code = "free_tier_limit_reached"
            raise MekoError(f"MCP {method} failed: HTTP {response.status_code} ({code})", code)
        self._session_id = response.headers.get("mcp-session-id", self._session_id)
        if notify:
            return None
        message = _rpc_message(response, body["id"])
        if "error" in message:
            raise MekoError(f"MCP {method} error {message['error'].get('code')}", "rpc")
        return message.get("result", {})

    def _connect(self) -> None:
        if self._ready:
            return
        self._session_id = None  # a half-finished handshake starts over
        self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "deja-vu", "version": "0.1"},
            },
        )
        self._rpc("notifications/initialized", notify=True)
        self._ready = True

    def _request(self, method: str, params: dict) -> Any:
        self._connect()
        try:
            return self._rpc(method, params)
        except MekoError as error:
            if error.code != "session_expired" or not self._session_id:
                raise
        self._session_id, self._ready = None, False
        self._connect()
        return self._rpc(method, params)


def _rpc_message(response: httpx.Response, request_id: int) -> dict:
    """The JSON-RPC reply, from a plain JSON body or an SSE stream."""
    if "text/event-stream" not in response.headers.get("content-type", ""):
        return response.json()
    for event in response.text.replace("\r\n", "\n").split("\n\n"):
        payload = "\n".join(
            line[5:].lstrip() for line in event.split("\n") if line.startswith("data:")
        )
        if payload:
            message = json.loads(payload)
            if message.get("id") == request_id:
                return message
    raise MekoError("MCP stream ended without a reply", "bad_reply")
