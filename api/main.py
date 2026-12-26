"""The thin HTTP API (technical-doc section 6.2): validate, call, return.

`POST /check` is public. Every GET route needs the console key. The forwarded text is handed
to the checker and nowhere else: never logged, stored or echoed by this layer.

A check reads the store's warm snapshot. One older than `config.STORE_REFRESH_S` is refreshed in
the background, on demand. One older than `config.STORE_MAX_AGE_S` is not judged on: the check
waits for the refresh within its store budget, and degrades if that does not bring it up to date.
The
snapshot is a read cache of Meko, not a second store: nothing is kept in it that Meko does not
hold. Every console read still refreshes first (technical-doc 7.4, architecture 8.4).
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from adapters.meko.records import BenchmarkRow
from adapters.meko.store import MekoError, Store, get_store
from agents import checker
from agents.checker import check
from api.deps import (
    BodyLimit,
    GlobalCap,
    RateLimited,
    SecurityHeaders,
    console_key,
    require_console_key,
    store_of,
    take_check,
)
from api.schemas import DEFAULT_LANG, LANGS, CheckRequest, CheckResponse, page_of
from core import config, replies
from core.taxonomy import MOVES
from core.types import to_dict

log = logging.getLogger(__name__)
_flush_lock = threading.Lock()  # the live store's flush is not safe to run twice at once
_refresh_lock = threading.Lock()  # one refresh thread at a time per app
public = APIRouter()
console = APIRouter(dependencies=[Depends(require_console_key)])
SharedStore = Annotated[Store, Depends(store_of)]


@public.post("/check", response_model=CheckResponse)
def post_check(
    body: CheckRequest, request: Request, background: BackgroundTasks, store: SharedStore
) -> CheckResponse:
    if not take_check(request):  # before anything that touches the store
        raise RateLimited(body.model_dump())
    check_id = secrets.token_urlsafe(16)  # unguessable, so deliberately not seeded
    now = datetime.now(UTC).isoformat()
    try:
        with store.purpose("check"), store.deadline(config.CHECK_STORE_BUDGET_S):
            age = store.snapshot_age()
            if age > config.STORE_REFRESH_S:
                refresh = _refresh_in_background(request.app, store)
                if age > config.STORE_MAX_AGE_S:
                    # first thing in the deadline block, so the whole budget is what is left
                    refresh.join(config.CHECK_STORE_BUDGET_S)
            if store.snapshot_age() > config.STORE_MAX_AGE_S:
                # flow 12.1: a degraded check is recorded. `check` does this for its own failures.
                checker.trace_degraded(store, check_id, "StaleSnapshot", body.money_moved, now)
                raise MekoError("snapshot too old", "stale")
            reply, check_id = check(
                body.text,
                body.lang,
                store,
                check_id=check_id,
                money_moved=body.money_moved,
                now=now,
            )
    except Exception as error:
        # The type only: an exception message can quote the forwarded text.
        log.warning("check %s failed: %s", check_id, type(error).__name__)
        lang = body.lang or checker.forward_lang(body.text)
        reply = replies.reply("no_match", None, [], lang, body.money_moved)
    background.add_task(_save, store, check_id)  # runs after the reply has been sent
    return CheckResponse(reply=reply, check_id=check_id)


def _refresh_in_background(app: FastAPI, store: Store) -> threading.Thread:
    """The running refresh of the snapshot, started if there is none. It has its own, longer
    deadline, so a result too late for a waiting check still serves the next one."""

    def refresh() -> None:
        try:
            with store.purpose("check"), store.deadline(config.STORE_REFRESH_DEADLINE_S):
                store.refresh()
        except Exception as error:
            code = getattr(error, "code", "")  # never the message
            log.warning("store not refreshed: %s %s", type(error).__name__, code)

    with _refresh_lock:
        if app.state.refresh is None or not app.state.refresh.is_alive():
            app.state.refresh = threading.Thread(target=refresh, daemon=True)
            app.state.refresh.start()
        return app.state.refresh


def _save(store: Store, check_id: str) -> None:
    """Persist the check's trace. A failure costs the trace for now, never the reply."""
    # Never wait: queued saves would fill the worker threads. Rows stay buffered for the next.
    if not _flush_lock.acquire(blocking=False):
        return
    try:
        with store.purpose("check"):
            store.flush()
    except Exception as error:
        log.warning("check %s not saved: %s", check_id, type(error).__name__)
    finally:
        _flush_lock.release()


@contextmanager
def _console_read(store: Store) -> Iterator[None]:
    """One console request: current state, its calls counted as "console"."""
    # Used inside the route, not as a dependency: the purpose is per thread.
    with store.purpose("console"):
        store.refresh()
        yield


@console.get("/check/{check_id}/trace")
def get_trace(check_id: str, store: SharedStore) -> dict[str, Any]:
    with _console_read(store):
        explained = store.read_trace(f"auditor:explain:{check_id}")
        if explained is not None:
            # The verdict fields the trace view needs sit nested inside the explained trace.
            nested = explained.payload.get("trace", {}).get("verdict", {})
            return {**nested, **explained.payload}
        record = store.read_trace(check_id)  # the checker's trace id is the check id
        if record is None or "verdict" not in record.payload:
            raise HTTPException(404)
        payload = dict(record.payload)
        verdict = payload.pop("verdict")
        known = {o.obs_id: o for o in store.list_observations(include_superseded=True)}
        memories = [to_dict(known[i]) for i in verdict["evidence_obs"] if i in known]
        return {**payload, **verdict, "memories": memories}


def _newest_mass(rows: list[BenchmarkRow], condition: str) -> BenchmarkRow | None:
    """Highest round of the newest run of one condition. Multi-seed means have longer labels."""
    # VERIFY IN MEKO: benchmark rows come back in the order they were written
    mine = [r for r in rows if r.condition == condition and r.metric.startswith("missing_mass@r")]
    if not mine:
        return None
    run = [r for r in mine if r.run_id == mine[-1].run_id]
    return max(run, key=lambda r: int(r.metric.rsplit("r", 1)[-1]))


def _mass_fields(rows: list[BenchmarkRow], family_id: str) -> dict[str, Any]:
    """The family's own figure, else the all-families one. Never computed or filled in here."""
    own = _newest_mass(rows, f"shared_on;family={family_id}")
    row = own or _newest_mass(rows, "shared_on")
    return {
        "missing_mass": row.value if row else None,
        "missing_mass_scope": "family" if own else "all_families",
        "missing_mass_source": row.source if row else None,
    }


@console.get("/families")
def get_families(store: SharedStore, page: Annotated[int, Query(ge=1)] = 1) -> dict[str, Any]:
    with _console_read(store):
        rows = store.list_benchmark_rows(source="simulated")  # never mixed with real (I-8)
        body = page_of(store.list_families(), page, config.API_PAGE_SIZE)
        body["items"] = [  # sessions are read for the families on this page only
            {
                **to_dict(f),
                "sessions": len(store.list_conversations(family=f.family_id)),
                **_mass_fields(rows, f.family_id),
            }
            for f in body["items"]
        ]
        return body


@console.get("/families/{family_id}/graph")
def get_graph(family_id: str, store: SharedStore) -> dict[str, Any]:
    with _console_read(store):
        if family_id not in {f.family_id for f in store.list_families()}:
            raise HTTPException(404)
        edges = store.list_edges(family_id)
        versions = store.list_graph_versions(family_id)
        seen = {move for e in edges for move in (e.from_move, e.to_move)}
        return {
            "family_id": family_id,
            "graph_version": versions[-1].version if versions else 0,
            "moves": [m for m in MOVES if m in seen],
            "edges": [to_dict(e) for e in edges],
        }


@console.get("/memory")
def get_memory(
    store: SharedStore,
    family: str | None = None,
    status: Literal["private", "shared", "quarantined"] | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
) -> dict[str, Any]:
    with _console_read(store):
        rows = store.list_observations(family=family, status=status)
        body = page_of(rows, page, config.API_PAGE_SIZE)
        body["items"] = [to_dict(o) for o in body["items"]]
        return body


@console.get("/bench/latest")
def get_bench(store: SharedStore) -> dict[str, list[dict[str, Any]]]:
    with _console_read(store):
        # One list per source, never merged (I-8).
        return {source: _latest_rows(store, source) for source in ("real", "simulated")}


def _latest_rows(store: Store, source: Literal["real", "simulated"]) -> list[dict[str, Any]]:
    """Rows of the newest run of each condition: one run need not cover every condition."""
    # VERIFY IN MEKO: benchmark rows come back in the order they were written
    rows = store.list_benchmark_rows(source=source)
    newest = {_run_group(r.condition): r.run_id for r in rows}
    return [to_dict(r) for r in rows if r.run_id == newest[_run_group(r.condition)]]


def _run_group(condition: str) -> str:
    """Breakdown rows (per family, per datapack) age out with their condition's newer runs."""
    return re.sub(r";(family=|datapack=|token_savings )[^;]*", "", condition)


def _warm_up(name: str, load: Callable[[], object]) -> None:
    """Pay the slow first load before the first check. A failure never stops startup."""
    try:
        load()
    except Exception as error:  # type only: a message could carry configuration
        log.warning("%s not loaded: %s", name, type(error).__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.store = get_store()  # the fake refuses to be built outside pytest (I-14)
    with app.state.store.purpose("check"):
        _warm_up("store", app.state.store.warm)
    _warm_up("tagger", lambda: checker.get_tagger().tag_many(["warm"]))
    app.state.refresh = None
    app.state.clients = {}
    app.state.key_fails = {}
    app.state.cap = GlobalCap()
    if console_key() is None:  # never the key itself
        log.warning(
            "console routes are off: DV_CONSOLE_KEY is unset or under %d characters",
            config.MIN_CONSOLE_KEY_CHARS,
        )
    yield


def _refused(body: object, status: int, code: str) -> JSONResponse:
    """A refused check still ends in the fixed no-match reply, never in silence."""
    fields = body if isinstance(body, dict) else {}
    lang, text = fields.get("lang"), fields.get("text")
    if lang not in LANGS:  # the language of the forward, when the body got far enough to have it
        lang = checker.forward_lang(text) if isinstance(text, str) else DEFAULT_LANG
    reply = replies.reply("no_match", None, [], lang, fields.get("money_moved") is True)
    return JSONResponse({"reply": reply, "code": code}, status_code=status)


async def _invalid_request(request: Request, error: RequestValidationError) -> Response:
    # the framework's default body would echo the forwarded text
    if request.url.path == "/check":
        return _refused(error.body, 422, "invalid_request")
    return Response(status_code=422)


async def _unreadable_body(request: Request, error: Exception) -> Response:
    """The framework answers 400 to a body it cannot decode, before the route is reached."""
    if request.url.path == "/check":
        return _refused(None, 422, "invalid_request")
    return Response(status_code=400)


async def _rate_limited(request: Request, error: RateLimited) -> JSONResponse:
    return _refused(error.body, 429, "rate_limited")


def _too_large(path: str) -> Response:
    # nothing was parsed, so the language is not known
    return _refused(None, 413, "too_large") if path == "/check" else Response(status_code=413)


async def _store_unavailable(request: Any, error: MekoError) -> JSONResponse:
    """Console routes only: `POST /check` catches everything itself."""
    log.warning("store failed: %s %s", type(error).__name__, error.code)
    return JSONResponse({"detail": "store_unavailable"}, status_code=503)


def create_app() -> FastAPI:
    app = FastAPI(lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(RateLimited, _rate_limited)
    app.add_exception_handler(400, _unreadable_body)
    # a handler for this type runs inside the CORS middleware, so the browser can read it
    app.add_exception_handler(MekoError, _store_unavailable)
    app.add_middleware(BodyLimit, refuse=_too_large)  # added first, so CORS wraps it
    origins = os.environ.get("DV_ALLOWED_ORIGINS", "").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in origins if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Console-Key"],
    )
    app.add_middleware(SecurityHeaders)  # added last, so it covers preflights and refusals too
    app.include_router(public)
    app.include_router(console)
    return app


app = create_app()
