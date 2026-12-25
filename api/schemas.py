"""Shapes of the API: `POST /check` and the paged lists (technical-doc section 6.2)."""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from core import config

Lang = Literal["en", "hi", "hi-Latn"]
LANGS = get_args(Lang)
DEFAULT_LANG = "en"  # for refusals of a body with no forwarded text to read


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=config.API_MAX_TEXT_CHARS)
    lang: Lang | None = None  # None: the checker replies in the language of the forward
    money_moved: bool = False


class CheckResponse(BaseModel):
    """Nothing else may ever be added: score or family would let a script be tuned (I-5)."""

    model_config = ConfigDict(extra="forbid")

    reply: str
    check_id: str


def page_of(rows: list[Any], page: int, size: int) -> dict[str, Any]:
    """The envelope of a paged list (performance.md section 3.4); `page` counts from 1."""
    start = (page - 1) * size
    return {
        "items": rows[start : start + size],
        "page": page,
        "pages": max(1, -(-len(rows) // size)),
    }
