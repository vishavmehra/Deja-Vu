"""Request and response shapes of `POST /check` (technical-doc section 6.2)."""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

MAX_TEXT_CHARS = 10_000  # a long pasted chat; larger bodies are refused

Lang = Literal["en", "hi", "hi-Latn"]
LANGS = get_args(Lang)
DEFAULT_LANG = "en"  # the checker's own fallback


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    lang: Lang = DEFAULT_LANG
    money_moved: bool = False


class CheckResponse(BaseModel):
    """Nothing else may ever be added: score or family would let a script be tuned (I-5)."""

    model_config = ConfigDict(extra="forbid")

    reply: str
    check_id: str
