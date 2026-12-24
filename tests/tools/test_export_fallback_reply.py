"""The check form's local fallback must stay equal to core/replies.py."""

from typing import get_args

from api.schemas import Lang
from core import replies
from tools.export_fallback_reply import LANGS, TARGET, render


def test_generated_file_is_current() -> None:
    assert TARGET.read_text(encoding="utf-8") == render(), (
        "run: python -m tools.export_fallback_reply"
    )


def test_covers_every_language_the_api_accepts() -> None:
    assert LANGS == get_args(Lang)


def test_holds_the_degraded_reply() -> None:
    for money_moved in (False, True):
        assert replies.reply("no_match", None, [], "en", money_moved).split("\n")[0] in render()
