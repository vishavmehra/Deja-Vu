"""Write the fixed sentences the check form shows without an answer from the API.

FALLBACK_REPLY is the checker's degraded reply, built by the same call; REPLY_ACK is shown
while a check is running (docs/flow.md section 9). No sentence is typed into web/.
Run: python -m tools.export_fallback_reply
"""

from __future__ import annotations

import json
from pathlib import Path

from core import replies

LANGS = ("en", "hi", "hi-Latn")  # the languages the form offers
TARGET = Path(__file__).resolve().parents[1] / "web/src/check/fallbackReply.generated.ts"


def render() -> str:
    """The full text of the generated TypeScript file."""
    table = {
        lang: {
            name: replies.reply("no_match", None, [], lang, money_moved)
            for name, money_moved in (("notMoved", False), ("moneyMoved", True))
        }
        for lang in LANGS
    }
    ack = {lang: replies.text("reply_ack", lang) for lang in LANGS}
    body = json.dumps(table, ensure_ascii=False, indent=2)
    ack_body = json.dumps(ack, ensure_ascii=False, indent=2)
    return (
        "// generated from core/replies.py, do not edit\n"
        "// Regenerate: python -m tools.export_fallback_reply\n"
        f"export const FALLBACK_REPLY = {body} as const;\n"
        f"export const REPLY_ACK = {ack_body} as const;\n"
    )


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {TARGET}")
