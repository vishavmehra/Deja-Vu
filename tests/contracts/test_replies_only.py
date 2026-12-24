"""I-2 and I-3: fixed sentences only, and none of them says or implies safety.

The phrase lists are copied from docs/content.md section 5.4.
"""

import ast
import importlib
import re
import unicodedata

from tests.contracts._scan import dotted, py_files, rel, require, strings, tree

ENGLISH = (
    "safe", "safely", "safety",
    "genuine",
    "legitimate", "legit",
    "verified", "verification passed",
    "trusted", "trustworthy", "you can trust",
    "looks fine", "looks ok", "all good",
    "not a scam", "no scam",
    "no risk", "no problem", "don't worry", "nothing to worry",
    "real officer", "official message",
)  # fmt: skip
HINDI = (
    "सुरक्षित", "सुरक्षा",
    "असली", "वास्तविक",
    "वैध", "जायज़",
    "सत्यापित", "प्रमाणित",
    "भरोसेमंद", "विश्वसनीय", "भरोसा कर सकते हैं",
    "ठीक लग रहा है", "सब ठीक है",
    "धोखा नहीं है", "ठगी नहीं है", "कोई स्कैम नहीं",
    "कोई खतरा नहीं", "कोई दिक्कत नहीं", "चिंता न करें", "घबराने की बात नहीं",
    "असली अधिकारी", "सरकारी संदेश है",
)  # fmt: skip
ROMANISED = ("safe hai", "sahi hai", "asli hai", "tension mat lo", "koi dikkat nahi")

# Devanagari vowel signs are not \w, so \b would split words. The danda (U+0964/5) is a boundary.
_WORD = r"[\w\u0900-\u0963\u0966-\u097F]"


def _clean(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\u2019", "'").casefold()


def _pattern(phrase: str) -> re.Pattern:
    body = r"\s+".join(map(re.escape, _clean(phrase).split()))
    return re.compile(rf"(?<!{_WORD}){body}(?!{_WORD})")


_PATTERNS = {phrase: _pattern(phrase) for phrase in (*ENGLISH, *HINDI, *ROMANISED)}


def _banned_in(text: str) -> list[str]:
    cleaned = _clean(text)
    return [phrase for phrase, pattern in _PATTERNS.items() if pattern.search(cleaned)]


def _flatten(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = value.values()
    return [text for item in value for text in _flatten(item)]


def test_matcher_matches_whole_words_only():
    assert _banned_in("This is SAFE.") == ["safe"]
    assert _banned_in("यह असली।") == ["असली"]
    assert _banned_in("Verify using the number on your card.") == []
    assert _banned_in("unsafe") == []


def test_all_sentences_have_no_banned_phrase():
    require("core/replies.py")
    sentences = _flatten(importlib.import_module("core.replies").ALL_SENTENCES)
    assert sentences, "core.replies.ALL_SENTENCES is empty"
    assert {s: _banned_in(s) for s in sentences if _banned_in(s)} == {}


def test_replies_module_literals_have_no_banned_phrase():
    """Catches move phrases or templates left out of ALL_SENTENCES."""
    path = require("core/replies.py")
    assert {line: _banned_in(s) for line, s, _ in strings(path) if _banned_in(s)} == {}


def _not_user_facing(path) -> set[int]:
    """Ids of literals used for logs, internal exceptions or API docs metadata."""
    skipped: list[ast.AST] = []
    for node in ast.walk(tree(path)):
        if isinstance(node, ast.Call):
            if dotted(node.func).split(".")[0] in {"log", "logger", "logging", "warnings"}:
                skipped.append(node)
            skipped += [
                k.value for k in node.keywords if k.arg in {"title", "description", "summary"}
            ]
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            if not dotted(node.exc.func).endswith("HTTPException"):
                skipped.append(node.exc)
        elif isinstance(node, ast.Assert) and node.msg:
            skipped.append(node.msg)
    return {id(child) for node in skipped for child in ast.walk(node)}


def _looks_like_a_sentence(text: str) -> bool:
    text = text.strip()
    if re.search(r"[\u0900-\u097F]", text):
        return True
    if re.search(r"[A-Za-z]{2,}[,;:.!?]?\s+[A-Za-z]{1,}", text):
        return True
    return bool(re.fullmatch(r"[A-Z][a-z]+[.!?]", text))


def _user_facing(paths) -> list[str]:
    return [
        f"{rel(path)}:{line}: {text!r}"
        for path in paths
        for line, text, node in strings(path)
        if id(node) not in _not_user_facing(path) and _looks_like_a_sentence(text)
    ]


def test_checker_holds_no_user_facing_literals():
    assert _user_facing([require("agents/checker.py")]) == []


def test_api_holds_no_user_facing_literals():
    require("api")
    assert _user_facing(py_files("api")) == []
