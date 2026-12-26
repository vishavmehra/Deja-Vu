"""Redact identifiers from collected text before it is saved (docs/evaluation.md section 3).

Deliberately broader than core.entities: losing a harmless number costs nothing, keeping a
real one does. It cannot find people's names or places: a person does that before the file
is used. Placeholders follow the table in docs/evaluation.md section 3.
"""

from __future__ import annotations

import re

from core import config

# The project's own patterns, so a change there reaches the collector too.
from core.entities import _IFSC, _URL, _WALLETS

_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_UPI = re.compile(r"[\w.\-]+@[A-Za-z]{2,64}")  # any handle, not only the listed ones
_HANDLE = re.compile(r"(?<![\w@])@\w{2,}|(?<![\w/])/?u/[\w\-]{3,}")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
# \d also matches Devanagari digits.
_DIGITS = re.compile(rf"\+?\(?\d(?:[ \-.()]{{0,2}}\d){{{config.COLLECT_MIN_DIGITS - 1},}}")


def _number(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    phone = match.group().startswith(("+", "(")) or 10 <= len(digits) <= 11
    return "[PHONE]" if phone else "[ACCOUNT]"


def scrub(text: str) -> str:
    """`text` with links, addresses, ids, handles and long numbers replaced."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _UPI.sub("[UPI]", text)
    text = _URL.sub("[LINK]", text)  # the whole link, so no path or query survives
    text = _HANDLE.sub("[HANDLE]", text)
    for pattern in _WALLETS:
        text = pattern.sub("[ACCOUNT]", text)
    text = _IFSC.sub("[IFSC]", text)
    text = _PAN.sub("[ID]", text)
    return _DIGITS.sub(_number, text)


# --- Names and places (tools/pilot_response.py) ---
# No name recogniser is installed, so this keeps what it knows to be ordinary and replaces
# the rest: a word is ordinary when many different chats write it in lower case. Typos and
# rare words are lost too; a name that many chats write in lower case can still survive.

_WORD = re.compile(r"\[[A-Z]+\]|[^\W\d_]+(?:['’][^\W\d_]+)*")
_PLACES = frozenset(
    """afghanistan africa alabama alaska america american arizona arkansas asia atlanta
    australia austria baghdad bangkok beijing belgium benin berlin boston brazil britain
    british california canada carolina chicago china colorado connecticut cuba dakota dallas
    damascus delaware denmark denver detroit dubai dublin egypt england europe florida france
    georgia germany ghana greece hawaii holland hongkong houston idaho illinois india indiana
    indonesia iowa iran iraq ireland israel italy jamaica japan jersey jordan kabul kansas
    kentucky kenya korea kuwait lagos libya london louisiana maine malaysia manchester
    maryland massachusetts mexico miami michigan minnesota mississippi missouri montana
    moscow nebraska nevada nigeria norway ohio oklahoma ontario oregon pakistan paris
    pennsylvania philippines phoenix poland portugal qatar rome russia scotland seattle
    senegal singapore somalia spain sudan sweden switzerland sydney syria tennessee texas
    thailand tokyo toronto turkey uk ukraine usa utah vermont virginia wales washington
    wisconsin wyoming yemen york""".split()
)
# Common first names: many chats write them in lower case, so the word test can miss them.
# Names that are also ordinary words (will, hope, grace, mark) are left to the cues.
_FIRST_NAMES = frozenset(
    """adam alex alice amanda amy andrea andrew angela anna anthony ashley barbara ben
    benjamin betty brandon brenda brian carl carol catherine charles chris christian
    christina christine christopher cindy cynthia daniel danielle david deborah debra dennis
    diana donald donna dorothy edward elizabeth emily emma eric frank gary george gregory
    hannah heather helen henry jack jacob james janet janice jason jeff jeffrey jennifer
    jeremy jerry jessica jimmy joan joe john jonathan jose joseph joshua joyce juan judith
    julia julie justin karen katherine kathleen kathryn kayla keith kelly ken kenneth kevin
    kim kimberly kyle larry laura lauren linda lisa lori lucy margaret maria marie marilyn
    martha martin mary matthew megan melissa michael michelle mike nancy nathan nicholas
    nicole olivia pamela patricia patrick paul peter rachel raymond rebecca richard robert
    ronald rose ruth ryan sam samantha samuel sandra sara sarah scott sean sharon shirley
    sophia stephanie stephen steve steven susan teresa terry theresa thomas tiffany timothy
    tom tony tyler victoria vincent virginia walter william william zachary""".split()
)
# Words that follow a greeting or "call me" and are not a name.
_NOT_NAMES = frozenset(
    """a again all an and are baby babe beautiful bro darling day dear everyone for friend
    good handsome hello hey hi honey how i if in is it just later love man maybe me morning
    my night now of ok on please pretty sexy sir so soon sorry sweetheart sweetie thank thanks
    that the there this to today tomorrow tonight u was we well what when why you your""".split()
)
_NAME_CUE = re.compile(
    r"(?i)(?:\bmy (?:full |first |last |sur)?name(?: is|'s|’s)|\bcall me|\bi am called"
    r"|(?:^|[.!?]\s+)(?:hi|hello|hey|dear|good (?:morning|evening|afternoon|night)))"
    r"[ ,:]+([^\W\d_]{2,})(?:[ ]+([^\W\d_]{2,}))?"
)


def _starts_sentence(text: str, at: int) -> bool:
    before = text[:at].rstrip(" \t\"'“”‘’(*-")
    return not before or before[-1] in ".!?…\n:"


def common_words(chats: list[list[str]], min_chats: int) -> frozenset[str]:
    """Words written in lower case in `min_chats` chats or more, and no more often
    capitalised in mid sentence than in lower case."""
    seen: dict[str, set[int]] = {}
    lower: dict[str, int] = {}
    capital: dict[str, int] = {}
    for number, turns in enumerate(chats):
        for text in turns:
            for match in _WORD.finditer(text):
                word = match.group()
                key = word.lower()
                if word == key:
                    seen.setdefault(key, set()).add(number)
                    lower[key] = lower.get(key, 0) + 1
                elif not _starts_sentence(text, match.start()):
                    capital[key] = capital.get(key, 0) + 1
    return frozenset(
        k for k, v in seen.items() if len(v) >= min_chats and capital.get(k, 0) <= lower[k]
    )


def cued_names(texts: list[str]) -> frozenset[str]:
    """Words a chat itself introduces as a name ("my name is ...", "hello ...")."""
    found: set[str] = set()
    for text in texts:
        for match in _NAME_CUE.finditer(text):
            first, second = match.group(1), match.group(2)
            if first.lower() in _NOT_NAMES:
                continue
            found.add(first.lower())
            if second and second[0].isupper() and second.lower() not in _NOT_NAMES:
                found.add(second.lower())
    return frozenset(found)


def redact_names(text: str, common: frozenset[str], names: frozenset[str]) -> str:
    """`text` with places as [PLACE], and cued or unfamiliar words as [NAME]."""

    def replace(match: re.Match[str]) -> str:
        word = match.group()
        if word.startswith("["):
            return word
        key = word.lower().replace("’", "'")
        stem = key.removesuffix("'s")
        if stem in _PLACES:
            return "[PLACE]"
        if stem in names or stem in _FIRST_NAMES:
            return "[NAME]"
        if key == "i" or key.startswith("i'") or key in common or stem in common:
            return word
        return "[NAME]"

    return _WORD.sub(replace, text)


def capital_flags(text: str) -> list[str]:
    """Capitalised words that do not start a sentence ("I" and placeholders excluded)."""
    return [
        m.group()
        for m in _WORD.finditer(text)
        if m.group()[0].isupper()
        and m.group() != "I"
        and not m.group().startswith(("I'", "I’"))
        and not _starts_sentence(text, m.start())
    ]
