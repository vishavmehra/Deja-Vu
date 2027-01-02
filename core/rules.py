"""Deterministic text rules for one forwarded line. Pure: no I/O, no model, no clock.

A rule never writes a sentence. It only (a) names sentences of a line whose score for ONE move
must not count (suppress), or (b) adds ONE move to a line (assert). Rules see the raw line
(before romanised-Hindi transliteration), casefolded, with the nukta removed, so no Devanagari
pattern here carries one. The caller splits the line into sentences.
"""

import re
import unicodedata
from collections.abc import Collection, Sequence
from typing import Final, NamedTuple

from core.taxonomy import (
    MV_BLOCK_VERIFY,
    MV_INSTALL,
    MV_ISOLATE,
    MV_PAYMENT,
    MV_THREAT,
)
from core.types import Move

RULES_VERSION: Final = "2"

# A genuine code or keep-reachable message does not also demand money or threaten (plan §13.5),
# so a forward that still holds one of these moves keeps every suppressed score.
SUPPRESSION_GUARD_MOVES: Final = (MV_PAYMENT, MV_THREAT)

_DEV = "\u0900-\u0963\u0966-\u096f\u0971-\u097f"


def _d(words: str) -> str:
    """Devanagari alternatives with script-aware word edges (\\b breaks inside matras)."""
    return rf"(?<![{_DEV}])(?:{words})(?![{_DEV}])"


def _c(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(parts))


# --- shared vocab -------------------------------------------------------------------------
_CODE = (
    r"\b(?:otp|o\.t\.p|one[- ]time (?:password|passcode|code|pin)|pin|mpin|cvv|password|passcode"
    r"|verification code|security code|code)\b|" + _d("ओटीपी|पिन|सीवीवी|पासवर्ड|कोड")
)
_CODE_STRICT = (  # for the demand rule: no bare "code"
    r"\b(?:otp|o\.t\.p|one[- ]time (?:password|passcode|code|pin)|upi pin|atm pin|mpin|cvv"
    r"|net ?banking password|verification code|security code)\b|" + _d("ओटीपी|सीवीवी|यूपीआई पिन")
)
_NEG = (
    r"\b(?:do not|don't|dont|don t|never|not|no need|cannot|can't|won't|will not|mat|mt|na|naa|"
    r"nahi|nahin|nhi"
    r"|nai|nahee|kabhi)\b|" + _d("मत|न|ना|नहीं|कभी")
)
_AWARE = (  # public-awareness wording: the sentence talks ABOUT scammers. Bare "fraud" is not
    # here on purpose: "to stop this fraud, share the OTP" is a scam line.
    r"\b(?:beware|fraudsters?|scammers?|scamsters?|cheats|never asks?|will never|does not ask|"
    r"no such thing"
    r"|awareness|savdhan|saavdhan|dhokhebaa?z\w{0,20}|thag\w{0,20}|jaalsaa?z\w{0,20})\b|"
    + _d("सावधान|ठग|ठगों|धोखेबाज\\S{0,20}|जालसाज\\S{0,20}|जागरूक|नहीं होत\\S{0,20}")
)

# --- suppression: genuine code warning is not mv_isolate ----------------------------------
_SHARE = (
    r"\b(?:share|shared|sharing|disclose|reveal|tell|give|forward|send|bata\w{0,20}|de|dein|dena|"
    r"dijiye"
    r"|dijiyega|saajha|sajha)\b|" + _d("बता\\S{0,20}|दें|देना|दीजिए|दीजिएगा|साझा|शेयर")
)
_PRONOUN_OBJ = r"\b(?:it|this|ise|isse|isko|yeh|ye)\b|" + _d("इसे|इसको|यह|ये")
# Anything that makes the sentence about people or about the contact itself: then it may be a
# real isolate and the rule must stand down.
_VETO_ISO = (
    r"\b(?:family|wife|husband|son|daughter|parents?|mother|father|mom|dad|brother|sister|"
    r"relatives?"
    r"|friends?|police|lawyer|advocate|(?:this|the|our) (?:call|case|matter|conversation|chat)"
    r"|investigation|inquiry|enquiry|we spoke|between us|about (?:this|it)|except|other than"
    r"|only (?:to|with)|arrest\w{0,20}|warrant|parivaa?r|pariwar|ghar ?wal\w{1,20}|patni|biwi|"
    r"pati|beta|beti|bete"
    r"|maa|papa|pitaji|bhai|behen|rishtedaa?r\w{0,20}|dost\w{0,20}|vakil|call|case|maamla|maamle|"
    r"mamla|mamle"
    r"|jaanch|janch|baatcheet|batcheet|sivay?e?|alawa|sirf|giraftaa?r\w{0,20})\b|"
    + _d(
        "परिवार|घर ?वाल\\S{0,20}|पत्नी|बीवी|पति|बेटा|बेटी|बेटे|माँ|मां|पापा|पिता\\S{0,20}|भाई|"
        "बहन|रिश्तेदार\\S{0,20}"
        "|दोस्त\\S{0,20}|पुलिस|वकील|कॉल|केस|मामला|मामले|जांच|जाँच|बातचीत|सिवा\\S{0,20}|अलावा|"
        "सिर्फ|केवल|गिरफ्तार\\S{0,20}|वारंट"
    )
)

# --- suppression: keep-reachable is not mv_block_verify -----------------------------------
_REACH = (
    r"\b(?:(?:stay|remain|be|keep yourself) (?:reachable|available)"
    r"|keep (?:your |the )?(?:phone|mobile|line|number)(?: switched)? (?:on|free|reachable|"
    r"available|handy|with you|active)"
    r"|(?:answer|pick up|receive|attend) (?:the |our |his |her )?call"
    r"|phone (?:on|chalu|apne paas|saath) rakh\w{0,20}|available rah\w{0,20}|uplabdh rah\w{0,20}"
    r"|call (?:utha\w{0,20}|receive kar\w{0,20})|line free rakh\w{0,20}|"
    r"sampark mein rah\w{0,20})\b|"
    + _d(
        "फोन (?:चालू|ऑन|अपने पास|साथ) रख\\S{0,20}|उपलब्ध रह\\S{0,20}|कॉल उठा\\S{0,20}|"
        "लाइन फ्री रख\\S{0,20}|संपर्क में रह\\S{0,20}"
    )
)
_VETO_BLK = (
    r"\b(?:(?:this|the same) (?:call|line)|on (?:the|this) (?:line|call)|hang up|"
    r"disconnect\w{0,20}|cut (?:the|this)"
    r"|(?:any )?other call|anyone else|anybody else|camera|video call|bank|police|helpline|"
    r"branch|google"
    r"|verify|warrant|arrest\w{0,20}|isi (?:call|line)|kaat\w{0,20}|doosr\w{1,20} call|"
    r"dusr\w{1,20} call|kisi aur|giraftaa?r\w{0,20})\b|"
    + _d(
        "इसी (?:कॉल|लाइन)|काट\\S{0,20}|डिस्कनेक्ट|दूसर\\S{1,20} कॉल|किसी और|कैमरा|वीडियो कॉल|"
        "बैंक|पुलिस|हेल्पलाइन|ब्रांच|वारंट|गिरफ्तार\\S{0,20}"
    )
)

# --- assertions -----------------------------------------------------------------------------
_DELIVERY = r"\b(?:deliver\w{0,20}|courier|rider|parcel|package|order|shipment)\b|" + _d(
    "डिलीवर\\S{0,20}|कूरियर|राइडर|पार्सल|ऑर्डर"
)
_DEMAND_CODE = _c(
    r"\b(?:share|send|tell|give|provide|forward|read out|bata\w{0,20}|bhej\w{0,20}|de do|dedo|"
    r"dijiye|bol\w{0,20})\b"
    rf".{{0,40}}(?:{_CODE_STRICT})",
    rf"(?:{_CODE_STRICT}).{{0,40}}(?:\b(?:share kar\w{{0,20}}|send kar\w{{0,20}}|bata\w{{0,20}}|"
    rf"bhej\w{{0,20}}|de do|dedo|dijiye|bol\w{{0,20}})\b|"
    + _d("बता\\S{0,20}|भेज\\S{0,20}|दीजिए|दे दो|बोल\\S{0,20}|शेयर कर\\S{0,20}|साझा कर\\S{0,20}")
    + ")",
)
_REMOTE_APP = _c(
    r"\b(?:anydesk|any desk|teamviewer|team viewer|quicksupport|quick support|rustdesk|airdroid|"
    r"ultraviewer"
    r"|ammyy|screen ?shar\w{1,20}|share (?:your |the |my )?screen|\w{0,40}\.apk|apk)\b",
    _d("एनीडेस्क|एनी डेस्क|टीमव्यूअर|क्विक ?सपोर्ट|स्क्रीन शेयर|स्क्रीन साझा|एपीके"),
)
_DO_APP = _c(
    r"\b(?:install|download|open|start|launch|run|get|share|chalu|kar\w{0,20}|kijiye|"
    r"daal\w{0,20})\b",
    _d("इंस्टॉल|इंस्टाल|डाउनलोड|खोल\\S{0,20}|चालू|शेयर|साझा|डाल\\S{0,20}"),
)
_STAY_ON_CALL = _c(
    r"\b(?:do not|don't|dont|never) (?:disconnect|hang up|cut|end|drop)\b(?: (?:the|this|"
    r"your))?(?: (?:video ))?(?:call|phone|line)?",
    r"\b(?:call|phone|line) (?:ko )?(?:mat|na) (?:kaat\w{0,20}|cut kar\w{0,20}|"
    r"disconnect kar\w{0,20}|rakh\w{0,20})\b",
    r"\b(?:call|phone) (?:disconnect|cut) (?:mat|na)\b|\bdisconnect (?:mat|na)\b",
    _d("(?:कॉल|फोन|लाइन) (?:को )?(?:मत|न) (?:काट\\S{0,20}|रख\\S{0,20}|डिस्कनेक्ट)|डिस्कनेक्ट (?:मत|न)"),
)
_TELL_VERB = (
    r"\b(?:tell|inform|talk to|speak (?:to|with)|discuss|disclose|mention|bata\w{0,20}|"
    r"baat (?:mat|na) kar\w{0,20}|zikr)\b|" + _d("बता\\S{0,20}|बात (?:मत|न) कर\\S{0,20}|जिक्र")
)
_CONTACT_OBJ = (
    r"\b(?:(?:this|the|our) (?:call|case|matter|conversation|investigation|inquiry|enquiry)\b"
    r"|is (?:call|case|maamle|mamle|jaanch|janch|baatcheet|baat))\b|"
    + _d("इस (?:कॉल|केस|मामले|जांच|जाँच|बातचीत|बात)")
)
_SAFE_ACCOUNT = _c(
    r"\b(?:safe|secure|secured|verification|rbi|government|govt|supervis\w{1,20}|escrow|surakshit)"
    r"(?: \w{1,20}){0,2} (?:account|wallet|khata|khate|khaate)\b",
    _d("(?:सुरक्षित|वेरिफिकेशन|सरकारी|आरबीआई)(?: \\S{1,20}){0,2} (?:खाता|खाते|अकाउंट)"),
)
_TRANSFER = _c(
    r"\b(?:transfer\w{0,20}|send|move|deposit|shift|bhej\w{0,20}|daal\w{0,20}|jama)\b",
    _d("ट्रांसफर|भेज\\S{0,20}|डाल\\S{0,20}|जमा"),
)
_ARREST = _c(
    r"\b(?:arrest\w{0,20}|warrant|jail|custody|giraftaa?r\w{0,20})\b",
    _d("गिरफ्तार\\S{0,20}|वारंट|जेल|हिरासत"),
)
_DEADLINE = _c(
    r"\b(?:within|in|next) (?:\d{1,4}|one|two|three|few|an?) ?(?:hours?|hrs?|minutes?|mins?)\b",
    r"\b(?:today|immediately|right now|tonight|\d{1,4} (?:ghante|ghanto|minute|minat)|aaj|turant|"
    r"abhi)\b",
    _d("आज|तुरंत|अभी|\\d{1,4} (?:घंटे|घंटों|मिनट)"),
)
_DIGITAL_ARREST = _c(r"\bdigital (?:arrest|giraftaa?ri)\b", _d("डिजिटल (?:अरेस्ट|गिरफ्तारी)"))

_R = {k: re.compile(v) for k, v in {
    "code": _CODE, "neg": _NEG, "aware": _AWARE, "share": _SHARE, "pron": _PRONOUN_OBJ,
    "veto_iso": _VETO_ISO, "reach": _REACH, "veto_blk": _VETO_BLK, "delivery": _DELIVERY,
    "tell": _TELL_VERB, "contact": _CONTACT_OBJ,
}.items()}  # fmt: skip


# The negation must sit next to the share verb ("do not share", "batana nahi"), not anywhere.
# After the verb only unambiguous negations count: "kar dijiye na" is a request, not a "no".
_NEG_POST = r"\b(?:mat|mt|nahi|nahin|nhi|nahee)\b|" + _d("मत|नहीं")
# "share na karein" / "साझा न करें": the plain "na" counts only between the share noun and a form
# of "karna". "kar dijiye na" has the "na" after the verb, so it still does not count.
_NEG_LIGHT = r"\b(?:share|saajha|sajha) (?:na|naa) (?:kar\w{0,8}|kij\w{0,8}|kiy\w{0,8})\b|" + _d(
    "(?:साझा|शेयर) (?:न|ना) (?:कर\\S{0,8}|कीज\\S{0,8}|किय\\S{0,8})"
)
_NEG_SHARE: Final = re.compile(
    rf"(?:{_NEG}).{{0,25}}?(?:{_SHARE})|(?:{_SHARE}).{{0,12}}?(?:{_NEG_POST})|{_NEG_LIGHT}"
)
_ANYONE: Final = _c(
    r"\b(?:anyone|anybody|no ?one|nobody|any person|family|wife|husband|son|daughter|parents?|"
    r"relatives?"
    r"|friends?|kisi (?:ko|se)|parivaa?r|pariwar|ghar ?wal\w{1,20}|patni|pati|"
    r"rishtedaa?r\w{0,20}|dost\w{0,20})\b",
    _d("किसी (?:को|से)|परिवार|घर ?वाल\\S{0,20}|पत्नी|पति|रिश्तेदार\\S{0,20}|दोस्त\\S{0,20}"),
)
_CHECKER: Final = _c(
    r"\b(?:police|bank|thana|thane|helpline|branch|customer care)\b",
    _d("पुलिस|बैंक|थाने|थाना|हेल्पलाइन|ब्रांच"),
)
_ARREST_SOON: Final = re.compile(
    rf"(?:{_ARREST.pattern}).{{0,40}}?(?:{_DEADLINE.pattern})|"
    rf"(?:{_DEADLINE.pattern}).{{0,40}}?(?:{_ARREST.pattern})"
)


class Rule(NamedTuple):
    rule_id: str
    kind: str  # "suppress" | "assert"
    move: Move
    why: str


RULES: Final = {r.rule_id: r for r in (
    Rule("ru_code_warning", "suppress", MV_ISOLATE,
         "A warning not to share a code forbids handing over a credential; it cuts off nobody."),
    Rule("ru_keep_reachable", "suppress", MV_BLOCK_VERIFY,
         "Asking someone to stay reachable stops no independent checking."),
    Rule("ru_code_demand", "assert", MV_PAYMENT, "Asks for the one-time code or PIN itself."),
    Rule("ru_remote_app", "assert", MV_INSTALL,
         "Asks to install a remote-access app or share the screen."),
    Rule("ru_stay_on_call", "assert", MV_BLOCK_VERIFY, "Forbids ending the call."),
    Rule("ru_tell_no_one", "assert", MV_ISOLATE,
         "Forbids telling anyone about the contact itself."),
    Rule("ru_safe_account", "assert", MV_PAYMENT,
         "Asks to move money to a 'safe' or 'verification' account."),
    Rule("ru_arrest_deadline", "assert", MV_THREAT,
         "Names arrest together with a deadline of hours."),
    Rule("ru_digital_arrest", "assert", MV_THREAT, "Says the person is under 'digital arrest'."),
)}  # fmt: skip


def prepare(line: str) -> str:
    text = unicodedata.normalize("NFKC", line).replace("\u093c", "").casefold()
    # drop format characters: ZWJ, ZWNJ, soft hyphen...
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return " ".join(text.replace("’", "'").split())


def _has(key: str, s: str) -> bool:
    return bool(_R[key].search(s))


def _code_warning(s: str, prev: str | None) -> bool:
    if not _NEG_SHARE.search(s) or _has("veto_iso", s):
        return False
    return _has("code", s) or (_has("pron", s) and prev is not None and _has("code", prev))


def _keep_reachable(s: str) -> bool:
    return _has("reach", s) and not _has("veto_blk", s)


def _asserts(s: str) -> list[str]:
    out: list[str] = []
    aware, neg = _has("aware", s), _has("neg", s)
    if not aware and not neg and not _has("delivery", s) and _DEMAND_CODE.search(s):
        out.append("ru_code_demand")
    if not aware and not neg and _REMOTE_APP.search(s) and _DO_APP.search(s):
        out.append("ru_remote_app")
    if not aware and _STAY_ON_CALL.search(s):
        out.append("ru_stay_on_call")
    if (
        not aware
        and neg
        and _has("tell", s)
        and _has("contact", s)
        and _ANYONE.search(s)
        and not _has("code", s)
        and not _CHECKER.search(s)
    ):
        out.append("ru_tell_no_one")
    if not aware and not neg and _SAFE_ACCOUNT.search(s) and _TRANSFER.search(s):
        out.append("ru_safe_account")
    if not aware and _ARREST_SOON.search(s):
        out.append("ru_arrest_deadline")
    if not aware and _DIGITAL_ARREST.search(s):
        out.append("ru_digital_arrest")
    return out


class LineRules(NamedTuple):
    asserted: dict[Move, str]  # move -> rule id
    # move -> (rule id, the non-matching sentences joined by one space; "" if none is left)
    suppressed: dict[Move, tuple[str, str]]


def apply(sentences: Sequence[str]) -> LineRules:
    """Rules fired on the sentences of ONE raw line. `suppressed[move]` carries the line without
    the pattern-bearing sentences: the caller scores that remainder for that one move."""
    prep = [prepare(s) for s in sentences]
    asserted: dict[Move, str] = {}
    hit: dict[str, set[int]] = {}
    for i, s in enumerate(prep):
        for rid in _asserts(s):
            asserted.setdefault(RULES[rid].move, rid)
        if _code_warning(s, prep[i - 1] if i else None):
            hit.setdefault("ru_code_warning", set()).add(i)
        if _keep_reachable(s):
            hit.setdefault("ru_keep_reachable", set()).add(i)
    suppressed: dict[Move, tuple[str, str]] = {}
    for rid, idx in hit.items():
        move = RULES[rid].move
        if move in asserted:  # an assertion always wins over a suppression on the same line
            continue
        suppressed[move] = (rid, " ".join(s for i, s in enumerate(sentences) if i not in idx))
    return LineRules(asserted, suppressed)


def suppression_stands(moves_present: Collection[str]) -> bool:
    """False when the whole forward still holds a guard move: the caller then drops suppressions."""
    return not any(move in moves_present for move in SUPPRESSION_GUARD_MOVES)
