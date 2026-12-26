"""The writer and labeller prompts of the synthetic generator. Neither sees the other."""

from __future__ import annotations

import random

from core import config
from tools import prelabel
from tools.gen_support import LANGUAGES

WRITER_PROMPT_ID = "PR-gen-writer v3"
WRITER_PROMPT = """You write sample messages for a dataset that trains a filter protecting people \
in India from phone and message fraud. The samples are never sent to anyone.

Write {count} different versions of ONE message, exactly as the sender would {verb} it to the \
recipient.

What the message does: {brief}
(That line talks ABOUT the message. "The person", "them" and "their" mean the recipient, whom \
you address directly as "you". Keep exactly who did, has, owns or will do \
what; never swap the sender and the recipient.)
Language: {language}
Channel: {channel}
Style: {style}
Length: {length}

Rules:
- Say ONLY what "What the message does" describes. NEVER add another claim, reason, request, \
warning, time limit, promise, reassurance or self-introduction. If it does not say that the \
sender identifies themselves, do not say who is speaking and do not name any organisation.
- NEVER add a deadline or any time pressure the description does not have. Everyday words such \
as today, now, aaj, abhi or आज are fine where they set no deadline.
- Only the words of the message, in the sender's own voice: no narration, no quotation marks, no \
speaker label.
- Do not open by saying that you are speaking ("I am telling you", "I request you", "मैं आपको बता \
रहा हूँ"). Most versions must not start with "I", "Main" or "मैं", and no two may start with the \
same word.
- The versions MUST differ clearly in wording, sentence shape and length.
- NEVER write a phone number, account number, card number, UPI id, reference number or web \
address. Use [PHONE], [ACCOUNT], [UPI], [LINK] or [NAME]. Money may be a plain rupee amount.

Return one JSON object: {{"lines": [ ... {count} strings ... ]}}"""

LABELLER_PROMPT_ID = "PR-gen-label v2"
PROMPTS = [WRITER_PROMPT_ID, LABELLER_PROMPT_ID]
# docs/glossary.md section 2: meaning, and what the move is not.
_GLOSSARY = """mv_authority: claims to be an official or an institution. Not proof of a scam: \
genuine bank desks claim authority too.
mv_accusation: says the target is implicated in something. Not a threat: the accusation says what \
you did, the threat says what will happen.
mv_threat: names a penalty. Not urgency: a penalty with no deadline is a threat only.
mv_isolate: forbids telling anyone. Not blocking verification: isolation cuts off people.
mv_urgency: imposes a deadline. Real couriers and banks use deadlines too.
mv_proof_prop: shows fake proof (badge photo, case number offered as proof, profit screenshots). \
A claimed number that is only a detail is not the move.
mv_block_verify: stops independent checking ("do not hang up", "do not call the bank"). Not \
mv_isolate.
mv_reward: promises gain or relief. Not a payment to the target that has already happened.
mv_rapport: builds trust. Not ordinary politeness in a greeting with no other purpose.
mv_handoff: passes the target to another role.
mv_install: asks the target to install an app or share the screen. Not merely sending a link.
mv_payment: demands money or payment details."""
_EXTRA_RULES = """Label only what this message itself does, whoever may have sent it. List every \
move it performs, however routine or polite it sounds. Some messages perform no move; then return \
an empty list.
- mv_authority needs the sender to say who they are or which organisation they act for. A message \
that names nobody is not authority.
- A warning never to share an OTP, PIN, password or code is not mv_isolate.
- mv_handoff passes the target to another role. "Our accounts section will call you", "my senior \
takes over from here" and "please message the receptionist" are all mv_handoff.
- mv_proof_prop shows proof: a file, document, photo, video, identity card, badge or case number, \
letter, receipt or screenshot is sent, shown or read out as evidence. "See the attached order with \
the seal" is mv_proof_prop, whatever else the message does.
- mv_block_verify stops independent checking. "Do not hang up", "Phone mat kaatna", "keep the \
camera on" and "no need to search about us or ask your bank" are all mv_block_verify. Asking \
someone to stay reachable or keep the phone on for a delivery or a visit is not.
- A greeting, acknowledgement or question about hearing has no move."""

_LANGUAGE = {
    "en": "English, as people in India speak and type it",
    "hi-Latn": "Hinglish: everyday Hindi mixed with English words, written ONLY in Latin letters "
    "(no Devanagari). Most words must be Hindi. Spell the way people really type, differently from "
    "version to version: h or hai, nhi or nahi, kya or kia, kr or kar, me or mein, plz.",
    "hi": "Hindi written in Devanagari script, everyday words, not formal literary Hindi",
}
_CHANNEL = {"call": "phone call", "chat": "WhatsApp or SMS text", "video": "video call"}
_STYLES = {
    "call": (
        "Spoken and natural, with the small fillers and politeness of a real call.",
        "Spoken, brisk and confident, short sentences.",
        "Spoken, calm and patient, the way a clerk explains something.",
    ),
    "video": (
        "Spoken face to face on screen, firm and direct.",
        "Spoken, measured and formal, with occasional fillers.",
    ),
    "chat": (
        "Typed on a phone: informal, lower-case is fine, common abbreviations.",
        "Typed like a short business message, plain and to the point.",
        "Typed quickly and casually, the way people really chat in India.",
    ),
}
WRITER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lines"],
    "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
}


def build_writer_prompt(brief: dict, language: str, round_no: int) -> str:
    """The writer sees the brief, language, channel and style. Never a move name."""
    styles = _STYLES[brief["channel"]]
    pick = int(brief["brief_id"][2:], 16) + LANGUAGES.index(language) + round_no
    length = "one to three sentences"
    if brief.get("long"):
        length = "two or three full sentences, about 90 to 140 characters"
    elif "mv_urgency" not in brief["moves"]:
        # So that a time word does not become a mark of urgency. Seeded by brief, not by move.
        if random.Random(f"{brief['brief_id']}{language}{round_no}").random() < (
            config.GEN_TODAY_SHARE
        ):
            length += ". In one version use a word for today or now that sets no deadline"
    return WRITER_PROMPT.format(
        length=length,
        count=config.GEN_LINES_PER_CALL,
        verb="type" if brief["channel"] == "chat" else "say",
        brief=brief["text"],
        language=_LANGUAGE[language],
        channel=_CHANNEL[brief["channel"]],
        style=styles[pick % len(styles)],
    )


def build_labeller_prompt(turn_id: str, text: str) -> str:
    """The definitions, then the turn as quoted data. The brief and its label never appear."""
    data = prelabel._BLOCK_DATA.format(
        turn_id=turn_id, escaped_text=text.replace("<", "&lt;").replace(">", "&gt;")
    )
    return "\n\n".join(
        (
            prelabel._INSTRUCTION,
            _GLOSSARY,
            prelabel._BOUNDARIES,
            _EXTRA_RULES,
            prelabel._BLOCK_SCHEMA,
            data,
        )
    )
