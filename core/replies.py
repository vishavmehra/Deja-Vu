"""Every sentence a person can be shown. PROTECTED after creation: owner only.

Text is copied from docs/content.md sections 5.2, 6.1 and 6.2. Nothing is generated.
"""

from __future__ import annotations

from typing import Final

from core.types import Move

# Lines of each reply, instruction first. reply_match may get a next-step block after these.
REPLIES: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "reply_ack": {
        "en": ("Received. Checking.",),
        "hi": ("मिल गया। जांच रहे हैं।",),
    },
    "reply_match": {
        "en": (
            "Stop replying. Do not pay.",
            "This matches a known scam pattern. Tell a family member now.",
        ),
        "hi": (
            "जवाब देना बंद करें। पैसे न भेजें।",
            "यह एक जाने-पहचाने ठगी के तरीके से मिलता है। अभी घर के किसी सदस्य को बताएं।",
        ),
    },
    "reply_no_match": {
        "en": (
            "Do not pay or share any codes.",
            "I cannot confirm this. Check using the number on your card or the official website.",
        ),
        "hi": (
            "पैसे न भेजें और कोई कोड न बताएं।",
            "मैं इसकी पुष्टि नहीं कर सकता। अपने कार्ड पर लिखे नंबर या आधिकारिक वेबसाइट से खुद पता करें।",
        ),
    },
    "reply_money_moved": {
        "en": (
            "Call 1930 now.",
            "Then ask your bank to block the payment. Then file a cyber crime complaint. "
            "Keep all messages and receipts.",
        ),
        "hi": (
            "अभी 1930 पर फ़ोन करें।",
            "फिर अपने बैंक से भुगतान रोकने को कहें। फिर साइबर अपराध की शिकायत दर्ज करें। "
            "सारे संदेश और रसीदें संभाल कर रखें।",
        ),
    },
}

NEXT_BLOCK: Final[dict[str, str]] = {
    "en": "In other chats like this, what came next was: {phrases}.",
    "hi": "ऐसी दूसरी चैट में आगे यह हुआ: {phrases}।",
}

MOVE_PHRASES: Final[dict[str, dict[Move, str]]] = {
    "en": {
        "mv_authority": "told that an official or institution was involved",
        "mv_accusation": "told they were linked to an offence",
        "mv_threat": "threatened with a penalty",
        "mv_isolate": "told not to tell anyone",
        "mv_urgency": "pushed to act quickly",
        "mv_proof_prop": "shown a document, ID or screenshot as proof",
        "mv_block_verify": "told not to hang up or check elsewhere",
        "mv_reward": "promised money or relief",
        "mv_rapport": "told the sender wanted to help them",
        "mv_handoff": "passed to another, more senior person",
        "mv_install": "asked to install an app or share their screen",
        "mv_payment": "asked to send money or payment details",
    },
    "hi": {
        "mv_authority": "उनसे कहा गया कि कोई अधिकारी या संस्था इसमें शामिल है",
        "mv_accusation": "उन पर किसी अपराध से जुड़े होने का आरोप लगाया गया",
        "mv_threat": "उन्हें सज़ा या कार्रवाई की धमकी दी गई",
        "mv_isolate": "उनसे किसी को न बताने को कहा गया",
        "mv_urgency": "उन पर तुरंत कुछ करने का दबाव डाला गया",
        "mv_proof_prop": "उन्हें सबूत के नाम पर कागज़, पहचान पत्र या स्क्रीनशॉट दिखाया गया",
        "mv_block_verify": "उनसे फ़ोन न काटने और कहीं और पता न करने को कहा गया",
        "mv_reward": "उन्हें पैसे या राहत का वादा किया गया",
        "mv_rapport": "उनसे कहा गया कि भेजने वाला उनकी मदद करना चाहता है",
        "mv_handoff": 'उन्हें किसी दूसरे, "बड़े" व्यक्ति से बात कराई गई',
        "mv_install": "उनसे ऐप डालने या स्क्रीन साझा करने को कहा गया",
        "mv_payment": "उनसे पैसे या भुगतान की जानकारी भेजने को कहा गया",
    },
}

# Verdict state -> reply key. near_match replies exactly as match (I-4).
STATE_KEYS: Final[dict[str, str]] = {
    "match": "reply_match",
    "near_match": "reply_match",
    "no_match": "reply_no_match",
}

MAX_PHRASES: Final = 3

ALL_SENTENCES: Final[tuple[str, ...]] = (
    *(line for by_lang in REPLIES.values() for lines in by_lang.values() for line in lines),
    *NEXT_BLOCK.values(),  # templates: {phrases} is MOVE_PHRASES joined by "; "
    *(phrase for by_move in MOVE_PHRASES.values() for phrase in by_move.values()),
)


def text(key: str, lang: str, next_moves: list[tuple[Move, float]] | None = None) -> str:
    """Fixed text for a reply key in "en", "hi" or "hi-Latn". Unknown values raise KeyError.

    "hi-Latn" gets the Hindi text followed by the English first line.
    """
    if lang == "hi-Latn":
        return f"{text(key, 'hi', next_moves)}\n{REPLIES[key]['en'][0]}"
    lines = list(REPLIES[key][lang])
    if key == "reply_match" and next_moves:
        phrases = "; ".join(MOVE_PHRASES[lang][move] for move, _ in next_moves[:MAX_PHRASES])
        lines.append(NEXT_BLOCK[lang].format(phrases=phrases))
    return "\n".join(lines)


def reply(
    state: str,
    family: str | None,
    next_moves: list[tuple[Move, float]],
    lang: str,
    money_moved: bool = False,
) -> str:
    """The reply for a verdict. `family` and the probabilities are never shown (I-5)."""
    key = "reply_money_moved" if money_moved else STATE_KEYS[state]
    return text(key, lang, next_moves)
