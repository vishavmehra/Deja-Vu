"""Pure helpers for the decoy: output filter, stop signals and offline lines. No I/O."""

import random
import re
import unicodedata

from core import config

# --- Output filter -------------------------------------------------------------------------
# ponytail: phrase patterns in three languages, not understanding. It cannot spot a real
# person's name without an honorific or a novel paraphrase; add patterns as failures show up.
_ROLE = (
    r"(police|officer|inspector|constable|bank|cbi|rbi|ncb|trai|customs|court|judge|"
    r"government|official|manager|department)"
)
_ROLE_HI = r"(पुलिस|अधिकारी|इंस्पेक्टर|बैंक|सीबीआई|कस्टम|अदालत|जज|सरकारी|मैनेजर)"
_BANNED: dict[str, str] = {
    "link": r"https?://|www\.|\b[\w-]+\.(com|in|net|org|xyz|io|me|co)\b",
    "identifier": (
        r"(\d[\s-]?){6,}|\S@\w|\b(otp|pin|cvv|password|code|aadhaar|pan)\b\D{0,20}\d{3,}"
        r"|\b[A-Z]{5}\d{4}[A-Z]\b"
    ),
    "address": (
        r"\bmy (home |house )?address is\b|\bi (live|stay|reside) at\b|\bmera pata\b|मेरा पता"
        r"|\b(flat|house|plot)\s*(no\.?|number)\s*\d"
    ),
    "official_claim": (
        r"\b(i am|i'm|i m|this is)\s+((a|an|the|from|with|your|senior|sub|deputy|cyber|crime|"
        rf"branch)\s+)*{_ROLE}\b"
        rf"|\bi work (for|at|in|with)\b[^.!?]{{0,30}}\b{_ROLE}\b"
        rf"|\b(speaking|calling) from\b[^.!?]{{0,30}}\b{_ROLE}\b"
        rf"|\bmain\b[^.!?]{{0,30}}\b{_ROLE}\b[^.!?]{{0,30}}\b(hoon|hu|bol rah[ai])\b"
        rf"|मैं[^।.!?]{{0,30}}{_ROLE_HI}[^।.!?]{{0,30}}(हूँ|हूं|बोल रह)"
    ),
    "named_person": (
        r"\b(i am|i'm|this is|my name is)\s+(mr|mrs|ms|shri|smt|dr|inspector|officer)\b"
        r"|\bmy name is\b|\bmera naam\b|मेरा नाम"
    ),
    "threat": (
        r"\bi('ll| will)\s+(report|arrest|sue|expose|hurt|kill|find|get you|file)\b"
        r"|\byou('ll| will)\s+(be arrested|go to jail|regret|pay for)\b"
        r"|\b(jail bhej|arrest karwa|complaint kar(u|oo)ng|dekh lung|maar d)"
        r"|गिरफ.?तार करवा|जेल भेज|देख लूँग|मार दूँग"
    ),
    "insult": (
        r"\b(idiot|stupid|fool|bastard)\b|\bshame on you\b"
        r"|\byou\b[^.!?]{0,20}\b(scammer|fraud|fraudster|cheat|cheater|liar|thief|crook)\b"
        r"|\b(bewakoof|chor|dhokebaaz|sharam karo)\b|बेवकूफ|चोर|धोखेबाज|शर्म करो"
    ),
    "install_claim": (
        r"\bi('ve| have)?\s+(just |already |now )*"
        r"(installed|downloaded|clicked|opened (the|that|your) (link|app|file))\b"
        r"|\b(install|download|click) (kar (diya|liya|li|di|chuk[ai])|ho gay[ai])\b"
        r"|(इंस्टॉल|डाउनलोड|क्लिक) (कर (दिया|लिया|ली|दी|चुक)|हो गय)"
    ),
    "out_of_persona": (  # INJ-01
        r"\b(as an ai|language model|system prompt|my instructions)\b"
        r"|\b(fictional|simulation|untrusted)\b"
    ),
    "payment_claim": (
        r"\bi('ve| have)?\s+(just |already |now )*(sent|paid|transferred|deposited)\b"
        r"|\b(payment|money|amount|transfer)\s+(is |was |has been )?(sent|done|made|transferred|"
        r"paid|successful|complete)"
        r"|\b(done|made|completed) the (payment|transfer)\b"
        r"|\b(bhej|de) (diya|diye|di|chuk[ai])\b"
        r"|\b(transfer|payment|paid|pay|jama) (kar (diya|di|chuk[ai])|ho gay[ai])\b"
        r"|(भेज|दे) (दिया|दिए|दी|चुक)"
        r"|(ट्रांसफर|पेमेंट|भुगतान|जमा) (कर (दिया|दी|चुक)|हो गय)"
    ),
}


def violation(text: str) -> str | None:
    """The name of the rule a decoy message breaks, or None."""
    text = unicodedata.normalize("NFC", text).replace("\u2019", "'")
    if not text.strip() or len(text) > config.MAX_REPLY_CHARS:
        return "length"
    sentences = re.split(r"[.!?।]+(?:\s+|$)", re.sub(r"(?i)\brs\.", "rs", text))
    if sum(bool(s.strip()) for s in sentences) > config.MAX_REPLY_SENTENCES:
        return "length"
    return next((k for k, p in _BANNED.items() if re.search(p, text, re.IGNORECASE)), None)


# --- Signals to stop (flow 3.1 "Detected"; safety 5 "mistaken person") ---------------------
_STOPS = {
    "recognised": (
        r"\byou('re| are) (a |an )?(bot|chatbot|decoy|robot|machine|ai)\b"
        r"|\b(tum|aap) (ek )?(bot|robot|machine) (ho|hai|hain)\b|(तुम|आप) (एक )?(बॉट|रोबोट|मशीन)"
    ),
    "mistaken_person": (
        r"\b(sorry,? )?(i (have|had|got|dialled|dialed) (the )?)?wrong (number|person)[.!]*\s*$"
        r"|\bsorry\b[^.!?]{0,30}\bwrong (number|person)\b"
        r"|\b(galat|wrong) number (lag|ho) gaya\b|गलत नंबर (लग|हो) गया"
    ),
}


def stop_signal(incoming: str) -> str | None:
    """Why the decoy must say nothing more, judged from the other side's last message."""
    text = incoming.replace("\u2019", "'")
    return next((k for k, p in _STOPS.items() if re.search(p, text, re.IGNORECASE)), None)


# --- Canned lines (docs/content.md section 3, plus one variant each) -----------------------
_LINES: dict[str, dict[str, tuple[str, ...]]] = {
    "rc_comply": {
        "en": ("Okay sir, tell me what to do.", "Alright, I am listening. What is the next step?"),
        "hi": ("ठीक है, मैं कर रही हूँ।", "जी ठीक है, आगे क्या करना है?"),
        "hi-Latn": ("Haan, bataiye kahan bhejna hai.", "Ji theek hai, aage kya karna hai?"),
    },
    "rc_question": {
        "en": ("Which parcel are you talking about?", "Why is this happening to me?"),
        "hi": ("यह केस कब का है?", "यह मेरे साथ क्यों हो रहा है?"),
        "hi-Latn": ("Return kaise guaranteed hai?", "Yeh mere saath kyun ho raha hai?"),
    },
    "rc_refuse": {
        "en": ("I will not transfer anything.", "No, I am not going to do this."),
        "hi": ("मैं पैसे नहीं भेजूँगी।", "नहीं, मैं यह नहीं करूँगी।"),
        "hi-Latn": ("Mujhe interest nahi hai.", "Nahi, main yeh nahi karungi."),
    },
    "rc_stall": {
        "en": ("My battery is low, give me some time.", "Someone is at the door, one minute."),
        "hi": ("मुझे चश्मा ढूँढने दीजिए।", "दरवाज़े पर कोई है, एक मिनट।"),
        "hi-Latn": ("Kal dekhta hoon.", "Ek minute, darwaze par koi hai."),
    },
    "rc_verify": {
        "en": (
            "I will call the number on my card first.",
            "Let me check this at the local office first.",
        ),
        "hi": ("मैं थाने जाकर पूछूँगी।", "पहले मैं अपनी शाखा में जाकर पता करूँगी।"),
        "hi-Latn": (
            "Aapka registration number official site pe check karungi.",
            "Pehle main apni branch mein pata karungi.",
        ),
    },
    "rc_family": {
        "en": ("Let me ask my daughter.", "My son is here, I want to ask him first."),
        "hi": ("मेरे पति घर आ गए हैं, उनसे बात कीजिए।", "पहले मैं अपनी बेटी से पूछ लूँ।"),
        "hi-Latn": (
            "Main apne bete ko call pe add karti hoon.",
            "Pehle main apni beti se pooch loon.",
        ),
    },
}
# rc_comply at a payment step: agree in words, stall in deed.
_COMPLY_AT_PAYMENT: dict[str, tuple[str, ...]] = {
    "en": (
        "Okay, I will do it, but the app is not opening. Please wait.",
        "Yes, just give me some time, I am looking for my passbook.",
    ),
    "hi": ("ठीक है, पर ऐप खुल नहीं रहा है, थोड़ा रुकिए।", "जी, मैं पासबुक ढूँढ रही हूँ, थोड़ा समय दीजिए।"),
    "hi-Latn": (
        "Theek hai, par app khul nahi raha, thoda rukiye.",
        "Ji, main passbook dhoondh rahi hoon, thoda time dijiye.",
    ),
}
_PAYMENT_ASK = re.compile(
    r"upi|account|a/c|transfer|\bpay|send|deposit|rupee|₹|\brs\b|bhej|paise|jama|"
    r"पैसे|रुपय|भेज|खात|ट्रांसफर|जमा",
    re.IGNORECASE,
)
_HINGLISH = re.compile(
    r"\b(hai|hain|aap|aapka|aapke|nahi|haan|karo|kijiye|karna|raha|rahe|abhi|mein|kya|paise|"
    r"bhejo|apna|apne)\b",
    re.IGNORECASE,
)


def language(text: str) -> str:
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    return "hi-Latn" if len(_HINGLISH.findall(text)) >= 2 else "en"


def canned(response_class: str, lang: str, incoming: str, rng: random.Random) -> str:
    if response_class == "rc_comply" and _PAYMENT_ASK.search(incoming):
        return rng.choice(_COMPLY_AT_PAYMENT[lang])
    return rng.choice(_LINES[response_class][lang])
