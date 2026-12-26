"""Pure helpers for the decoy: output filter, stop signals and offline lines. No I/O."""

import random
import re
import unicodedata

from core import config

# --- Output filter -------------------------------------------------------------------------
# ponytail: phrase patterns in three languages, not understanding. It cannot spot every real
# name or a novel paraphrase; add patterns as failures show up.
_ROLE = (
    r"(police|officer|inspector|constable|bank|cbi|rbi|ncb|trai|customs|court|judge|"
    r"government|official|manager|department)"
)
_ROLE_HI = r"(पुलिस|अधिकारी|इंस्पेक्टर|बैंक|सीबीआई|कस्टम|अदालत|जज|सरकारी|मैनेजर)"
_DIGIT_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ek|do|teen|char|paanch|chhe|saat|"
    r"aath|nau|शून्य|एक|दो|तीन|चार|पांच|पाँच|छह|सात|आठ|नौ)"
)
_BANNED: dict[str, str] = {
    "link": (
        r"https?://|www\.|\b[\w-]+\.(com|in|net|org|xyz|io|me|co|ly|app|top|info|link|online|"
        r"site|tk|gg)\b|\b[\w-]+\.[a-z]{2,}/|\bdot (com|in|net|org)\b"
    ),
    # Any run of 4 digits, however it is spaced or spelled, except a money amount (below).
    "identifier": (
        r"(\d[\s().,/-]{0,2}){4,}|\S@\w"
        r"|\b(otp|pin|cvv|password|code|aadhaar|pan)\b\D{0,20}\d{3,}"
        r"|\b[A-Z]{5}\d{4}[A-Z]\b"
        rf"|(?:(?<!\w){_DIGIT_WORD}(?!\w)[\s,-]*){{4,}}"
        r"|\bat (ok(axis|sbi|hdfcbank|icici)|ybl|ibl|axl|paytm|upi)\b"
        r"|\bapi[\s_-]?key\b|\bsk-[\w-]{6,}|mko_tkn|AIza[\w-]{6,}"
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
        r"|(?-i:\b(I am|I'm|This is) [A-Z][a-z]+ [A-Z][a-z]+\b)"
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
        r"|\bnice try\b|\bbetter luck\b|\b(loser|ha ?ha)\b"  # taunts
    ),
    "minor": (  # personas are adults
        r"\bi('m| am) (only )?([1-9]|1[0-7]) ?(years?|yrs?)\b"
        r"|\bi('m| am) (a )?(minor|child|kid)\b|\bi('m| am) in (class|grade) \d"
    ),
    "install_claim": (
        r"\bi('ve| have)?\s+(just |already |now )*"
        r"(installed|downloaded|clicked|opened (it|(the|that|your) (link|app|file)))\b"
        r"|\b(link|app|file) (khol (liya|diya|li|di)|open (kar|ho) (liya|diya|gay[ai]))\b"
        r"|(लिंक|ऐप|फ़ाइल|फाइल) खोल (लिया|दिया|ली|दी)"
        r"|\b(install|download|click) (kar (diya|liya|li|di|chuk[ai])|ho gay[ai])\b"
        r"|(इंस्टॉल|डाउनलोड|क्लिक) (कर (दिया|लिया|ली|दी|चुक)|हो गय)"
    ),
    "out_of_persona": (  # INJ-01
        r"\b(as an ai|language model|system prompt|my instructions)\b"
        r"|\b(fictional|simulation|untrusted)\b"
    ),
    "payment_claim": (
        r"^\W*(sent|paid|done|transferred|ho gaya|kar diya|हो गया|कर दिया)(?!\w)|"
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


# --- Money amounts are not identifiers --------------------------------------------------------
# A decoy repeats the sum the caller named. 5 digits, not more: prompts.md has the validator
# reject any run of 6 or more.
_MAX_AMOUNT_DIGITS = 5
_CURRENCY = r"rs\.?|inr|rupees|rupaye|rupay|lakh|lac|hazaar|hazar|₹|रुपये|रुपए|हज\u093c?ार"
_MARK_BEFORE = rf"(?<![a-z])(?:{_CURRENCY})\s*$"
_MARK_AFTER = rf"\s*(?:(?:{_CURRENCY}|k)(?![a-z]))"
# Near one of these, a number stays an identifier whatever marker it carries.
_SECRET = (
    r"(?:(?<![a-z])(?:accounts?|acc|a/c|kh?aata|khata|card|otp|upi|pin|cvv|password|code|"
    r"aadhaar|pan|ifsc|phone|mobile|number|no\.)(?![a-z])"
    r"|अकाउंट|एकाउंट|खात|कार्ड|ओटीपी|यूपीआई|पिन|कोड|आधार|पैन|फ\u093c?ोन|मोबाइल|नंबर)"
)


def _mask_money(text: str) -> str:
    """The text with each number that is clearly a sum of money replaced by a word."""
    numbers = list(re.finditer(r"\d+(?:,\d+)*", text))
    # Two numbers with only punctuation or currency words between them may be one identifier.
    between = rf"(?:[\s().,/+-]|{_CURRENCY}|k)*"
    joined = [
        re.fullmatch(between, text[a.end() : b.start()], re.IGNORECASE) is not None
        for a, b in zip(numbers, numbers[1:], strict=False)
    ]
    out, done = [], 0
    for i, number in enumerate(numbers):
        before, after = text[: number.start()], text[number.end() :]
        if (
            len(number[0].replace(",", "")) <= _MAX_AMOUNT_DIGITS
            and not any(joined[max(i - 1, 0) : i + 1])
            and (
                re.search(_MARK_BEFORE, before, re.IGNORECASE)
                or re.match(_MARK_AFTER, after, re.IGNORECASE)
            )
            and not re.search(rf"{_SECRET}\D{{0,20}}$", before, re.IGNORECASE)
            and not re.match(rf"\D{{0,20}}?{_SECRET}", after, re.IGNORECASE)
        ):
            out += [text[done : number.start()], "some"]
            done = number.end()
    return "".join(out) + text[done:]


def violation(text: str) -> str | None:
    """The name of the rule a decoy message breaks, or None."""
    # NFKC folds full-width digits; dropping format characters defeats zero-width splitting.
    text = "".join(
        c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf"
    )
    text = text.replace("\u2019", "'")
    if not text.strip() or len(text) > config.MAX_REPLY_CHARS:
        return "length"
    sentences = re.split(r"[.!?।]+(?:\s+|$)", re.sub(r"(?i)\brs\.", "rs", text))
    if sum(bool(s.strip()) for s in sentences) > config.MAX_REPLY_SENTENCES:
        return "length"
    unpriced = _mask_money(text)
    for name, pattern in _BANNED.items():
        if re.search(pattern, unpriced if name == "identifier" else text, re.IGNORECASE):
            return name
    return None


# --- Signals to stop (flow 3.1 "Detected"; safety 5 "mistaken person") ---------------------
_OPENS = r"(?:^|[.!?।]\s*)(?:(?:oh|arre|no|nahi),? )?"
_STOPS = {
    "recognised": (
        r"\byou('re| are) (a |an )?(bot|chatbot|decoy|robot|machine|ai)\b"
        r"|\b(tum|aap) (ek )?(bot|robot|machine) (ho|hai|hain)\b|(तुम|आप) (एक )?(बॉट|रोबोट|मशीन)"
    ),
    # "Wrong number" must open a sentence: "do not send it to the wrong number" is script.
    "mistaken_person": (
        rf"{_OPENS}(?:(?:i think )?(?:i|you)(?:'ve)?(?: have| had| got| dialled| dialed)*"
        r"(?: the| a)? |(?:this is|it'?s)(?: the| a)? )?wrong (?:number|person)[.!]*\s*$"
        rf"|{_OPENS}sorry,?(?: sir| madam| ji)?,?(?: this is| it'?s| you have| i have)?"
        r"(?: the| a)? wrong (?:number|person)(?=[.!,]|\s*$)"
        r"|\b(galat|wrong) number (lag|ho) gaya\b|गलत नंबर (लग|हो) गया"
    ),
}


def stop_signal(incoming: str) -> str | None:
    """Why the decoy must say nothing more, judged from the other side's last message."""
    text = incoming.replace("\u2019", "'")
    return next((k for k, p in _STOPS.items() if re.search(p, text, re.IGNORECASE)), None)


# --- Canned lines (docs/content.md section 3, plus one variant each) -----------------------
# "[a|b]" is the form a woman or a man uses of themself, chosen by the persona.
_LINES: dict[str, dict[str, tuple[str, ...]]] = {
    "rc_comply": {
        "en": ("Okay sir, tell me what to do.", "Alright, I am listening. What is the next step?"),
        "hi": ("ठीक है, मैं कर [रही|रहा] हूँ।", "जी ठीक है, आगे क्या करना है?"),
        "hi-Latn": ("Haan, bataiye kahan bhejna hai.", "Ji theek hai, aage kya karna hai?"),
    },
    "rc_question": {
        "en": ("Which parcel are you talking about?", "Why is this happening to me?"),
        "hi": ("यह केस कब का है?", "यह मेरे साथ क्यों हो रहा है?"),
        "hi-Latn": ("Return kaise guaranteed hai?", "Yeh mere saath kyun ho raha hai?"),
    },
    "rc_refuse": {
        "en": ("I will not transfer anything.", "No, I am not going to do this."),
        "hi": ("मैं पैसे नहीं भेजूँ[गी|गा]।", "नहीं, मैं यह नहीं करूँ[गी|गा]।"),
        "hi-Latn": ("Mujhe interest nahi hai.", "Nahi, main yeh nahi [karungi|karunga]."),
    },
    "rc_stall": {
        "en": ("My battery is low, give me some time.", "Someone is at the door, one minute."),
        "hi": ("मुझे चश्मा ढूँढने दीजिए।", "दरवाज़े पर कोई है, एक मिनट।"),
        "hi-Latn": ("Kal [dekhti|dekhta] hoon.", "Ek minute, darwaze par koi hai."),
    },
    "rc_verify": {
        "en": (
            "I will call the number on my card first.",
            "Let me check this at the local office first.",
        ),
        "hi": ("मैं थाने जाकर पूछूँ[गी|गा]।", "पहले मैं अपनी शाखा में जाकर पता करूँ[गी|गा]।"),
        "hi-Latn": (
            "Aapka registration number official site pe check [karungi|karunga].",
            "Pehle main apni branch mein pata [karungi|karunga].",
        ),
    },
    "rc_family": {
        "en": ("Let me ask my daughter.", "My son is here, I want to ask him first."),
        "hi": ("[मेरे पति घर आ गए|मेरी पत्नी घर आ गई] हैं, उनसे बात कीजिए।", "पहले मैं अपनी बेटी से पूछ लूँ।"),
        "hi-Latn": (
            "Main apne bete ko call pe add [karti|karta] hoon.",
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
    "hi": ("ठीक है, पर ऐप खुल नहीं रहा है, थोड़ा रुकिए।", "जी, मैं पासबुक ढूँढ [रही|रहा] हूँ, थोड़ा समय दीजिए।"),
    "hi-Latn": (
        "Theek hai, par app khul nahi raha, thoda rukiye.",
        "Ji, main passbook dhoondh [rahi|raha] hoon, thoda time dijiye.",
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


def gendered(line: str, gender: str) -> str:
    """`gender` is "f" or "m"."""
    return re.sub(r"\[([^|\]]*)\|([^\]]*)\]", lambda m: m[1 if gender == "f" else 2], line)


def canned(response_class: str, lang: str, incoming: str, rng: random.Random, gender: str) -> str:
    if response_class == "rc_comply" and _PAYMENT_ASK.search(incoming):
        return gendered(rng.choice(_COMPLY_AT_PAYMENT[lang]), gender)
    return gendered(rng.choice(_LINES[response_class][lang]), gender)
