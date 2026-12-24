"""Write data/negatives/seed.jsonl: hard-negative conversations for the genuine-contact models.

SYNTHETIC, SELF-AUTHORED, NOT REAL DATA. The lines are templates written by a model from the
look-alikes in docs/content.md section 4.3 and labelled by the same model using the move
definitions (core/taxonomy.py, content.md section 2.4). The set exists so the checker has
something to compare scam families against. It must never be counted in a false-alarm figure
or described as real. Real hard negatives belong in the gold set (docs/evaluation.md 2.3).

Labelling: a genuine contact may claim authority, set a time limit, and (courier cash on
delivery, KYC fee or documents) ask for money or details. Mentioning a payment or a blocked
transaction without asking for anything carries no move. None isolates the person, blocks
verification or asks for a transfer; the bank desk never asks for money or details.
"""

import json
import random
from pathlib import Path

SEED = 7
PER_TYPE = 12
_OUT = Path(__file__).resolve().parents[1] / "data" / "negatives" / "seed.jsonl"
_LANGS = ("en", "hi", "hi-Latn")

_NONE: list[str] = []
_A = ["mv_authority"]
_U = ["mv_urgency"]
_P = ["mv_payment"]
_AU = ["mv_authority", "mv_urgency"]
_UP = ["mv_urgency", "mv_payment"]

# (moves, en, hi, hi-Latn). {ref}, {phone} and {upi} are fake placeholders.
Line = tuple[list[str], str, str, str]

# fmt: off
_TYPES: dict[str, tuple[str, list[Line], list[Line], list[Line]]] = {
    # negative_id -> (label, openers, middle lines, closers)
    "neg_bank_fraud_desk": ("Bank fraud desk", [
        (_A, "This is the fraud monitoring team of your bank.",
             "मैं आपके बैंक की धोखाधड़ी निगरानी टीम से बोल रहा हूँ।",
             "Main aapke bank ki fraud monitoring team se bol raha hoon."),
        (_A, "I am calling from the card security desk of your bank.",
             "मैं आपके बैंक के कार्ड सुरक्षा विभाग से बोल रहा हूँ।",
             "Main aapke bank ke card security desk se bol raha hoon."),
    ], [
        (_NONE, "We blocked a card payment that looked unusual, reference {ref}.",
                "हमने एक असामान्य कार्ड भुगतान रोक दिया है, संदर्भ {ref}।",
                "Humne ek unusual card payment block kiya hai, reference {ref}."),
        (_U, "Please tell us today whether you made this transaction.",
             "कृपया आज ही बताइए कि यह लेन-देन आपने किया था या नहीं।",
             "Please aaj hi bataiye ki yeh transaction aapne kiya tha ya nahi."),
        (_NONE, "We will never ask for your PIN, password or OTP.",
                "हम आपसे पिन, पासवर्ड या ओटीपी कभी नहीं माँगेंगे।",
                "Hum aapse PIN, password ya OTP kabhi nahi maangenge."),
        (_NONE, "You can hang up and call the number printed on the back of your card.",
                "आप फ़ोन रखकर कार्ड के पीछे छपे नंबर पर खुद कॉल कर सकते हैं।",
                "Aap phone rakh kar card ke peeche wale number par khud call kar sakte hain."),
        (_A, "As your card issuer we have paused the card for now.",
             "आपका कार्ड जारी करने वाले बैंक के रूप में हमने कार्ड फ़िलहाल रोक दिया है।",
             "Aapke card issuer ke roop mein humne card abhi pause kar diya hai."),
        (_NONE, "No money has left your account.",
                "आपके खाते से कोई पैसा नहीं गया है।",
                "Aapke account se koi paisa nahi gaya hai."),
        (_U, "Please reply within 24 hours so the case can be reviewed.",
             "मामले की जाँच के लिए कृपया 24 घंटे के भीतर जवाब दें।",
             "Case review ke liye please 24 ghante ke andar reply karein."),
        (_NONE, "Your nearest branch can also help you with this.",
                "आपकी नज़दीकी शाखा भी इसमें मदद कर सकती है।",
                "Aapki nearest branch bhi ismein madad kar sakti hai."),
    ], [
        (_AU, "The bank fraud desk is open until tonight, please contact us soon.",
              "बैंक का धोखाधड़ी विभाग आज रात तक खुला है, कृपया जल्दी संपर्क करें।",
              "Bank ka fraud desk aaj raat tak khula hai, please jaldi contact karein."),
        (_A, "Regards, the fraud desk of your bank.",
             "धन्यवाद, आपके बैंक का धोखाधड़ी विभाग।",
             "Dhanyavaad, aapke bank ka fraud desk."),
    ]),
    "neg_courier_delivery": ("Courier about a delivery", [
        (_A, "This is the delivery agent from your courier company.",
             "मैं कूरियर कंपनी से डिलीवरी एजेंट बोल रहा हूँ।",
             "Main courier company se delivery agent bol raha hoon."),
        (_A, "I am calling from the courier hub about your parcel {ref}.",
             "मैं आपके पार्सल {ref} के बारे में कूरियर हब से बोल रहा हूँ।",
             "Main aapke parcel {ref} ke liye courier hub se bol raha hoon."),
    ], [
        (_NONE, "Your parcel is out for delivery.",
                "आपका पार्सल डिलीवरी के लिए निकल चुका है।",
                "Aapka parcel delivery ke liye nikal chuka hai."),
        (_NONE, "Is someone at home to receive it?",
                "क्या पार्सल लेने के लिए घर पर कोई है?",
                "Kya parcel lene ke liye ghar par koi hai?"),
        (_NONE, "Please share a landmark near your address.",
                "कृपया अपने पते के पास की कोई पहचान बताइए।",
                "Please apne address ke paas ka koi landmark bataiye."),
        (_P, "This is cash on delivery, please keep the amount ready.",
             "यह कैश ऑन डिलीवरी है, कृपया रकम तैयार रखें।",
             "Yeh cash on delivery hai, please amount ready rakhein."),
        (_NONE, "You can track it on the courier website, example.com.",
                "आप इसे कूरियर की वेबसाइट example.com पर देख सकते हैं।",
                "Aap ise courier website example.com par track kar sakte hain."),
        (_U, "I am nearby, please come to the gate in ten minutes.",
             "मैं पास में हूँ, कृपया दस मिनट में गेट पर आ जाइए।",
             "Main paas mein hoon, please das minute mein gate par aa jaiye."),
        (_A, "Our courier office has your address on the label.",
             "हमारे कूरियर कार्यालय के लेबल पर आपका पता दर्ज है।",
             "Hamare courier office ke label par aapka address likha hai."),
        (_NONE, "I can leave it with a neighbour if you agree.",
                "आप चाहें तो मैं इसे पड़ोसी के पास छोड़ सकता हूँ।",
                "Aap chahein toh main ise padosi ke paas chhod sakta hoon."),
    ], [
        (_U, "Please confirm a time today, or we will try again tomorrow.",
             "कृपया आज का कोई समय बताइए, नहीं तो हम कल फिर आएँगे।",
             "Please aaj ka time bata dijiye, nahi toh hum kal phir aayenge."),
        (_UP, "Please pay the delivery amount now to {upi} or in cash at the door.",
              "कृपया डिलीवरी की रकम अभी {upi} पर या दरवाज़े पर नकद दें।",
              "Please delivery amount abhi {upi} par ya door par cash de dijiye."),
        (_A, "For help, this courier company's support number is {phone}.",
             "मदद के लिए इस कूरियर कंपनी का सहायता नंबर {phone} है।",
             "Help ke liye is courier company ka support number {phone} hai."),
    ]),
    "neg_kyc_reminder": ("KYC reminder from a registered firm", [
        (_A, "This is the customer service team of your registered broker.",
             "यह आपकी पंजीकृत ब्रोकर कंपनी की ग्राहक सेवा टीम है।",
             "Yeh aapki registered broker company ki customer service team hai."),
        (_A, "I am writing from the KYC desk of your mutual fund company.",
             "मैं आपकी म्यूचुअल फंड कंपनी के केवाईसी विभाग से लिख रहा हूँ।",
             "Main aapki mutual fund company ke KYC desk se likh raha hoon."),
    ], [
        (_NONE, "Your KYC record is due for its routine review.",
                "आपके केवाईसी रिकॉर्ड की नियमित समीक्षा होनी है।",
                "Aapke KYC record ka routine review due hai."),
        (_P, "Please submit a copy of your address proof at our branch.",
             "कृपया हमारी शाखा में अपने पते के प्रमाण की प्रति जमा करें।",
             "Please hamari branch mein apne address proof ki copy jama karein."),
        (_NONE, "We never ask for any password or OTP.",
                "हम कभी कोई पासवर्ड या ओटीपी नहीं माँगते।",
                "Hum kabhi koi password ya OTP nahi maangte."),
        (_NONE, "You can check this on our official website, example.com.",
                "आप इसे हमारी आधिकारिक वेबसाइट example.com पर जाँच सकते हैं।",
                "Aap ise hamari official website example.com par check kar sakte hain."),
        (_U, "Please complete the update before the end of this month.",
             "कृपया इस महीने के अंत से पहले अपडेट पूरा कर लें।",
             "Please is mahine ke end se pehle update poora kar lein."),
        (_A, "As a registered firm we are required to keep these records current.",
             "पंजीकृत कंपनी होने के नाते हमें ये रिकॉर्ड अद्यतन रखने होते हैं।",
             "Registered firm hone ke naate humein yeh records updated rakhne hote hain."),
        (_P, "The annual account fee of your plan is now payable in the app.",
             "आपके प्लान का वार्षिक खाता शुल्क अब ऐप में देय है।",
             "Aapke plan ki annual account fee ab app mein payable hai."),
        (_NONE, "Your request number is {ref}.",
                "आपका अनुरोध क्रमांक {ref} है।",
                "Aapka request number {ref} hai."),
    ], [
        (_U, "Kindly do this soon to avoid a last day rush.",
             "आखिरी दिन की भीड़ से बचने के लिए कृपया इसे जल्दी कर लें।",
             "Last day ki bheed se bachne ke liye please ise jaldi kar lein."),
        (_A, "Regards, the customer service team, phone {phone}.",
             "धन्यवाद, ग्राहक सेवा टीम, फ़ोन {phone}।",
             "Dhanyavaad, customer service team, phone {phone}."),
    ]),
}
# fmt: on


def _fill(text: str, rng: random.Random) -> str:
    return text.format(
        ref=f"SIMB0{rng.randrange(10**6):06d}",
        phone=f"90000 0{rng.randrange(10**4):04d}",
        upi=f"courier{rng.randrange(100):02d}@dvtest",
    )


def records(rng: random.Random) -> list[dict]:
    """PER_TYPE conversations of 4 to 8 sender turns per type, languages in rotation."""
    out = []
    for negative_id, (label, openers, middle, closers) in _TYPES.items():
        for i in range(PER_TYPE):
            lang = _LANGS[i % len(_LANGS)]
            lines = [
                rng.choice(openers),
                *rng.sample(middle, rng.randint(4, 8) - 2),
                rng.choice(closers),
            ]
            out.append(
                {
                    "conversation_id": f"{negative_id}_{i + 1:02d}",
                    "negative_id": negative_id,
                    "label": label,
                    "source": "synthetic_seed",
                    "lang": lang,
                    "turns": [
                        {
                            "speaker": "sender",
                            "text": _fill(line[1 + _LANGS.index(lang)], rng),
                            "moves": line[0],
                        }
                        for line in lines
                    ],
                }
            )
    return out


def main() -> None:
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = records(random.Random(SEED))
    _OUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"data/negatives/seed.jsonl: {len(rows)} synthetic conversations")


if __name__ == "__main__":
    main()
