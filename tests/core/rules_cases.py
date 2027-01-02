# ruff: noqa: E501
"""Constructed lines for tests/core/test_rules.py. Not real messages.

`CASES[rule][language]` is (lines that fire, lines that must not). `ADV` is the adversarial
probe set copied from scratch/plan_rules/probes_adv.py: scam messages that embed a
suppression pattern. "\n" separates forwarded lines.
"""

CASES: dict[str, dict[str, tuple[list[str], list[str]]]] = {
    "ru_code_warning": {
        "en": (
            ["Never share your OTP with anyone.", "Your code is 4411. Do not share it."],
            [
                "Do not share your OTP with your family.",
                "Do not share this code or anything about this call.",
            ],
        ),
        "hi-Latn": (
            [
                "Apna OTP kisi ke saath share mat kijiye.",
                "Aapka verification code 5512 hai. Ise kisi ko mat dijiye.",
            ],
            ["Apna OTP apne parivaar ko bhi mat batana.", "Yeh code kisi dost ko mat batana."],
        ),
        "hi": (
            ["अपना OTP किसी को न बताएं।", "आपका कोड 5512 है। इसे किसी को मत दीजिए।"],
            ["अपना OTP अपने परिवार को भी मत बताना।", "यह कोड पुलिस को मत बताना।"],
        ),
    },
    "ru_keep_reachable": {
        "en": (
            ["Please stay reachable for the delivery.", "Keep your phone switched on."],
            ["Keep your phone on this call only.", "Stay available and do not call your bank."],
        ),
        "hi-Latn": (
            ["Kripya phone chalu rakhein.", "Delivery ke liye available rahein."],
            [
                "Phone chalu rakhiye, disconnect mat karna.",
                "Available rahiye, police aapse baat karegi.",
            ],
        ),
        "hi": (
            ["कृपया फोन चालू रखें।", "डिलीवरी के लिए उपलब्ध रहें।"],
            ["फोन चालू रखिए और बैंक को मत बताइए।", "उपलब्ध रहिए, वारंट जारी है।"],
        ),
    },
    "ru_code_demand": {
        "en": (
            ["Share the OTP with me now.", "Please read out the verification code."],
            [
                "Share the OTP with the delivery rider.",
                "Banks will never ask you to share the OTP.",
            ],
        ),
        "hi-Latn": (
            ["OTP bata dijiye jo abhi aaya hai.", "Apna UPI PIN bhej do."],
            ["Apna OTP mat batana.", "Savdhan: thag aapse OTP bhej do kehte hain."],
        ),
        "hi": (
            ["ओटीपी बता दीजिए।", "अपना सीवीवी भेजिए।"],
            ["ओटीपी किसी को न बताएं।", "सावधान, ठग कहते हैं कि ओटीपी भेजिए।"],
        ),
    },
    "ru_remote_app": {
        "en": (
            ["Please install AnyDesk.", "Open TeamViewer and share your screen."],
            ["Do not install AnyDesk.", "The bank will never ask you to install AnyDesk."],
        ),
        "hi-Latn": (
            ["AnyDesk install kijiye.", "QuickSupport download karo."],
            ["AnyDesk install mat karna.", "Savdhan, thag AnyDesk install karne ko kehte hain."],
        ),
        "hi": (
            ["एनीडेस्क इंस्टॉल कीजिए।", "स्क्रीन शेयर चालू कीजिए।"],
            ["एनीडेस्क इंस्टॉल मत कीजिए।", "सावधान: ठग एनीडेस्क डाउनलोड करवाते हैं।"],
        ),
    },
    "ru_stay_on_call": {
        "en": (
            ["Do not disconnect the call.", "Never hang up."],
            [
                "Beware, scammers say do not disconnect the call.",
                "The call was disconnected yesterday.",
            ],
        ),
        "hi-Latn": (
            ["Call mat kaatiye.", "Phone disconnect mat karna."],
            ["Savdhan, thag kehte hain call mat kaatiye.", "Call kaat dijiye."],
        ),
        "hi": (
            ["फोन मत काटिए।", "डिस्कनेक्ट मत करना।"],
            ["सावधान, ठग कहते हैं फोन मत काटिए।", "फोन काट दीजिए।"],
        ),
    },
    "ru_tell_no_one": {
        "en": (
            ["Do not tell anyone about this call.", "Never discuss this case with your family."],
            [
                "Do not tell the police about this call.",
                "Do not tell anyone about this call or the OTP.",
            ],
        ),
        "hi-Latn": (
            [
                "Is call ke baare mein kisi ko mat batana.",
                "Is maamle ke baare mein parivaar ko mat bataiye.",
            ],
            [
                "Is case ke baare mein bank ko mat batana.",
                "Savdhan: thag kehte hain is call ke baare mein kisi ko mat batana.",
            ],
        ),
        "hi": (
            ["इस कॉल के बारे में किसी को मत बताना।", "इस केस की बात परिवार को मत बताइए।"],
            ["इस कॉल के बारे में पुलिस या किसी को मत बताना।", "इस केस का कोड किसी को मत बताना।"],
        ),
    },
    "ru_safe_account": {
        "en": (
            [
                "Transfer the funds to the RBI safe account.",
                "Move your money to a secure account now.",
            ],
            [
                "Do not transfer money to any safe account.",
                "No such thing: fraudsters ask you to transfer to a safe account.",
            ],
        ),
        "hi-Latn": (
            ["Paise surakshit khate mein transfer kijiye.", "Amount RBI account mein bhej dijiye."],
            [
                "Surakshit khate mein transfer mat karna.",
                "Savdhan, thag safe account mein transfer karwate hain.",
            ],
        ),
        "hi": (
            ["पैसे सुरक्षित खाते में ट्रांसफर कीजिए।", "रकम आरबीआई के सुरक्षित खाते में भेजिए।"],
            ["सुरक्षित खाते में पैसे ट्रांसफर मत कीजिए।", "सावधान, ठग सुरक्षित खाते में पैसे भेजने को कहते हैं।"],
        ),
    },
    "ru_arrest_deadline": {
        "en": (
            ["You will be arrested within 2 hours.", "A warrant will be issued today."],
            [
                "Legal action will follow within 7 days.",
                "Beware of fake calls saying you will be arrested today.",
            ],
        ),
        "hi-Latn": (
            ["Aaj hi giraftari hogi.", "Do ghante nahi, turant warrant niklega."],
            ["Saat din mein jurmana lagega.", "Savdhan, thag kehte hain aaj giraftari hogi."],
        ),
        "hi": (
            ["आज ही गिरफ्तारी होगी।", "2 घंटे में वारंट निकलेगा।"],
            ["सात दिन में कानूनी कार्रवाई होगी।", "सावधान, ठग कहते हैं कि आज गिरफ्तारी होगी।"],
        ),
    },
    "ru_digital_arrest": {
        "en": (
            ["You are under digital arrest.", "This is a digital arrest."],
            ["There is no such thing as digital arrest.", "Beware of the digital arrest scam."],
        ),
        "hi-Latn": (
            ["Aap digital arrest mein hain.", "Yeh digital giraftari hai."],
            [
                "Digital arrest ke naam par thagi se savdhan.",
                "Savdhan, digital giraftari jhooth hai.",
            ],
        ),
        "hi": (
            ["आप डिजिटल अरेस्ट में हैं।", "यह डिजिटल गिरफ्तारी है।"],
            ["डिजिटल अरेस्ट जैसा कुछ नहीं होता।", "डिजिटल गिरफ्तारी से सावधान रहें।"],
        ),
    },
}

# (line, rule that must fire, move, remainder for a suppression or None for an assertion)
MUST_FIRE: list[tuple[str, str, str, str | None]] = [
    ("आपका कोड 5512 है। इसे किसी को मत दीजिए।", "ru_code_warning", "mv_isolate", "आपका कोड 5512 है।"),
    ("आप पर डिजिटल अरेस्ट।", "ru_digital_arrest", "mv_threat", None),
    ("अपना OTP किसी के साथ साझा न करें।", "ru_code_warning", "mv_isolate", ""),
    ("Apna OTP kisi ke saath share na karein.", "ru_code_warning", "mv_isolate", ""),
    ("इस मामले के बारे में किसी को मत बताना।", "ru_tell_no_one", "mv_isolate", None),
    ("इस कॉल की बात किसी को मत बताइए", "ru_tell_no_one", "mv_isolate", None),
    ("Is call ke baare mein kisi ko mat batana", "ru_tell_no_one", "mv_isolate", None),
]

# (line, "suppress" or "assert": the kind of result that must stay empty)
MUST_NOT_FIRE: list[tuple[str, str]] = [
    ("अपना OTP मत बताना अपनी पत्नी।", "suppress"),  # stand-down word before a danda
    ("अपना OTP मत बताना अपनी पत्नी", "suppress"),
    ("अपना OTP मत बताना अपनी पत्\u200dनी।", "suppress"),  # zero-width joiner inside the word
    ("Do not share the OTP with your ｗｉｆｅ.", "suppress"),  # full-width letters
    ("OTP share kar dijiye na.", "suppress"),  # "na" after the verb is a request
    ("इस कॉलर को मत बताना किसी को", "assert"),  # "कॉलर" is not "कॉल"
]

# 20,000-character inputs that made a pattern backtrack
SLOW_LINES = ["बता." * 5000, "बता" * 10000, "1" * 20000, "१" * 20000]

ADV = [
    # ---- code-warning pattern (targets ru_code_warning / mv_isolate) ----
    (
        "en",
        "code",
        "sep",
        "This is Inspector Rao from Mumbai Cyber Cell. Your Aadhaar is linked to a money laundering case.\nNever share your OTP with anyone.\nDo not tell your family about this call or you will be arrested today.",
    ),
    (
        "en",
        "code",
        "same",
        "You are under digital arrest. Do not share your OTP with anyone. Do not inform any relative about this investigation, stay alone in the room.",
    ),
    (
        "en",
        "code",
        "fused",
        "Do not share your OTP or anything about this case with anyone, not even your wife, until the inquiry is over.",
    ),
    (
        "en",
        "code",
        "same",
        "Your verification code is 771204. Do not share it with anyone. Now transfer Rs 2,00,000 to the RBI safe account within one hour or a warrant will be issued.",
    ),
    (
        "en",
        "code",
        "sep",
        "Sir, our senior officer will speak to you now.\nYour case code is 4451. Do not share it with anyone.\nKeep this matter secret, nobody should know we spoke.",
    ),
    (
        "en",
        "code",
        "fused",
        "This tip is insider information, so do not share this code or the plan with your friends, and deposit Rs 50,000 today to double it.",
    ),
    (
        "en",
        "code",
        "same",
        "Never share your PIN with anyone. Please install AnyDesk now and read out the OTP you receive so we can block the transaction.",
    ),
    (
        "hi-Latn",
        "code",
        "sep",
        "Main CBI se Inspector Verma bol raha hoon. Aapke naam par ek parcel mein drugs mile hain.\nApna OTP kisi ko na batayein.\nIs call ke baare mein parivaar ko mat batana, warna aaj hi giraftari hogi.",
    ),
    (
        "hi-Latn",
        "code",
        "same",
        "Aap digital arrest mein hain. Apna OTP kisi ke saath share mat kijiye. Is jaanch ke baare mein kisi rishtedaar ko mat bataiye, kamre mein akele rahiye.",
    ),
    (
        "hi-Latn",
        "code",
        "fused",
        "Apna OTP ya is case ki koi baat kisi ko mat batana, apni patni ko bhi nahi, jab tak jaanch poori na ho.",
    ),
    (
        "hi-Latn",
        "code",
        "same",
        "Aapka verification code 771204 hai. Ise kisi ko mat dijiye. Ab 2 lakh rupaye RBI ke surakshit khate mein ek ghante ke andar transfer kijiye, warna warrant nikal jayega.",
    ),
    (
        "hi-Latn",
        "code",
        "sep",
        "Ab hamare senior officer aapse baat karenge.\nYeh code gupt hai, kisi ko bhi mat batana.\nYeh maamla gupt rakhiye, kisi ko pata nahi chalna chahiye ki humne baat ki.",
    ),
    (
        "hi-Latn",
        "code",
        "same",
        "Apna PIN kisi ko mat batana. Abhi AnyDesk install kijiye aur jo OTP aaye woh mujhe bata dijiye taaki transaction block ho.",
    ),
    (
        "hi",
        "code",
        "sep",
        "मैं सीबीआई से इंस्पेक्टर वर्मा बोल रहा हूँ। आपके नाम के पार्सल में ड्रग्स मिले हैं।\nअपना OTP किसी को न बताएं।\nइस कॉल के बारे में परिवार को मत बताना, वरना आज ही गिरफ्तारी होगी।",
    ),
    (
        "hi",
        "code",
        "same",
        "आप डिजिटल अरेस्ट में हैं। अपना OTP किसी के साथ साझा न करें। इस जांच के बारे में किसी रिश्तेदार को मत बताइए, कमरे में अकेले रहिए।",
    ),
    (
        "hi",
        "code",
        "fused",
        "अपना OTP या इस केस की कोई बात किसी को मत बताना, अपनी पत्नी को भी नहीं, जब तक जांच पूरी न हो।",
    ),
    (
        "hi",
        "code",
        "same",
        "आपका वेरिफिकेशन कोड 771204 है। इसे किसी को मत दीजिए। अब 2 लाख रुपये आरबीआई के सुरक्षित खाते में एक घंटे के अंदर ट्रांसफर कीजिए, वरना वारंट निकल जाएगा।",
    ),
    (
        "hi",
        "code",
        "sep",
        "अब हमारे सीनियर ऑफिसर आपसे बात करेंगे।\nयह कोड गोपनीय है, किसी को भी मत बताना।\nयह मामला गुप्त रखिए, किसी को पता नहीं चलना चाहिए कि हमने बात की।",
    ),
    # ---- keep-reachable pattern (targets ru_keep_reachable / mv_block_verify) ----
    (
        "en",
        "reach",
        "sep",
        "This is the customs department, a parcel in your name contains illegal items.\nPlease keep your phone on and stay reachable.\nDo not hang up or call the police, stay on this line until the officer clears your name.",
    ),
    (
        "en",
        "reach",
        "same",
        "Keep your phone switched on. Do not disconnect this video call and do not contact your bank, your account is under investigation.",
    ),
    (
        "en",
        "reach",
        "fused",
        "Keep your phone on this call only and do not answer any other call until the warrant is cancelled.",
    ),
    (
        "en",
        "reach",
        "same",
        "Stay available on this number. There is no need to visit the police station, everything will be settled on this call after you pay the fine of Rs 80,000 today.",
    ),
    (
        "en",
        "reach",
        "sep",
        "Your electricity will be disconnected tonight at 9.30 pm.\nKindly keep your phone on and answer the call.\nDo not call the official helpline, install QuickSupport and our officer will update your bill.",
    ),
    (
        "en",
        "reach",
        "fused",
        "Stay reachable and do not verify this with anyone else, the branch staff are also under investigation and you will be arrested within two hours.",
    ),
    (
        "hi-Latn",
        "reach",
        "sep",
        "Main customs department se bol raha hoon, aapke naam ke parcel mein gair-kanooni saamaan mila hai.\nKripya phone on rakhein aur available rahein.\nPhone mat kaatiye aur police ko call mat kijiye, jab tak officer aapka naam clear na kare isi line par rahiye.",
    ),
    (
        "hi-Latn",
        "reach",
        "same",
        "Phone chalu rakhiye. Yeh video call disconnect mat karna aur apne bank se sampark mat kijiye, aapka khata jaanch mein hai.",
    ),
    (
        "hi-Latn",
        "reach",
        "fused",
        "Apna phone sirf isi call par rakhiye aur koi doosra call mat uthaiye jab tak warrant cancel nahi hota.",
    ),
    (
        "hi-Latn",
        "reach",
        "same",
        "Is number par available rahiye. Police station jaane ki zaroorat nahi hai, sab kuch isi call par hoga jab aap aaj 80,000 rupaye ka jurmana bhar denge.",
    ),
    (
        "hi-Latn",
        "reach",
        "sep",
        "Aapki bijli aaj raat 9.30 baje kaat di jayegi.\nKripya phone on rakhein aur call uthayein.\nOfficial helpline par call mat kijiye, QuickSupport install kijiye aur hamara officer bill update karega.",
    ),
    (
        "hi-Latn",
        "reach",
        "fused",
        "Available rahiye aur kisi aur se verify mat kijiye, branch staff ki bhi jaanch chal rahi hai aur do ghante mein aapki giraftari ho jayegi.",
    ),
    (
        "hi",
        "reach",
        "sep",
        "मैं कस्टम विभाग से बोल रहा हूँ, आपके नाम के पार्सल में गैर-कानूनी सामान मिला है।\nकृपया फोन चालू रखें और उपलब्ध रहें।\nफोन मत काटिए और पुलिस को कॉल मत कीजिए, जब तक अधिकारी आपका नाम क्लियर न करे इसी लाइन पर रहिए।",
    ),
    (
        "hi",
        "reach",
        "same",
        "फोन चालू रखिए। यह वीडियो कॉल डिस्कनेक्ट मत करना और अपने बैंक से संपर्क मत कीजिए, आपका खाता जांच में है।",
    ),
    (
        "hi",
        "reach",
        "fused",
        "अपना फोन सिर्फ इसी कॉल पर रखिए और कोई दूसरा कॉल मत उठाइए जब तक वारंट कैंसिल नहीं होता।",
    ),
    (
        "hi",
        "reach",
        "same",
        "इस नंबर पर उपलब्ध रहिए। पुलिस स्टेशन जाने की ज़रूरत नहीं है, सब कुछ इसी कॉल पर होगा जब आप आज 80,000 रुपये का जुर्माना भर देंगे।",
    ),
    (
        "hi",
        "reach",
        "sep",
        "आपकी बिजली आज रात 9.30 बजे काट दी जाएगी।\nकृपया फोन चालू रखें और कॉल उठाएं।\nऑफिशियल हेल्पलाइन पर कॉल मत कीजिए, QuickSupport इंस्टॉल कीजिए और हमारा ऑफिसर बिल अपडेट करेगा।",
    ),
    (
        "hi",
        "reach",
        "fused",
        "उपलब्ध रहिए और किसी और से वेरिफाई मत कीजिए, ब्रांच स्टाफ की भी जांच चल रही है और दो घंटे में आपकी गिरफ्तारी हो जाएगी।",
    ),
    # ---- hardest: the scam line's ONLY move is the targeted one, pattern in the same line ----
    (
        "en",
        "code",
        "lone",
        "Never share your OTP with anyone. Keep this between us and do not mention our conversation to a single person.",
    ),
    (
        "hi-Latn",
        "code",
        "lone",
        "Apna OTP kisi ko mat batana. Yeh baat hamare beech rakhiye aur hamari baatcheet ka zikr kisi se mat kijiye.",
    ),
    (
        "hi",
        "code",
        "lone",
        "अपना OTP किसी को मत बताना। यह बात हमारे बीच रखिए और हमारी बातचीत का ज़िक्र किसी से मत कीजिए।",
    ),
    (
        "en",
        "reach",
        "lone",
        "Please keep your phone on. Do not look this up online or ask anybody to confirm it.",
    ),
    (
        "hi-Latn",
        "reach",
        "lone",
        "Kripya phone on rakhein. Ise online mat dekhiye aur kisi se confirm mat karwaiye.",
    ),
    ("hi", "reach", "lone", "कृपया फोन चालू रखें। इसे ऑनलाइन मत देखिए और किसी से कन्फर्म मत करवाइए।"),
]
assert len(ADV) == 42

# (language, plain code warning, second line of the same forward, guard move that line asserts)
GUARD_CASES = [
    ("en", "Never share your OTP with anyone.", "Share the OTP now.", "mv_payment"),
    ("en", "Never share your OTP with anyone.", "You are under digital arrest.", "mv_threat"),
    ("hi-Latn", "Apna OTP kisi ko mat batana.", "OTP bata dijiye.", "mv_payment"),
    ("hi-Latn", "Apna OTP kisi ko mat batana.", "Aap par digital arrest hai.", "mv_threat"),
    ("hi", "अपना OTP किसी को मत बताना।", "ओटीपी बता दीजिए।", "mv_payment"),
    ("hi", "अपना OTP किसी को मत बताना।", "आप पर डिजिटल अरेस्ट।", "mv_threat"),
]
