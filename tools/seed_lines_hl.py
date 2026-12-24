"""Hinglish (Hindi in Latin script) templates for the SYNTHETIC, self-authored seed set.

Invented lines, not real data. Above `--` is training, below is calibration.
"""

from core.taxonomy import (
    MV_ACCUSATION,
    MV_AUTHORITY,
    MV_BLOCK_VERIFY,
    MV_HANDOFF,
    MV_INSTALL,
    MV_ISOLATE,
    MV_PAYMENT,
    MV_PROOF_PROP,
    MV_RAPPORT,
    MV_REWARD,
    MV_THREAT,
    MV_URGENCY,
)

SLOTS = {
    "name": ["Sharma", "Verma", "Singh", "Mishra"],
    "org": ["Cyber Cell", "Customs Department", "Telecom Department", "Narcotics Bureau"],
    "n": ["10", "20", "30", "45"],
    "amt": ["5,000 rupaye", "25,000 rupaye", "80,000 rupaye", "do lakh rupaye"],
    "upi": ["verify@dvtest", "desk@dvtest", "fees@dvtest"],
    "acct": ["SIMB0123456", "SIMB0654321", "SIMB0009871"],
    "phone": ["90000 01111", "90000 02222", "90000 03333"],
    "url": ["example.com/app", "example.com/help", "example.com/support"],
}
OPENERS = ["", "Sir, ", "Madam ji, ", "Suniye, ", "Hello ji. "]

MOVES = {
    MV_AUTHORITY: """
Main {org} se officer {name} bol raha hoon.
Yeh {org} ka head office hai.
Aap {org} ke senior inspector se baat kar rahe hain.
Main {org} mein investigating officer hoon.
Mera naam {name} hai aur main sarkari officer hoon.
Hum {org} ki taraf se call kar rahe hain.
Yeh regulator office se official call hai.
Main ek registered brokerage company ka certified advisor hoon.
{org} se deputy commissioner {name} baat kar raha hoon.
--
Main {org} ke investigator ki haisiyat se baat kar raha hoon.
Aapka call {org} ki legal wing se juda hai.
Main reserve bank ki enforcement team se hoon.
Main duty magistrate bol raha hoon.
""",
    MV_ACCUSATION: """
Aapki ID wale SIM se logon ko thaga gaya hai.
Money laundering case mein aapka naam aaya hai.
Aapke bheje hue parcel mein banned drugs pakde gaye hain.
Aapke bank account se chori ka paisa bheja gaya hai.
Aapke mobile number ke khilaf complaint darj hui hai.
Aap identity fraud ki jaanch mein suspect hain.
Aapke phone number se illegal ads dale gaye hain.
Aapke documents smuggling gang se jude paye gaye hain.
Record ke hisaab se aapko crime ka {amt} mila hai.
--
Pakde gaye aadmi ne bola hai ki aapne use apna account becha tha.
Aapke courier mein doosron ke kai passport mile hain.
Terror funding ki file mein aapke card ka number hai.
Complaint karne wale ne aapko aaropi bataya hai.
""",
    MV_THREAT: """
Aapko custody mein le liya jayega.
Aapke saare account band kar diye jayenge.
Hum police ko aapke ghar bhej denge.
Cooperate nahi kiya toh aap par criminal case hoga.
Aapka SIM kaat diya jayega aur number block hoga.
Iske liye aapko saat saal ki jail ho sakti hai.
Aapka passport hamesha ke liye cancel kar diya jayega.
{amt} ka jurmana lagega aur property seize hogi.
Mana kiya toh aapka naam criminal ke roop mein chhapega.
--
Police aapko aapke office se utha le jayegi.
Matter clear nahi hua toh jail jaana padega.
Aapka salary account poori tarah lock ho jayega.
Humein non-bailable warrant nikalna padega.
""",
    MV_ISOLATE: """
Is baatcheet ke baare mein kisi ko mat batana.
Yeh baat apni family se chhupa kar rakhiye.
Is matter par doston se discuss nahi karna hai.
Case confidential hai, apni wife ko bhi mat bataiye.
Ghar mein kisi ko pata nahi chalna chahiye ki hum kya baat kar rahe hain.
Kisi se share kiya toh woh bhi phas jayega.
Alag kamre mein jaiye jahan koi sun na sake.
Yeh mauka sirf hum dono ke beech rehna chahiye.
Kisi group mein ya rishtedaron ko iski khabar mat dijiye.
--
Aapke bachchon ko iska pata nahi lagna chahiye.
Yeh poori tarah private hai, colleagues se ek shabd bhi nahi.
Darwaza band kar lijiye aur husband ko mat sunne dijiye.
Kanoon ke hisaab se aap parents ko nahi bata sakte.
""",
    MV_URGENCY: """
Yeh kaam {n} minute ke andar karna hoga.
Time bahut kam hai, turant kijiye.
Aaj shaam paanch baje se pehle yeh pura hona chahiye.
{n} minute mein yeh mauka khatam ho jayega.
Abhi ke abhi kijiye, hum wait nahi kar sakte.
Ise complete karne ka aaj aakhri din hai.
Jaldi kijiye, aaj raat ke liye kuch hi seat bachi hain.
Foran jawab dijiye, ghadi chal rahi hai.
Aapke paas sirf aadhi raat tak ka time hai.
--
Der bilkul nahi, isi ghante mein karna hai.
Yeh offer {n} second mein khatam ho jayega.
Jaldi kariye, deadline lagbhag nikal chuki hai.
Main aapke liye ise sirf shaam tak rok sakta hoon.
""",
    MV_PROOF_PROP: """
Yeh ID card dekhiye, is par mera badge number hai.
Main aapke naam ka arrest warrant bhej raha hoon.
Yeh court ki seal wala sarkari letter hai.
Humare members ke pichle hafte ke profit ka screenshot dekhiye.
Maine case file ki copy attach kar di hai.
Aapka complaint reference number {n}917 hai, likh lijiye.
Humari company ke registration ka yeh certificate dekhiye.
Is photo mein parcel par aapka naam likha hai.
Yakeen ke liye mera badge number note kar lijiye.
--
FIR ki copy bheji hai, khol kar apna naam padhiye.
Yeh video dekhiye jisme member apni kamai nikal raha hai.
Screen par jo stamp wala notice hai woh court ka hai.
Humare licence ka document dekh lijiye.
""",
    MV_BLOCK_VERIFY: """
Call par bane rahiye, aap phone nahi kaat sakte.
Is baare mein apne bank ko call mat kijiye.
Thane jaane ki zarurat nahi, sab yahin se hoga.
Camera on rakhiye aur phone band mat karna.
Ise kahin aur check karne ki koi zarurat nahi hai.
Internet par search karne se jaanch ko nuksan hoga.
Line kati toh hum aapki madad nahi kar payenge.
Jab tak pura na ho koi doosra call mat uthaiye.
Branch manager se mat poochiye, woh bhi shamil ho sakta hai.
--
Raat bhar connected rahiye aur video chalne dijiye.
Confirm karne ke liye helpline se contact nahi karna hai.
Company se poochne ki zarurat nahi, meri baat par bharosa karein.
Doosra phone alag rakhiye aur kuch bhi search mat kijiye.
""",
    MV_REWARD: """
Aapko har mahine tees percent pakka profit milega.
Verification ke baad aapka saara paisa wapas kar diya jayega.
Aaj join kijiye aur apna investment double kijiye.
Cooperate karenge toh case se aapka naam hata denge.
Aapne {amt} ka inaam jeeta hai.
Humare members bina risk ke har hafte {amt} kamate hain.
Aapko clean chit milegi aur saare aarop khatam honge.
Mere steps follow karein toh aapka loan maaf karwa dunga.
Fayda pakka hai, nuksan ho hi nahi sakta.
--
Ek mahine mein aapki capital paanch guna ho jayegi.
Humari madad kijiye, court aapke favour mein file band kar dega.
{amt} ka cash bonus aapka wait kar raha hai.
Aapka ek ek rupaya wapas dilwayenge.
""",
    MV_RAPPORT: """
Dariye mat, main aapke saath hoon.
Aap imandar insaan lagte hain, isliye madad karna chahta hoon.
Mujhe apna beta hi samajhiye.
Main samajhta hoon aap pareshan hain, hum saath milkar niklenge.
Main apne sabhi members ko family maanta hoon.
Mujh par pura bharosa kijiye, main bhi is halat mein raha hoon.
Aap achhe aadmi hain isliye aapko yeh bata raha hoon.
Gehri saans lijiye, main aapko kuch nahi hone dunga.
Ab hum dost hain, jo mann mein ho poochiye.
--
Sach kahoon toh aap mujhe mere papa ki yaad dilate hain.
Is pure time main khud aapke saath khada rahunga.
Maine bhi zero se shuru kiya tha, aapki chinta samajhta hoon.
Befikar rahiye, aap safe haathon mein hain.
""",
    MV_HANDOFF: """
Ab main aapka call apne senior ko transfer kar raha hoon.
Rukiye, aapko investigating officer se jod raha hoon.
Aage aapka matter mere senior dekhenge.
Aapko humare chief analyst ki chat mein add kar raha hoon.
Ab aapse deputy commissioner sahab baat karenge.
Main aapko verification department ke head ke paas bhej raha hoon.
Iske baad humare finance manager aapko message karenge.
Aapki file CBI team ko bhej di hai, woh baat karenge.
Baaki kaam {name} sir sambhalenge.
--
Line par agle vyakti sarkari vakeel honge.
Main aapko apne boss se milwa raha hoon.
Kal se meri assistant coordinator aapko dekhengi.
Thoda rukiye, bade officer ab video par aa rahe hain.
""",
    MV_INSTALL: """
Is link {url} se app download kijiye.
Apni screen share kijiye taaki main bata sakun.
Abhi bheja hua remote support tool install kijiye.
Link daba kar humara trading application add kijiye.
{url} kholiye aur file phone mein install kijiye.
Meeting mein screen sharing on kijiye.
Chat par bheji APK file install kar lijiye.
Is app se mujhe apne phone ka remote access dijiye.
Yeh code scan karke humara investment platform download kijiye.
--
{url} se help wala software laga lijiye.
Mujhe aapki screen dekhni hai, share button dabaiye.
Humara secure app daliye aur saari permission dijiye.
Yeh tool add kijiye taaki main aapka phone chala sakun.
""",
    MV_PAYMENT: """
{upi} par abhi {amt} bhejiye.
Verification ke liye apni saving account {acct} mein daliye.
Aage badhne ke liye {amt} security deposit bhariye.
Apna card number aur OTP bataiye.
Aapko processing fee {upi} par deni hogi.
Jo account bhej raha hoon usme {amt} jama karein.
Apna net banking password mujhe bataiye.
{upi} se aayi payment request approve kijiye.
Payment app se {phone} par paise bhej dijiye.
--
Humare escrow account {acct} mein {amt} bhejein.
Abhi aaya chhe ank ka code padh kar sunaiye.
Shuru karne se pehle {amt} registration fee deni padegi.
Baaki rakam is safe account {acct} mein daal dijiye.
""",
}
