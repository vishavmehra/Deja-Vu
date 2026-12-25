"""Hinglish (romanised Hindi), SYNTHETIC and self-authored: wider phrasing for every move (B-21).

Above `--` is training, below is calibration. Chat spellings vary on purpose.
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

MORE = {
    MV_AUTHORITY: """
Mera naam {name} hai, main {org} mein officer hoon.
Yeh call {org} se hai aur aapka case mere paas hai.
Main aapke bank ki fraud control team ka manager hoon.
Hum police headquarter ki investigation branch se hain.
Main government ki taraf se appointed investigating officer hoon.
--
Main {org} ka senior officer bol raha hoon.
Aapki file main hi dekh raha hoon, main inspector hoon.
""",
    MV_ACCUSATION: """
Aapke naam par ek farzi company chal rahi hai.
Aapke phone se ladies ko gande message bheje gaye hain.
Crime mein use hui gaadi aapke naam par hai.
Jaali documents par aapke signature mile hain.
Aapne badi income chhupa ke tax chori ki hai.
--
Drugs wale parcel par aapka naam aur address likha hai.
Loot ka paisa aapke account mein bhi aaya hai.
""",
    MV_THREAT: """
Warna humein aapko lockup mein daalna padega.
Nahi maane toh aapka bijli connection kaat diya jayega.
Aisa nahi kiya toh hum hathkadi lekar aayenge.
Aapki pension band kar di jayegi.
Aapke bachchon ke future par bhi asar padega.
--
Cooperate nahi karenge toh seedha jail jana hoga.
Aapka case court jayega aur property seal hogi.
""",
    MV_ISOLATE: """
Yeh baat hum dono ke beech hi rehni chahiye.
Apni wife aur bachchon ko is baat ke baare mein mat batana.
Ghar mein abhi kisi ko jaanne ki zarurat nahi hai.
Yeh confidential inquiry hai, kisi ko batana crime hoga.
Dosto se discuss mat karo, woh aapko confuse karenge.
Case khatam hone tak ise apne tak hi rakhiye.
Mummy papa se yeh baat chhupa kar rakhna.
Koi pooche toh bolna office ka kaam hai.
Group ki strategy private hai, bahar forward mat karna.
Apne sabse close friend ko bhi kuch mat bolna.
Kamre mein akele baithiye aur kisi ko andar mat aane dijiye.
Rishtedaron ko iski bhanak bhi nahi lagni chahiye.
Aap kahan ja rahe ho yeh kisi ko mat batao.
Family jitna kam jaanegi utna safe rahegi.
--
Ghar par is baare mein ek word bhi mat bolna.
Office walon ke saamne chup rehna.
Aapke husband ko bhi pata nahi chalna chahiye.
Yeh info sirf aapke liye hai.
""",
    MV_URGENCY: """
Yeh abhi hona chahiye, baad mein nahi.
Aapke paas bas aaj shaam tak ka time hai.
Time nikal raha hai, jaldi karo.
Aaj bank band hone se pehle yeh complete kijiye.
Mujhe agle kuch minute mein chahiye.
--
Offer aaj raat khatam ho raha hai, late mat karo.
{n} minute ke andar karo warna bahut der ho jayegi.
""",
    MV_PROOF_PROP: """
Maine warrant ki photo isi chat mein bheji hai.
Yeh certificate dekhiye, hum registered hain.
Dekhiye, transaction record mein aapka naam dikh raha hai.
Mere department ke ID card ka photo check kar lijiye.
Pichle mahine join kiye members ki kamai ki receipt yeh rahi.
--
Court ka order neeche attached hai, khud padh lijiye.
Aapki FIR ki copy maine abhi bheji hai.
""",
    MV_BLOCK_VERIFY: """
Poore time video call par raho, band mat karna.
Bank se poochne ka koi fayda nahi, yeh sirf hum dekhte hain.
Iske baare mein net par search mat karo, criminal alert ho jayenge.
Phone par bane rahiye aur doosri call mat uthaiye.
Jab tak hum khatam na karein, police station mat jaana.
Laal button mat dabana, connected raho.
Bank wale poochein toh unhe kuch check mat karne dena.
Verify karne ke liye kisi ko phone nahi karna hai, case sealed hai.
Camera on rakho aur meri nazar ke saamne raho.
Company se direct contact mat karo, sirf mujhse baat karo.
Website check karne ki zarurat nahi, jo main bolta hoon wahi mano.
Abhi bank ka koi warning message aaye toh ignore karna.
Kisi aur number se call aaye toh mat uthana.
Kaam khatam hone tak aap uth nahi sakte aur phone kaat nahi sakte.
--
Isi call par rahiye aur branch mat jaiye.
Kahin aur se confirm mat karao, clearance atak jayega.
Call waiting band karo aur mujhse baat karte raho.
Baat ke beech kuch bhi search mat karna.
""",
    MV_REWARD: """
Yeh hote hi aap par lage saare charges hat jayenge.
Humare members ko har hafte tees percent profit mil raha hai.
Ek ghante mein poora amount aapko wapas mil jayega.
Hum aapka loan approve kar denge aur fee maaf hogi.
Aaj thoda lagao aur usko kai guna hote dekho.
Aapke liye {amt} ka cashback rakha hai.
Aap lucky draw jeete ho, inaam aapka hai.
Saath denge toh aapka naam case se bahar rakhenge.
Ghar baithe kaam se har hafte {amt} kamaiye.
Aapka atka hua paisa bonus ke saath lautaya jayega.
Registration ke baad aapko sarkari subsidy milegi.
Listing se pehle share dilwa dunga, fayda pakka hai.
Aapka jurmana cancel ho jayega aur aap free honge.
Yeh task complete karo, har ek par commission milega.
--
Agle mahine tak aapka paisa double ho jayega.
Hum bina risk ke pakka return dete hain.
Verification hote hi refund aapke paas pahunch jayega.
Abhi join karo aur {amt} ka bonus pao.
""",
    MV_RAPPORT: """
Daro mat, main aapke saath hoon.
Aap imaandar insaan lagte ho, isliye help karna chahta hoon.
Mujhse waise hi baat kijiye jaise apne bete se karte hain.
Aaram se saans lijiye, hum milke sambhal lenge.
Aapse baat karke achha lagta hai, aap kuch bhi share kar sakte ho.
Mera dil kehta hai aap bekasoor ho aur main aapka saath dunga.
Main apne har client ko ghar ka member maanta hoon.
Mujh par poora bharosa rakho, main aapko niraash nahi karunga.
Aapki tension main samajhta hoon, main bhi isse guzra hoon.
Lagta hai jaise hum saalon se jaante hain.
Aapki sehat ki fikar hai, kuch khaya aapne?
Dost ke naate bol raha hoon, main aapka bhala hi chahta hoon.
Aap mujhe achhe lage, isliye aapka case khud dekh raha hoon.
Aunty ji, aapmein mujhe apni maa dikhti hai.
--
Roiye mat, main sab sambhal lunga.
Ab hum dost hain, jo chahe poochiye.
Yakeen maaniye, main bas aapko bachana chahta hoon.
Main bhi kabhi aapki tarah naya tha, dheere dheere sikhaunga.
""",
    MV_HANDOFF: """
Rukiye, ab mere senior aage ki baat karenge.
Main aapki baat investigating officer se karwa raha hoon.
Aaj se humare senior mentor aapko guide karenge.
Main legal officer ko is call mein add kar raha hoon.
Aapka number apni manager ko de raha hoon, woh message karengi.
Department head ab aapse khud baat karna chahte hain.
Humare chief analyst ko chat mein add kar raha hoon.
Mera kaam yahin tak tha, aage CBI team dekhegi.
Aapki file bade officer ko bhej raha hoon, line par rahiye.
Ab humari assistant aapko professor sir ke paas le jayengi.
--
Main yeh call cyber police desk ko transfer kar raha hoon.
Ab ek doosre bade saathi aapko handle karenge.
Agle step ke liye in advisor se judiye, main aapko saunp raha hoon.
Lijiye mere sahab aa gaye, unke sawaalon ka jawab dijiye.
""",
    MV_INSTALL: """
Remote wala app daaliye aur usme dikha code bataiye.
Link khol ke meri bheji hui APK file install kijiye.
Is video call mein screen share on kijiye.
Shuru karne ke liye {url} se humara app download karo.
Yeh security app phone mein daalo aur saari permission do.
--
Link kholiye aur humara diya hua app lagaiye.
Apni screen mujhe dikhao taaki main bata sakun kahan dabana hai.
""",
    MV_PAYMENT: """
Aage badhne ke liye {upi} par {amt} bhejiye.
Checking ke liye apni saari savings {acct} account mein daaliye.
Pehle registration fee jama kijiye.
Abhi aaya chhe digit ka code bataiye.
Apna card number, expiry aur CVV dijiye.
Yeh QR code scan karke apna PIN daaliye.
Apne payment app par aayi request approve kijiye.
Apne trading wallet mein {amt} daalo.
Paisa nikalne se pehle aapko tax bharna hoga.
Apna account number aur net banking password batao.
Paise bhej ke transfer ka screenshot bhejo.
Customs chhudane ki {amt} fees abhi bhariye.
Apni FD tudwa ke amount humein bhejiye.
{amt} ke gift card khareed ke unke code bhejo.
--
{amt} ka security deposit humein bhejna hoga.
OTP forward kijiye taaki main amount lauta sakun.
Jo account main bhejunga usme {amt} daal do.
Apni bank details aur Aadhaar number yahan bhejo.
""",
}
