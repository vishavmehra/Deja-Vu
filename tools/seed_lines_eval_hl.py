"""Hinglish HELD-OUT templates, SYNTHETIC and self-authored. Never used to fit anything."""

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

MOVES = {
    MV_AUTHORITY: """
Line par sub-inspector {name} bol raha hai.
Main {org} ki vigilance branch se hoon.
Sarkari department ne aapke liye mujhe appoint kiya hai.
Main {org} ke compliance desk ka head hoon.
Aap income tax officer se baat kar rahe hain.
""",
    MV_ACCUSATION: """
{amt} ke fraud se aapka naam juda hai.
Aapke documents se ek illegal account khola gaya hai.
Dhamki wale calls aapke number se kiye gaye paye gaye hain.
Seize hua maal aapki ID par book hua tha.
Aap hawala transaction mein shamil paye gaye hain.
""",
    MV_THREAT: """
Aap par case chalega aur jail hogi.
Hum aapke saare bank card block kar denge.
Aapki arrest ka warrant laagu kiya jayega.
Akhbaron mein aapki badnami kar di jayegi.
Legal action hoga aur {amt} fine lagega.
""",
    MV_ISOLATE: """
Apne rishtedaron ko isse bilkul door rakhiye.
Ghar mein kisi ko pata nahi lagne dena hai.
Humari baatcheet apni beti se mat kahiye.
Yeh secret matter hai, kisi se share na karein.
Dhyan rahe colleagues ke kaan tak yeh na pahunche.
""",
    MV_URGENCY: """
Agle {n} minute ke andar action lijiye.
Sochne ka time nahi hai, foran kijiye.
Yeh aaj band ho jayega, jaldi karein.
Ghanta khatam hone se pehle niptana hoga.
Bahut thoda time bacha hai, jaldi kijiye.
""",
    MV_PROOF_PROP: """
Mere official ID card ki photo dekh lijiye.
Aapke naam wala signed order saath bheja hai.
Saboot ke taur par bank ka letter dikha raha hoon.
Humare group ki kamai ke yeh screenshot dekhiye.
Yeh case number {n}452 note karein, yeh asli hai.
""",
    MV_BLOCK_VERIFY: """
Kaam pura hone tak aap call band nahi kar sakte.
Apne bank se pata mat kijiye, woh madad nahi kar sakte.
Video on rehne dein aur kuch bhi search na karein.
Iski kahin aur confirmation karne ki ijazat nahi hai.
Is baare mein kisi doosre office ko phone mat lagaiye.
""",
    MV_REWARD: """
Jaanch ke baad aapko ek ek paisa lautaya jayega.
Is hafte aap {amt} ka fayda paa sakte hain.
Invest karein toh pakka profit aapka wait kar raha hai.
Aapke faayde mein case aapke favour mein band hoga.
Aap bumper prize ke liye chune gaye hain.
""",
    MV_RAPPORT: """
Mujhe sach mein aapki fikar hai, ghabraiye mat.
Aap meri badi behen jaisi hain.
Main aapka well-wisher ban kar baat kar raha hoon.
Hum saath saamna karenge, mujh par vishwas rakhiye.
Mujhe pata hai aap bhale parivar wale hain.
""",
    MV_HANDOFF: """
Ab main aapko apne supervisor ko saunpta hoon.
Aage ka call chief officer sambhalenge.
Aapko humare senior expert se jod raha hoon.
{org} ke doosre officer aapko aage le jayenge.
Mere manager aa rahe hain, unse baat kijiye.
""",
    MV_INSTALL: """
{url} se humara app apne phone mein daliye.
Screen share start kijiye taaki main dekh sakun.
Jo support software link kiya hai woh download karein.
Remote control wala application add karke kholiye.
Link daba kar trading app setup kijiye.
""",
    MV_PAYMENT: """
Account {acct} mein {amt} jama kijiye.
Verification amount {upi} par bhej dijiye.
OTP aur card ki expiry date bataiye.
Is number {phone} par rakam transfer karein.
Aapko humare paas {amt} fee jama karni hogi.
""",
}
