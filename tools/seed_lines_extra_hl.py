"""Hinglish, SYNTHETIC and self-authored: more phrasings of four moves, and no-move lines.

MORE: above `--` is training, below is calibration.
NONE (ordinary and genuine-service messages): training `--` calibration `--` held-out.
"""

from core.taxonomy import MV_BLOCK_VERIFY, MV_ISOLATE, MV_REWARD, MV_THREAT

MORE = {
    MV_ISOLATE: """
Ek bhi insaan ko iski jaankari nahi honi chahiye.
Filhaal yeh apne husband se chhipaiye.
Kisi ko nahi, apne bete ko bhi nahi sunana hai.
Yeh baat aapke aur mere beech hi rahegi.
Padosiyon ya rishtedaron se kuch mat kahiye.
Aage badhne se pehle pakka karein ki aap akele hain.
Gharwale poochein toh unhe sach mat bataiye.
Is matter ke baare mein auron ko batana sakht mana hai.
--
Aapke bhai ko iski bhanak tak nahi lagni chahiye.
Vaada kijiye ki kisi se iska zikr nahi karenge.
""",
    MV_THREAT: """
Aaj hi aapko arrest kar liya jayega.
Aapke khilaf police action hoga.
Aapka licence aur PAN blacklist mein daal diya jayega.
Hum aapki salary aur pension rok denge.
Baat nahi maani toh seedha jail jayenge.
Aapke address par arrest team bhejne ko ready hai.
Aapki family par bhi legal action hoga.
Aapke office ko batate hi aapki naukri chali jayegi.
--
Matter settle nahi hua toh hathkadi lagegi.
Aapki property seal kar di jayegi.
""",
    MV_BLOCK_VERIFY: """
Phone mat rakhiye, warna case aapke khilaf jayega.
Aapko call kaatne ki permission nahi hai.
Bank mein kisi se iski jaanch mat karwaiye.
Helpline par call mat karna, unhe iska pata nahi.
Confirm karne ke liye kisi office jaane ki zarurat nahi.
Mujhse baat karte rahiye aur koi doosra app khol kar search mat kijiye.
Kisi aur number par wapas call na karein, sirf yahi sahi hai.
Is transfer ke baare mein branch staff se nahi poochna hai.
--
Jab tak main na kahoon, line par jude rahiye.
Bahar se iski pushti karne ki koshish mat kijiye.
""",
    MV_REWARD: """
Aapka paisa byaaj ke saath wapas aayega.
Aap {amt} ke refund ke haqdaar hain.
Cooperate karein toh aapka naam poori tarah saaf kar denge.
Ghar baithe roz {amt} kamaiye.
Aapki rakam teen guna karne ka vaada hai.
Aapke liye free gift aur cashback rakha gaya hai.
Iske baad aap saare charges se bari ho jayenge.
Yeh share aapko pakka bada profit dega.
--
Aapka loan bina byaaj ke turant approve ho jayega.
Humare saath aate hi mota return milega.
""",
}

NONE = """
Aaj aapke account mein {amt} jama hue hain.
Aapke card se {amt} kate hain. Agar yeh aapne kiya hai toh kuch nahi karna.
Aapka parcel delivery ke liye nikal chuka hai, aaj pahunch jayega.
Aapka order bhej diya gaya hai, {url} par dekh sakte hain.
Delivery wale ko ghar nahi mil raha, paas mein kaunsi jagah hai?
Aapka KYC successfully update ho gaya hai.
Aap apni suvidha se kisi bhi branch mein KYC update karwa sakte hain.
Hum kabhi aapka OTP ya password nahi poochte.
Aapka bijli bill 12 tarikh ko due hai.
Customer support se contact karne ke liye dhanyavad.
Aap official website ya branch par ise confirm kar sakte hain.
Koi sawaal ho toh card ke peeche wale number par call karein.
Aapka monthly statement app mein aa gaya hai.
Namaste, aap kaise hain?
Theek hai, ruko.
Kal dopahar ka khana saath kha rahe hain na?
Main aath baje ghar pahunchunga, bazaar se kuch lana hai?
Janamdin mubarak ho, khush rahiye.
Shaadi ki photos bhej dena.
Mera bhai bank mein hai, usne hi bataya tha.
Apne kagaz le kar thane chale jaiye.
Savdhan rahiye, aajkal bahut log thage ja rahe hain.
Investment market risk ke adheen hai.
Jab free ho tab reply karna.
Aapke account se {amt} nikle hain. Aapne nahi kiya toh card par likhe number par call karein.
Aapke account mein {amt} aaye hain. Balance app mein dekhein.
Aapke card se grocery shop par {amt} ka transaction hua hai.
Kya aapne {amt} ka payment kiya hai? Registered number se haan ya na likhein.
Humne aapke card par {amt} ka suspicious transaction rok diya hai. Aapka paisa safe hai.
Apna OTP, PIN ya password kisi ko mat batayein.
Humare staff paisa safe rakhne ke liye kabhi transfer nahi karwate.
Is purchase ka OTP {n} minute tak valid hai. Ise share na karein.
Hum kabhi koi app daalne ya screen share karne ko nahi kahenge.
Aap mobile app se khud apna card block kar sakte hain.
Kisi charge par objection ho toh apni branch mein aayein.
Aapka naya debit card post se bhej diya gaya hai.
Aapka {amt} ka standing instruction process ho gaya hai.
Is quarter ka interest aapke savings account mein jod diya gaya hai.
Aapka cheque clear ho gaya hai.
Aapki FD agle mahine mature hogi, kuch karne ki zarurat nahi.
Aapka parcel nazdeeki hub par pahunch gaya hai.
Aapka package deliver ho gaya aur guard ke paas rakha hai.
Darwaza band tha isliye delivery nahi hui. Kal phir aayenge.
Aap courier ke official app se delivery ka time badal sakte hain.
Is delivery par koi payment baaki nahi hai.
Delivery code tabhi batayein jab parcel aapke haath mein ho.
Aapke KYC ka periodic review baaki hai. Documents le kar kisi bhi branch mein aayein.
KYC verification poora ho gaya hai. Aapko kuch aur nahi karna.
KYC ke kagaz chat par na bhejein, branch mein jama karein.
Aapka {amt} ka mobile bill ban gaya hai.
Yaad dila dein: 5 tarikh ko {amt} ki EMI apne aap kat jayegi.
Aapke gas cylinder ki booking pakki ho gayi hai.
Aapke insurance premium ki receipt email kar di gayi hai.
Aapka paani ka bill jama ho gaya hai.
Aapki complaint number {n}88 solve ho gayi hai.
Humare executive ne aapki request note kar li hai.
Humari support team ke saath apne experience ko rating dein.
Service centre working days mein subah das se shaam chhe tak khula hai.
Aap kabhi bhi app mein request daal sakte hain.
Asuvidha ke liye humein khed hai.
--
Delivery boy aapka saman le kar godown se nikal gaya hai.
Aapki service request band kar di gayi hai, dhanyavad.
{amt} ka refund aapke original payment method mein bhej diya hai.
Aapki appointment Monday ke liye pakki hai.
Family se salah karke humein bata dijiye.
Apna PIN kisi ko mat bataiye, bank staff ko bhi nahi.
Khana ban gaya hai, aa jao.
Kal raat ka match dekha kya?
Friday ko school band rahega.
Kaun bol raha hai? Aapka number save nahi hai.
Aapke card se ATM par {amt} nikle hain. Aap nahi the toh branch se contact karein.
Aapke card se {amt} ka online payment hua. Aapne kiya hai toh reply zaruri nahi.
Bank phone ya message par CVV ya OTP nahi maangte.
Pichle mahine ka account statement email kar diya gaya hai.
Baarish ki wajah se aapka saman ek din late aayega.
Packet check karne ke baad hi saman aapko diya jayega.
Aapka KYC record sahi hai, branch aane ke liye dhanyavad.
Aapka {amt} ka broadband renewal agle hafte hai.
Aapka ticket support staff ko de diya gaya hai.
Aapka naya address note kar liya gaya hai.
--
{amt} ka UPI payment successful raha. Details passbook mein dekhein.
Yeh aapne nahi kiya toh app se card block karein ya branch aayein.
Apna banking password private rakhein, humare staff se bhi.
Aapke reward points update ho gaye hain.
Courier dopahar do se chaar ke beech pahunchega.
Saman wapsi ka pickup schedule ho gaya hai.
Saalana KYC ki yaad: apni suvidha se branch counter par update karayein.
Aapka {amt} ka bijli payment mil gaya hai.
Call karne ke liye dhanyavad. Aur koi madad chahiye?
Aapke nominee ki details save ho gayi hain.
"""
