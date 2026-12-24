"""Chat-spelling romanised Hindi to Devanagari, word by word.

Hand-written because chat spellings ("hoon", "nahi", "paas") do not follow any formal
romanisation scheme. English loanwords (video, call, OTP, screen) are deliberately
absent: they stay in Latin script, as in ordinary code-mixed chat.
"""

from typing import Final

# Words that are not ordinary English words, so they are evidence that the text is Hindi.
_MARKERS: Final = """
aap आप aapka आपका aapke आपके aapki आपकी aapko आपको aapse आपसे aapne आपने
hai है hain हैं hoon हूँ hu हूँ tha था thi थी ho हो hoga होगा hogi होगी honge होंगे
hua हुआ hue हुए hui हुई
nahi नहीं nahin नहीं nhi नहीं mat मत
kya क्या kyon क्यों kyun क्यों kaise कैसे kab कब kahan कहाँ kaun कौन kitna कितना
yeh यह ye ये woh वह wo वो yahan यहाँ wahan वहाँ is_ इस iska इसका iske इसके uske उसके
mera मेरा meri मेरी mere मेरे mujhe मुझे hum हम humara हमारा hamara हमारा hamare हमारे
tum तुम tumhara तुम्हारा apna अपना apne अपने apni अपनी
ka का ke के ki की ko को se से mein में pe पे liye लिए wala वाला wale वाले wali वाली
aur और ya या lekin लेकिन agar अगर toh तो tou तो kyunki क्योंकि phir फिर bhi भी hi ही
koi कोई kuch कुछ sab सब bahut बहुत bohot बहुत sirf सिर्फ abhi अभी turant तुरंत
jaldi जल्दी warna वरना varna वरना
karo करो karna करना karne करने karni करनी kar कर karke करके karenge करेंगे karega करेगा
karegi करेगी karunga करूँगा kiya किया kiye किए kijiye कीजिए kariye करिए karein करें
rakhiye रखिए rakho रखो rakhna रखना
raha रहा rahe रहे rahi रही
gaya गया gaye गए gayi गई jayega जाएगा jayegi जाएगी jayenge जाएंगे jaayega जाएगा
jao जाओ jaiye जाइए
dena देना denge देंगे dega देगा dijiye दीजिए diya दिया diye दिए
lena लेना lenge लेंगे lijiye लीजिए liya लिया
batao बताओ bataiye बताइए batata बताता batana बताना bataye बताए
dekhiye देखिए dekho देखो dekhna देखना
boliye बोलिए bolo बोलो bol बोल bolna बोलना baat बात
bhejo भेजो bhejiye भेजिए bheje भेजे bheja भेजा bhejna भेजना
poochiye पूछिए puchiye पूछिए pucho पूछो
milega मिलेगा milegi मिलेगी milenge मिलेंगे
chahiye चाहिए sakte सकते sakta सकता sakti सकती
paas पास paisa पैसा paise पैसे rupaye रुपये rupay रुपये khata खाता
naam नाम ghar घर gharwale घरवाले gharwalon घरवालों pariwar परिवार kisi किसी kisiko किसीको
galat गलत wapas वापस vapas वापस bahar बाहर andar अंदर band बंद
jaise जैसे jaisi जैसी jaisa जैसा sawaal सवाल sawal सवाल
giraftar गिरफ्तार giraftari गिरफ्तारी kanooni कानूनी
hata हटा hatana हटाना aaj आज kal कल raat रात ghante घंटे minute_ मिनट
"""

# Also English words or too short to count as evidence; converted once Hindi is detected.
_AMBIGUOUS: Final = """
main मैं me में par पर do दो de दे le ले ek एक na ना ji जी sir सर haan हाँ
"""


def _pairs(block: str) -> dict[str, str]:
    words = block.split()
    return {
        latin: deva
        for latin, deva in zip(words[::2], words[1::2], strict=True)
        if not latin.endswith("_")
    }


MARKERS: Final[dict[str, str]] = _pairs(_MARKERS)
LEXICON: Final[dict[str, str]] = MARKERS | _pairs(_AMBIGUOUS)
